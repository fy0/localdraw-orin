"""Supervised CUDA inference worker for MOSS SFT and Anima with live progress reporting."""
from __future__ import annotations

import gc
import hashlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

CORE_DIR = Path(__file__).resolve().parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from memory import linux_available_gib
from settings import COMFY, DIT, ENCODERS, LORA, MIN_FREE_GIB, VAE

# Reserve a dedicated binary pipe for protocol messages & PNG payloads so
# native C++/CUDA logs never corrupt the framing.
wire = os.fdopen(os.dup(sys.stdout.fileno()), 'wb', buffering=0)
os.dup2(sys.stderr.fileno(), sys.stdout.fileno())

os.chdir(COMFY)
if str(COMFY) not in sys.path:
    sys.path.insert(0, str(COMFY))

sys.argv = [
    'localdraw-worker',
    '--disable-dynamic-vram',
    '--disable-pinned-memory',
    '--disable-async-offload',
    '--disable-cuda-malloc',
    '--mmap-torch-files',
    '--offline',
    '--use-pytorch-cross-attention',
]

import comfy.options

comfy.options.enable_args_parsing()

import numpy as np
import torch
from PIL import Image
import comfy.latent_formats
import comfy.model_management as mm
import comfy.sd
import comfy.utils

from moss_adapter import ProjectedClip, clear_cache as clear_moss_adapter_cache
from spectrum28 import Spectrum28


def emit(payload: dict) -> None:
    wire.write(json.dumps(payload, ensure_ascii=False).encode('utf-8') + b'\n')


def emit_stage(stage: str) -> None:
    emit({'event': 'stage', 'stage': stage})


def emit_progress(step: int, total: int) -> None:
    emit({'event': 'progress', 'step': int(step), 'total': int(total)})


def tick() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


def budget(start: bool = False) -> None:
    """Optional Linux/Orin unified-memory guard when LOCALDRAW_MIN_FREE_GIB > 0."""
    if MIN_FREE_GIB <= 0:
        return
    avail = linux_available_gib()
    if avail is not None and avail < MIN_FREE_GIB:
        raise MemoryError(f'板端可用内存低于安全阈值 ({avail:.2f} GiB < {MIN_FREE_GIB:.2f} GiB)')


def collect() -> None:
    mm.unload_all_models()
    gc.collect()
    mm.cleanup_models()
    mm.soft_empty_cache()
    torch.cuda.empty_cache()


def load_encoder(enc: str, stream: bool = False):
    path, *adapter = ENCODERS[enc]
    clip = comfy.sd.load_clip(
        ckpt_paths=[str(path)],
        clip_type=comfy.sd.CLIPType.MOSS_IMAGE,
        model_options={'initial_device': torch.device('cpu')} if stream else {},
        disable_dynamic=True,
    )
    if stream:
        patch = clip.patcher
        patch.patch_model(patch.load_device, lowvram_model_memory=1)
        clip.load_model = lambda tokens: patch
    if adapter:
        clip = ProjectedClip(clip, str(adapter[0]))
    return clip


def encode(enc: str, prompt: str, clip=None):
    clip = clip or load_encoder(enc)
    tokens = clip.tokenize(
        prompt,
        llama_template='<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n',
        thinking=True,
    )
    if sum(map(len, next(iter(tokens.values())))) > 1024:
        raise ValueError('单条提示词上限为 1024 个 token')
    features = clip.encode_from_tokens_scheduled(tokens)[0][0].cpu().float()
    if features.ndim != 3 or features.shape[0] != 1 or features.shape[-1] != 4096 or not torch.isfinite(features).all():
        raise RuntimeError('编码结果异常')
    if enc != '9b':
        clear_moss_adapter_cache()
    return features


def attach_lora(net, dtype):
    weights = comfy.utils.load_torch_file(str(LORA))
    pending = []
    count = [0]

    def hook(pairs):
        def apply(mod, args, out):
            count[0] += len(pairs)
            for (down, up), chunk in zip(pairs, out.chunk(len(pairs), dim=-1)):
                hidden = torch.nn.functional.linear(args[0], down)
                chunk.flatten(0, -2).addmm_(hidden.flatten(0, -2), up.T)
            return out

        return apply

    for i, layer in enumerate(net.layers):
        for k, m in layer.proj.items():
            pairs = []
            for name in ('q', 'k', 'v') if k == 'qkv' else (k,):
                prefix = f'diffusion_model.layers.{i}.proj.{name}.'
                a, b = [weights.pop(prefix + 'lora_' + d + '.weight').to('cuda', dtype) for d in ('down', 'up')]
                b.mul_(float(weights.pop(prefix + 'alpha')) / a.shape[0])
                pairs.append((a, b))
            pending.append((m, hook(pairs)))
    if weights:
        raise RuntimeError('四步 LoRA 存在未使用的权重')
    handles = []
    for m, fn in pending:
        handles.append((m, getattr(m, 'comfy_force_forward', False), m.register_forward_hook(fn)))
        m.comfy_force_forward = True
    return count, handles


def _should_tile_moss_vae(vae_mode: str, width: int, height: int) -> bool:
    if vae_mode == 'tiled':
        return True
    if vae_mode == 'full':
        return False
    avail = linux_available_gib()
    if avail is not None:
        need = 3.0 + 2.0 * (width * height) / (1024**2)
        return avail < need
    return False


class MossPipeline:
    key = None

    def prepare(self, enc: str, prompt: str, negative: str | None = None):
        key = (enc, hashlib.sha256(prompt.encode()).digest(), negative if enc == '9b' else None)
        if key == self.key:
            return 'same'
        if self.key and self.key[0] == enc and enc in ('0.8b', '2b'):
            emit_stage('encoding')
            ctx = encode(enc, prompt, self.mini)
            self.ctx = ctx.to('cuda', self.dtype)
            self.key = key
            return 'stream'
        if self.key is not None:
            self.__dict__.clear()
            collect()

        emit_stage('encoding')
        if enc in ('0.8b', '2b'):
            self.mini = load_encoder(enc, stream=True)
            ctx = encode(enc, prompt, self.mini)
            gc.collect()
            torch.cuda.empty_cache()
        else:
            clip = load_encoder(enc)
            ctx = encode(enc, prompt, clip)
            if negative is not None:
                self.neg = encode(enc, negative, clip)
            del clip
            collect()

        emit_stage('loading')
        budget(start=True)
        self.patch = comfy.sd.load_diffusion_model(str(DIT), disable_dynamic=True)
        mm.load_models_gpu([self.patch], force_full_load=True)
        self.net = self.patch.model.diffusion_model
        self.dtype = self.patch.model.get_dtype_inference()
        self.ctx = ctx.to('cuda', self.dtype)
        self.handles = []
        self.vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(VAE)), dtype=torch.bfloat16)
        self.fmt = comfy.latent_formats.Flux2()
        self.key = key
        return 'cold'

    def switch_lora(self, enabled: bool):
        if enabled and not self.handles:
            self.calls, self.handles = attach_lora(self.net, self.dtype)
        elif not enabled and self.handles:
            for module, previous, handle in self.handles:
                handle.remove()
                module.comfy_force_forward = previous
            self.handles.clear()

    def native(self, x, steps, seed, negative, predictor):
        from types import SimpleNamespace
        from comfy.k_diffusion.sampling import sample_er_sde, sample_euler
        from comfy.samplers import calculate_sigmas

        if hasattr(self, 'mini') and getattr(self, 'neg_text', None) != negative:
            emit_stage('encoding')
            self.neg = encode(self.key[0], negative, self.mini)
            self.neg_text = negative
        neg = self.neg.to('cuda', self.dtype)
        mini2b = self.key[0] == '2b'
        scheduler = 'sgm_uniform' if mini2b else 'simple'
        cfg = 3.0 if mini2b else 2.5
        model_sampling = self.patch.get_model_object('model_sampling')
        sigmas = calculate_sigmas(model_sampling, scheduler, steps).to(x.device)

        skipped = 0

        def skip_block(inputs, extra):
            nonlocal skipped
            skipped += 1
            return inputs

        options = {'patches_replace': {'dit': {('single_block', 22): skip_block}}} if mini2b else {}
        step = 0
        emit_stage('sampling')

        def denoise(z, s, **kwargs):
            nonlocal step
            budget()
            inp = z.to(self.dtype)
            uncond = predictor.evaluate(step, False, inp, s, neg, options)
            cond = predictor.evaluate(step, True, inp, s, self.ctx, {})
            step += 1
            emit_progress(step, steps)
            return z - s * (uncond + cfg * (cond - uncond))

        if mini2b:
            result = sample_euler(denoise, x, sigmas, extra_args={'seed': seed}, disable=True)
            if step != steps or skipped != steps - len(predictor.predicted):
                raise RuntimeError('MOSS SFT 无条件分支跳层次数异常')
            return result
        denoise.inner_model = SimpleNamespace(model_patcher=self.patch)
        return sample_er_sde(denoise, x, sigmas, extra_args={'seed': seed}, disable=True)

    @torch.inference_mode()
    def draw(
        self,
        prompt,
        encoder,
        width,
        height,
        seed,
        spectrum,
        steps,
        negative_prompt='',
        spectrum_mode=None,
        vae_mode='auto',
    ):
        begin = tick()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        fast = steps == 4
        reuse = self.prepare(encoder, prompt, None if fast else negative_prompt)
        self.switch_lora(fast)
        start = tick()
        prep_peak = torch.cuda.max_memory_allocated()
        x = torch.randn((1, 128, height // 16, width // 16), generator=torch.Generator().manual_seed(seed)).cuda()
        predicted = int(fast and spectrum)
        if not fast:
            predictor = Spectrum28(self.net, spectrum_mode, moss=True)
            x = self.native(x, steps, seed, negative_prompt, predictor)
            predicted = len(predictor.predicted)
            del predictor
        else:
            emit_stage('sampling')
            sig = [1, 0.9375, 5 / 6, 0.625, 0]
            hist = []
            self.calls[0] = 0
            for i, s in enumerate(sig[:-1]):
                budget()
                if spectrum and i == 2:
                    a = np.array([[1.0, -1.0], [1.0, -0.96]])
                    w = a @ np.linalg.solve(a.T @ a + np.eye(2), [1.0, -0.92])
                    pred = 0.6 * (1.5 * hist[-1] - 0.5 * hist[-2]) + 0.4 * sum(float(v) * z for v, z in zip(w, hist))
                    v = (x - pred) / s
                else:
                    v = self.net(
                        x.to(self.dtype),
                        torch.tensor([s], device='cuda', dtype=torch.float32),
                        self.ctx,
                        transformer_options={},
                    ).float()
                    if spectrum:
                        hist.append(x - s * v)
                x = x + (sig[i + 1] - s) * v
                emit_progress(i + 1, steps)

        t1 = tick()
        if (fast and self.calls[0] != 252 * (3 if spectrum else 4)) or not x.isfinite().all():
            raise RuntimeError('LoRA 分支或采样结果异常')

        emit_stage('vae')
        latent = self.fmt.process_out(x)
        tiled = _should_tile_moss_vae(vae_mode, width, height)
        if tiled and hasattr(self.vae, 'decode_tiled'):
            y = self.vae.decode_tiled(latent, tile_x=320, tile_y=320, overlap=64)
        else:
            y = self.vae.decode(latent)
        t2 = tick()
        if not y.isfinite().all():
            raise RuntimeError('VAE 解码结果异常')
        emit_stage('png')
        buf = io.BytesIO()
        Image.fromarray((y[0] * 255).clamp(0, 255).byte().cpu().numpy()).save(buf, 'PNG', compress_level=1)
        t3 = tick()
        return buf.getvalue(), dict(
            steps=steps,
            predicted_steps=predicted,
            spectrum_mode=spectrum_mode,
            base_mib=round(base / 2**20),
            prepare_peak_mib=round(prep_peak / 2**20),
            peak_mib=round(torch.cuda.max_memory_allocated() / 2**20),
            prepare=round(start - begin, 3),
            conditioning=reuse or 'cold',
            sample=round(t1 - start, 3),
            vae=round(t2 - t1, 3),
            png=round(t3 - t2, 3),
            total=round(t3 - start, 3),
            vae_tiled=tiled,
        )


def main():
    pipe = None
    for line in sys.stdin.buffer:
        args = None
        try:
            args = json.loads(line)
            if pipe is None:
                if args['model'] == 'moss':
                    pipe = MossPipeline()
                elif args['model'] == 'anima':
                    from anima_runtime import AnimaPipeline

                    pipe = AnimaPipeline(
                        budget,
                        tick,
                        collect,
                        on_stage=emit_stage,
                        on_progress=emit_progress,
                    )
                else:
                    raise ValueError(f"不支持的模型: {args['model']}")
            args.pop('model')
            png, times = pipe.draw(**args)
            emit({'n': len(png), 'timing': times})
            wire.write(png)
            del png, line, args
        except torch.cuda.OutOfMemoryError:
            del line, args
            gc.collect()
            torch.cuda.empty_cache()
            emit({'error': '本次显存分配失败，请降低分辨率或释放其他显存占用', 'retryable': True})
        except Exception as exc:
            msg = (
                str(exc)
                if isinstance(exc, MemoryError) or str(exc).startswith('单条提示词上限')
                else f'推理失败，已卸载模型 ({type(exc).__name__})'
            )
            if msg.startswith('单条提示词上限'):
                emit({'error': msg, 'retryable': True})
                del line, args
                continue
            traceback.print_tb(exc.__traceback__, file=sys.stderr)
            print('Worker error:', type(exc).__name__, exc, file=sys.stderr, flush=True)
            emit({'error': msg})
            break


if __name__ == '__main__':
    main()
