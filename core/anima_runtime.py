"""Anima (Aesthetic / Base) runtime with per-layer loading, SM87 TCX, Spectrum28, and auto-tiled VAE."""
from __future__ import annotations

import io
import json
import struct

import torch
from PIL import Image
import comfy.latent_formats
import comfy.model_detection
import comfy.model_sampling
import comfy.ops
import comfy.samplers
import comfy.sd
import comfy.utils
from comfy.ldm.anima.model import Anima
from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight

from memory import linux_available_gib
from settings import ANIMA_DIT, ANIMA_TE, ANIMA_VAE
from spectrum28 import Spectrum28

DTYPE = torch.float16


def _cuda_arch() -> int:
    major, minor = torch.cuda.get_device_capability()
    return major * 10 + minor


def load_anima_fp16(budget):
    types = {
        'U8': torch.uint8,
        'I8': torch.int8,
        'F32': torch.float32,
        'BF16': torch.bfloat16,
        'F16': torch.float16,
    }
    with ANIMA_DIT.open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        if n > 8 * 1024 * 1024:
            raise ValueError('模型文件头过大')
        header = json.loads(f.read(n))
        offset = f.tell()
        header.pop('__metadata__', None)
        specs = {k.removeprefix('model.diffusion_model.'): v for k, v in header.items()}
        meta = {k: torch.empty(v['shape'], dtype=types[v['dtype']], device='meta') for k, v in specs.items()}
        cfg = comfy.model_detection.detect_unet_config(meta, '')
        if cfg.get('image_model') != 'anima':
            raise ValueError('Anima 文件结构不符')
        net = Anima(**cfg, operations=comfy.ops.disable_weight_init, dtype=DTYPE, device=torch.device('cuda')).eval()

        def read(k):
            spec = specs.pop(k)
            a, b = spec['data_offsets']
            if b - a > 256 * 2**20 or a < 0 or b <= a:
                raise ValueError('Anima 权重大小异常')
            f.seek(offset + a)
            buf = bytearray(b - a)
            if f.readinto(buf) != len(buf):
                raise EOFError(k)
            return torch.frombuffer(buf, dtype=types[spec['dtype']]).reshape(spec['shape'])

        for i, (k, dst) in enumerate(net.state_dict().items()):
            if i % 30 == 0:
                budget()
            w = read(k).cuda()
            if w.dtype == torch.int8:
                info = json.loads(bytes(read(k[:-7] + '.comfy_quant').tolist()))
                scale = read(k + '_scale').cuda()
                if scale.numel() == w.shape[0]:
                    scale = scale.reshape(-1, 1)
                if info.get('convrot'):
                    w = dequantize_int8_convrot_weight(w, scale, info['convrot_groupsize'])
                else:
                    w = w.float() * scale
            if dst.shape != w.shape:
                raise ValueError(k)
            dst.copy_(w)
            del w
        if specs:
            raise ValueError('Anima 存在未加载权重')
        return net


def encode(clip, prompt):
    tokens = clip.tokenize(prompt)
    if max(sum(map(len, rows)) for rows in tokens.values()) > 1024:
        raise ValueError('单条提示词上限为 1024 个 token')
    c = clip.encode_from_tokens(tokens, return_dict=True)
    return [c[k].cpu() for k in ('cond', 't5xxl_ids', 't5xxl_weights')]


def _should_tile_vae(vae_mode: str, width: int, height: int) -> bool:
    if vae_mode == 'tiled':
        return True
    if vae_mode == 'full':
        return False
    avail = linux_available_gib()
    if avail is not None:
        need = 2.8 + 2.0 * (width * height) / (1024**2)
        return avail < need
    return False


class AnimaPipeline:
    def __init__(self, budget, tick, collect, on_stage=None, on_progress=None):
        self.budget = budget
        self.tick = tick
        self.collect = collect
        self.on_stage = on_stage or (lambda s: None)
        self.on_progress = on_progress or (lambda step, total: None)
        self.net = None
        self.dtype = DTYPE
        self.prompt = None
        self.negative = None

    def embed(self, encoded):
        cond, ids, weights = encoded
        return self.net.preprocess_text_embeds(
            cond.to('cuda', self.dtype),
            ids[None].cuda(),
            weights[None, :, None].to('cuda', self.dtype),
        )

    def prepare(self, prompt, negative):
        if self.prompt == prompt and (negative is None or negative == self.negative):
            return
        first = self.net is None
        self.budget(start=first)
        self.on_stage('encoding')
        clip = comfy.sd.load_clip(ckpt_paths=[str(ANIMA_TE)], disable_dynamic=True)
        positive = encode(clip, prompt) if self.prompt != prompt else None
        uncond = encode(clip, negative) if negative is not None and self.negative != negative else None
        del clip
        self.collect()
        if first:
            self.on_stage('loading')
            self.net = load_anima_fp16(self.budget)
            self.vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(ANIMA_VAE)), dtype=torch.bfloat16)
            self.fmt = comfy.latent_formats.Wan21()
            self.sampling = comfy.model_sampling.ModelSamplingDiscreteFlow()
            self.sampling.set_parameters(shift=3.0, multiplier=1.0)
        if positive is not None:
            self.ctx = self.embed(positive)
            self.prompt = prompt
        if uncond is not None:
            self.neg = self.embed(uncond)
            self.negative = negative
        self.budget()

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
        cfg=4.0,
        negative_prompt='',
        spectrum_mode=None,
        vae_mode='auto',
    ):
        self.prepare(prompt, negative_prompt if cfg != 1 else None)

        arch = _cuda_arch()
        if arch == 87:
            from tcx.live import configure
            configure(self.net, ANIMA_DIT, self.budget, width, height, 'anima', arch)

        self.on_stage('sampling')
        start = self.tick()
        predictor = Spectrum28(self.net, spectrum_mode if steps == 28 and spectrum else None, moss=False)
        sig = comfy.samplers.calculate_sigmas(self.sampling, 'simple', steps).cuda()
        x = torch.randn((1, 16, 1, height // 8, width // 8), generator=torch.Generator().manual_seed(seed)).cuda()

        for i, s in enumerate(sig[:-1]):
            self.budget()
            inp = x.to(self.dtype)
            v = predictor.evaluate(i, True, inp, s.reshape(1), self.ctx, {})
            if cfg != 1:
                neg = predictor.evaluate(i, False, inp, s.reshape(1), self.neg, {})
                v = neg + cfg * (v - neg)
            if not v.isfinite().all():
                raise RuntimeError('Anima 输出溢出')
            x = x + (sig[i + 1] - s) * v
            self.on_progress(i + 1, steps)

        predicted = len(predictor.predicted)
        del predictor
        t1 = self.tick()
        self.budget()
        self.on_stage('vae')
        latent = self.fmt.process_out(x)
        tiled = _should_tile_vae(vae_mode, width, height)
        if tiled:
            y = self.vae.decode_tiled(latent, tile_x=40, tile_y=40, overlap=4)
        else:
            y = self.vae.decode(latent)
        t2 = self.tick()
        if not y.isfinite().all():
            raise RuntimeError('Anima 解码结果异常')
        self.on_stage('png')
        buf = io.BytesIO()
        im = y.reshape(-1, *y.shape[-3:])[0]
        Image.fromarray((im * 255).clamp(0, 255).byte().cpu().numpy()).save(buf, 'PNG', compress_level=1)
        t3 = self.tick()
        self.budget()
        return buf.getvalue(), dict(
            sample=round(t1 - start, 3),
            vae=round(t2 - t1, 3),
            png=round(t3 - t2, 3),
            total=round(t3 - start, 3),
            steps=steps,
            cfg=cfg,
            predicted_steps=predicted,
            spectrum_mode=spectrum_mode,
            vae_tiled=tiled,
        )
