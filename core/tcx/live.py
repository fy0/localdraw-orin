"""Runtime integration for SM87 INT8 ConvRot kernels on Anima with safe FP16 fallback."""
import json
import os
import sys
import torch
from safetensors import safe_open


def raw(f, key, group):
    info = json.loads(bytes(f.get_tensor(key + '.comfy_quant').tolist()))
    if not info.get('convrot') or info['convrot_groupsize'] != group:
        raise ValueError('unexpected quantization')
    return (
        f.get_tensor(key + '.weight').cuda().contiguous(),
        f.get_tensor(key + '.weight_scale').cuda().float().contiguous(),
    )


def original(x, w, s, g, bias):
    from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight

    weight = dequantize_int8_convrot_weight(w, s.reshape(-1, 1), g)
    return torch.nn.functional.linear(x, weight.to(x.dtype), bias)


def anima_ops(f, net, guard):
    from .linear87 import Plan, prepare, unpack_weight

    plans = {
        (2048, 2048): Plan('perm2', 'bpw'),
        (2048, 8192): Plan('perm2', 'ref'),
        (8192, 2048): Plan('perm4', 'ref'),
    }

    def bind(op, bias):
        def projection(x):
            a = x.reshape(-1, op.k).contiguous()
            if a.size(0) != 3952 or a.dtype != torch.float16:
                return original(x, unpack_weight(op.w, op.plan.perm, op.plan.pack), op.ws, 256, bias)
            y = op(a if a.data_ptr() % 8 == 0 else a.clone())
            if bias is not None:
                y.add_(bias)
            return y.view(*x.shape[:-1], op.n)

        return projection

    for name, m in net.named_modules():
        if not name.startswith('blocks.') or not isinstance(m, torch.nn.Linear):
            continue
        plan = plans.get((m.in_features, m.out_features))
        if plan is None:
            continue
        guard()
        w, s = raw(f, 'model.diffusion_model.' + name, 256)
        yield m, bind(prepare(w, s, 256, plan), m.bias)


def configure(net, file, guard, width, height, kind, arch):
    if kind != 'anima' or arch != 87:
        return
    if getattr(net, '_tcx_attempted', False) or width * height != 832 * 1216:
        return
    net._tcx_attempted = True
    if os.getenv('LOCALDRAW_TCX_DISABLE') == '1':
        return
    guard()
    from pathlib import Path

    if int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0]) < 5 * 1048576:
        return
    try:
        with safe_open(str(file), framework='pt', device='cpu') as f:
            pending = list(anima_ops(f, net, guard))
        if len(pending) != 224:
            raise ValueError('layout')
    except (MemoryError, torch.cuda.OutOfMemoryError):
        raise
    except Exception as exc:
        print('TCX FP16 fallback', type(exc).__name__, str(exc)[:140], file=sys.stderr, flush=True)
        return
    for layer, projection in pending:
        layer.forward = projection
        layer.comfy_force_forward = True
        layer.weight = None
    net._tcx_active = len(pending)
    torch.cuda.empty_cache()
    print('TCX active', kind, arch, len(pending), file=sys.stderr, flush=True)
