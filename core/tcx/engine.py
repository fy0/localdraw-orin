"""Opt-in linear base paths for SM87 and SM89 INT8 ConvRot."""
import ctypes as c
from functools import lru_cache
import importlib.metadata
import json
import os
from pathlib import Path
import threading
import torch
from .build_x import compile_one, digest, load_prebuilt, runtime
from .targets import CASES, MOSS_CASES, TABLE, check_case, family, partitions, precision

P = c.c_void_p
DT = {'fp': torch.float16, 'bf': torch.bfloat16}


def check_device(arch, device=None):
    i = torch.cuda.current_device() if device is None else int(device)
    if arch not in (87, 89) or torch.cuda.get_device_capability(i) != divmod(arch, 10):
        raise RuntimeError(f'Need a real sm_{arch} device on cuda:{i}')
    return i


def fingerprint(arch):
    i = check_device(arch)
    try:
        ck = importlib.metadata.version('comfy-kitchen')
    except importlib.metadata.PackageNotFoundError:
        ck = None
    return dict(
        schema=5,
        arch=arch,
        os=os.name,
        device=torch.cuda.get_device_name(i),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        nvrtc=list(runtime(arch)[1]),
        ck=ck,
        code=digest(arch),
        disable_cutlass=os.environ.get('COMFY_KITCHEN_DISABLE_CUTLASS', '0'),
    )


def _ok(cu, rc):
    if rc:
        detail = c.c_char_p()
        cu.cuGetErrorString(rc, c.byref(detail))
        raise RuntimeError(f'CUDA {rc} {detail.value!r}')


@lru_cache(None)
def _module(arch, index, key, k, dt):
    cu = c.WinDLL('nvcuda.dll') if os.name == 'nt' else c.CDLL('libcuda.so.1')
    binary = load_prebuilt(arch, key, k, dt)
    if binary is None:
        binary, _ = compile_one(arch, key, k, dt)
    module = P()
    _ok(cu, cu.cuModuleLoadData(c.byref(module), binary))
    return cu, module


@lru_cache(None)
def _entry(arch, index, key, k, dt, name):
    cu, module = _module(arch, index, key, k, dt)
    fn = P()
    _ok(cu, cu.cuModuleGetFunction(c.byref(fn), module, name.encode()))
    return cu, fn


_buffers = threading.local()


def _arguments(arity):
    if arity not in (3, 8, 9):
        raise ValueError('unexpected kernel ABI')
    slots = [c.c_int() if 5 <= i <= 7 else P() for i in range(arity)]
    return slots, (P * arity)(*(c.addressof(v) for v in slots))


def _run(entry, grid, threads, stream, *args):
    cu, fn = entry
    n = len(args)
    try:
        free = _buffers.free[n]
    except AttributeError:
        _buffers.free = {3: [], 8: [], 9: []}
        free = _buffers.free[n]
    frame = free.pop() if free else _arguments(n)
    slots, ptrs = frame
    try:
        for slot, arg in zip(slots, args):
            slot.value = arg if type(arg) is int or arg is None else arg.data_ptr()
        _ok(cu, cu.cuLaunchKernel(fn, *grid, 1, threads, 1, 1, 0, P(stream), ptrs, None))
    finally:
        free.append(frame)


def k_permute(w):
    n, k = w.shape
    return w.view(n, k // 64, 4, 4, 4).permute(0, 1, 3, 4, 2).contiguous().view(n, k)


def layout(tag):
    if tag in ('fp16', 'bf16'):
        return tag
    if tag.startswith('p'):
        return 'permuted'
    return 'raw'


def contiguous(x):
    a = x.contiguous().view(-1, x.shape[-1])
    return a.clone() if a.data_ptr() % 8 else a


def _require(t, dtype, device, alignment, name):
    if (
        t.dtype != dtype
        or t.device != device
        or not t.is_cuda
        or not t.is_contiguous()
        or t.data_ptr() % alignment
    ):
        raise ValueError(f'{name} must be contiguous {dtype} on {device}, {alignment}-byte aligned')


class Native:
    def __init__(self, arch, dt, k, n, g, tag):
        i = check_device(arch)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('compile and prepare outside graph capture')
        if dt not in DT or (arch == 87 and dt != 'fp'):
            raise ValueError('unsupported precision')
        if type(g) != int or g not in (64, 256) or not 0 < k <= 8192 or k % g or not 0 < n <= 65536 or tag.count('/') != 1:
            raise ValueError('bad dimensions, group or implementation')
        core, delimiter, width = tag.partition('@')
        self.stripe = 0
        if delimiter:
            if (arch, dt, k, n, g) != (89, 'bf', 3072, 9216, 256) or tag not in ('q4/ar@896', 'q4/a7@384'):
                raise ValueError('stripe only supports configured QKV plans')
            self.stripe = int(width)
        r, name = core.split('/')
        if r not in ('q1', 'q2', 'q4', 'q8', 'p1', 'p2', 'p4', 'p8') or name not in TABLE[arch]:
            raise ValueError('bad plan')
        u = int(r[1])
        if g == 256 and u == 8:
            raise ValueError('bad unroll')
        self.t, rem = divmod(k, (4 if g == 64 else 8) * u)
        self.tile = t = TABLE[arch][name]
        if rem or not 32 <= self.t <= 512 or self.t % 32 or n % t.bn:
            raise ValueError('tile incompatible with K/N')
        self.device = torch.device('cuda', i)
        self.dt = DT[dt]
        self.arch, self.k, self.n, self.g, self.tag = arch, k, n, g, tag
        self.kind = (arch, dt, k, g, r.startswith('p'))
        qsymbol = f"{'perm' if r[0] == 'p' else 'pair'}{g}_{u}" if arch == 87 else f'{r[0]}_{dt}{g}_{u}'
        self.qfn = _entry(arch, i, 'quant', 0, 'fp', qsymbol)
        self.mfn = _entry(arch, i, name, 0 if t.origin == 'ref' else k, dt, 'fused')

    def validate(self, x):
        if (
            x.ndim < 2
            or x.shape[-1] != self.k
            or x.dtype != self.dt
            or x.device != self.device
            or torch.cuda.current_device() != self.device.index
        ):
            return False
        m = x.numel() // self.k
        return 0 < m <= 65535 and m * self.n < 2**31

    def quant(self, a, stream):
        m = a.shape[0]
        q = a.new_empty((m, self.k), dtype=torch.int8)
        s = a.new_empty((m,), dtype=torch.float32)
        _run(self.qfn, (m, 1), self.t, stream, a, q, s)
        return q, s

    def forward(self, a, w, ws, bias, stream):
        if not self.stripe:
            q, xs = self.quant(a, stream)
            return self.mm(q, xs, w, ws, bias, stream)
        out = a.new_empty((len(a), self.n), dtype=self.dt)
        start = 0
        for rows in partitions(len(a), self.stripe):
            end = start + rows
            q, xs = self.quant(a[start:end], stream)
            self.mm(q, xs, w, ws, bias, stream, output=out[start:end])
            del q, xs
            start = end
        return out

    def mm(self, q, xs, w, ws, bias, stream, output=None):
        m, k = q.shape
        t, n = self.tile, self.n
        y = q.new_empty((m, n), dtype=self.dt) if output is None else output
        if output is not None:
            _require(output, self.dt, self.device, 16, 'output')
            if output.shape != (m, n):
                raise ValueError('output slice shape')
        args = (q, w, xs, ws, y, m, n, k)
        if t.origin == 'new':
            args += (bias,)
        _run(self.mfn, (n // t.bn, (m + t.bm - 1) // t.bm), t.threads, stream, *args)
        if t.origin != 'new' and bias is not None:
            y.add_(bias)
        return y


def dequant(w, s, g, dtype):
    try:
        from comfy_kitchen.backends.eager.quantization import dequantize_int8_convrot_weight as fn
    except ImportError:
        base = w.new_tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
        h = base
        while h.shape[0] < g:
            h = torch.kron(h, base)
        h = h / (g**0.5)

        def fn(q, ss, size):
            return ((q.float() * ss).reshape(-1, size) @ h).reshape_as(q)

    out = w.new_empty(w.shape, dtype=dtype)
    with torch.autocast(device_type=w.device.type, enabled=False):
        for j in range(0, len(w), 128):
            out[j : j + 128].copy_(fn(w[j : j + 128], s.view(-1, 1)[j : j + 128], g))
    return out


class Projection:
    def __init__(self, arch, dt, w, s, bias, g, tag):
        i = check_device(arch)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('prepare outside capture')
        if w.ndim != 2 or type(g) != int or g not in (64, 256) or w.shape[1] % g:
            raise ValueError('bad matrix/group')
        self.n, self.k = w.shape
        self.device = torch.device('cuda', i)
        self.dt, self.tag, self.g = DT[dt], tag, g
        self.native = None
        if tag in ('fp16', 'bf16'):
            if tag != dt + '16':
                raise ValueError('mismatched reference')
            _require(w, DT[dt], self.device, 2, 'W')
            s = None
        else:
            _require(w, torch.int8, self.device, 16, 'W')
            _require(s, torch.float32, self.device, 8, 'scales')
            if s.numel() != self.n:
                raise ValueError('scale count')
            if tag == 'ck':
                import comfy_kitchen as ck

                self.ck = ck.int8_linear
            else:
                self.native = Native(arch, dt, self.k, self.n, g, tag)
        if bias is not None:
            _require(bias, self.dt, self.device, 4, 'bias')
            if bias.shape != (self.n,):
                raise ValueError('bias shape')
        self.w, self.s, self.bias = w, s, bias

    def accepts(self, x):
        if self.native is not None:
            return self.native.validate(x)
        return (
            x.ndim >= 2
            and x.shape[-1] == self.k
            and x.numel() > 0
            and x.dtype == self.dt
            and x.device == self.device
            and torch.cuda.current_device() == self.device.index
        )

    def __call__(self, x):
        if not self.accepts(x):
            raise ValueError('unsupported input for prepared projection')
        if self.tag in ('fp16', 'bf16'):
            return torch.nn.functional.linear(x, self.w, self.bias)
        if self.tag == 'ck':
            return self.ck(x, self.w, self.s, bias=self.bias, out_dtype=x.dtype, convrot=True, convrot_groupsize=self.g)
        stream = torch.cuda.current_stream().cuda_stream
        return self.native.forward(contiguous(x), self.w, self.s, self.bias, stream).view(*x.shape[:-1], self.n)


class Routed:
    def __init__(self, ops, observer=None, name=''):
        self.ops, self.observer, self.name = ops, observer, name
        if len({p.w.data_ptr() for p in ops.values()}) != 1:
            raise ValueError('one layer must share one physical layout')

    def __call__(self, x, fallback=None):
        m = x.numel() // x.shape[-1] if x.ndim >= 2 and x.shape[-1] else -1
        op = self.ops.get(m)
        if op is not None and getattr(op, 'g', None) == 256 and getattr(op, 'n', None) == 9216:
            if x.ndim != 2 and not (x.ndim == 3 and x.shape[0] == 1):
                op = None
        if op is None or not op.accepts(x):
            if self.observer:
                self.observer.route(self.name, 'fallback', 'input/shape')
            if fallback is None:
                raise ValueError('provide original base path for unsupported input')
            return fallback(x)
        if self.observer:
            self.observer.route(self.name, op.tag)
            if hasattr(self.observer, 'buckets'):
                self.observer.buckets[self.name, op.tag, m] += 1
        return op(x)


def prepare(arch, w, s, bias, g, choices, *, observer=None, name='', guard=None, ledger=None):
    if guard:
        guard()
    if not choices or w.ndim != 2 or w.dtype != torch.int8:
        raise ValueError('need raw INT8 W')
    n, k = w.shape
    if len({layout(v) for v in choices.values()}) != 1:
        raise ValueError('mixed physical layouts')
    for case, tag in choices.items():
        check_case(arch, case, tag)
        if CASES[case][1:] != (k, n, g):
            raise ValueError('metadata mismatch, never change g')
    i = check_device(arch)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('prepare outside capture')
    dev = torch.device('cuda', i)
    dt = precision(arch, next(iter(choices)))
    if s.numel() not in (1, n) or not s.is_floating_point():
        raise ValueError('FP32 row scales required')
    w = w.to(dev).contiguous()
    s = s.to(device=dev, dtype=torch.float32).reshape(-1, 1).expand(n, 1).contiguous()
    if bias is not None:
        bias = bias.to(device=dev, dtype=DT[dt]).contiguous()
    how = layout(next(iter(choices.values())))
    if how == 'permuted':
        w = k_permute(w)
    if how in ('fp16', 'bf16'):
        w = dequant(w, s, g, DT[dt])
    if ledger:
        ledger.track('layouts' if how == 'permuted' else 'weights', w)
        if how not in ('fp16', 'bf16'):
            ledger.track('weights', s)
        if bias is not None:
            ledger.track('weights', bias)
    ops = {CASES[c][0]: Projection(arch, dt, w, s, bias, g, tag) for c, tag in choices.items()}
    return Routed(ops, observer, name)
