"""SM87 INT8 Linear inference. Prepare weights and compile before graph capture."""
import ctypes as C
from dataclasses import dataclass
from functools import lru_cache
import re
import torch
from .build87 import compile_one, load_prebuilt, source_id
from .configs import SPECS, baseline_id, unrolls

P = C.c_void_p


def _ok(cu, status):
    if status:
        msg = C.c_char_p()
        cu.cuGetErrorString(status, C.byref(msg))
        raise RuntimeError(f'CUDA driver {status} {msg.value!r}')


@lru_cache(None)
def _module(device, key, k):
    cu = C.CDLL('libcuda.so.1')
    cubin = load_prebuilt(key, k)
    if cubin is None:
        cubin, _ = compile_one(key, k)
    handle = P()
    _ok(cu, cu.cuModuleLoadData(C.byref(handle), cubin))
    return cu, handle


@lru_cache(None)
def _kernel(device, key, k, name):
    cu, module = _module(device, key, k)
    fn = P()
    _ok(cu, cu.cuModuleGetFunction(C.byref(fn), module, name.encode()))
    return cu, fn


def _get(key, k, symbol):
    return _kernel(torch.cuda.current_device(), *source_id(key, k), symbol)


def _launch(handle, grid, threads, smem, stream, *args):
    cu, fn = handle
    values = [C.c_int(a) if type(a) is int else P(a.data_ptr()) for a in args]
    ptrs = (P * len(values))(*(C.addressof(a) for a in values))
    _ok(cu, cu.cuLaunchKernel(fn, grid[0], grid[1], 1, threads, 1, 1, smem, P(stream), ptrs, None))


def _tensor(t, dtype, device, alignment=16):
    if t.device != device or t.dtype != dtype or not t.is_cuda or not t.is_contiguous() or t.data_ptr() % alignment:
        raise ValueError(f'expected contiguous {dtype} on {device} aligned to {alignment} bytes')


def _shape(m, k, n, g):
    if (
        not 0 < m <= 65535
        or not 0 < k <= 8192
        or not 0 < n <= 65536
        or type(g) is not int
        or g not in (64, 256)
        or k % g
        or n % 64
        or m * n >= 2**31
    ):
        raise ValueError(f'invalid M,K,N,g {(m, k, n, g)}')


def _device(t):
    if not t.is_cuda or t.device.index != torch.cuda.current_device():
        raise ValueError('use the current CUDA device')
    if torch.cuda.get_device_capability(t.device) != (8, 7):
        raise RuntimeError('requires Orin SM87')
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('prepare outside CUDA graph capture')


def permute_k(a):
    rows, k = a.shape
    return a.view(rows, k // 64, 4, 4, 4).permute(0, 1, 3, 4, 2).contiguous().view(rows, k)


def pack_weight(w, perm=False, pack=False):
    n, k = w.shape
    if perm and pack:
        return w.view(n // 32, 32, k // 64, 4, 4, 4).permute(0, 2, 1, 4, 5, 3).contiguous().view(n // 32, k // 64, 32, 64)
    if perm:
        return permute_k(w)
    if pack:
        return w.view(n // 32, 32, k // 64, 64).transpose(1, 2).contiguous()
    return w


def unpack_weight(w, perm=False, pack=False):
    if pack:
        n, k = w.shape[0] * 32, w.shape[1] * 64
        w = w.transpose(1, 2).contiguous().view(n, k)
    if perm:
        n, k = w.shape
        w = w.view(n, k // 64, 4, 4, 4).permute(0, 1, 4, 2, 3).contiguous().view(n, k)
    return w


@dataclass(frozen=True)
class Plan:
    rot: str
    gemm: str

    @property
    def tag(self):
        return self.rot + '/' + self.gemm

    @property
    def perm(self):
        return self.rot.startswith('perm')

    @property
    def pack(self):
        return self.gemm in SPECS and bool(SPECS[self.gemm].pack)

    def validate(self, k, n, g):
        if self.gemm not in SPECS or n % SPECS[self.gemm].bn:
            raise ValueError(f'unknown GEMM or N incompatible with tile {self.tag}')
        if not re.fullmatch(r'(rot|pair|perm)[1248]', self.rot) or int(self.rot[-1]) not in unrolls(k, g):
            raise ValueError(f'invalid rotation for this K and g {self.rot}')


class WeightBank:
    def __init__(self, w, ws, g):
        _device(w)
        if w.ndim != 2:
            raise ValueError('expected INT8 W[N,K]')
        self.n, self.k = w.shape
        _shape(1, self.k, self.n, g)
        _tensor(w, torch.int8, w.device)
        _tensor(ws, torch.float32, w.device)
        if ws.numel() != self.n:
            raise ValueError('one weight scale per output column')
        self.ws, self.g = ws, g
        self.cache = {(False, False): w}

    def weight(self, plan):
        plan.validate(self.k, self.n, self.g)
        idx = (plan.perm, plan.pack)
        if idx not in self.cache:
            self.cache[idx] = pack_weight(self.cache[False, False], *idx)
        return self.cache[idx]

    def prepare(self, plan=None):
        return Linear87(self, plan or Plan('pair2', baseline_id(self.n)))


class Linear87:
    def __init__(self, bank, plan):
        _device(bank.ws)
        self.k, self.n, self.g = bank.k, bank.n, bank.g
        self.plan = plan
        self.w, self.ws = bank.weight(plan), bank.ws
        self.device = self.w.device
        u = int(plan.rot[-1])
        self.threads = self.k // (u * (4 if self.g == 64 else 8))
        self.rot = _get('rotate', 0, f'{plan.rot[:-1]}{self.g}_{u}')
        self.spec = SPECS[plan.gemm]
        self.mm = _get(plan.gemm, self.k, 'fused')

    def _validate(self, x):
        _tensor(x, torch.float16, self.device, 8)
        if x.ndim != 2 or x.shape[1] != self.k or torch.cuda.current_device() != self.device.index:
            raise ValueError('expected FP16 X[M,K] on current device')
        _shape(x.shape[0], self.k, self.n, self.g)

    def _quant(self, x, stream):
        m, k = x.shape
        xi = x.new_empty((m, k), dtype=torch.int8)
        xs = x.new_empty((m,), dtype=torch.float32)
        _launch(self.rot, (m, 1), self.threads, 0, stream, x, xi, xs)
        return xi, xs

    def _project(self, xi, xs, stream):
        m, k = xi.shape
        n = self.n
        y = xi.new_empty((m, n), dtype=torch.float16)
        sp = self.spec
        _launch(self.mm, (n // sp.bn, (m + sp.bm - 1) // sp.bm), sp.nt, 0, stream, xi, self.w, xs, self.ws, y, m, n, k)
        return y

    def __call__(self, x, finish=None):
        self._validate(x)
        stream = torch.cuda.current_stream().cuda_stream
        xi, xs = self._quant(x, stream)
        y = self._project(xi, xs, stream)
        return y if finish is None else finish(x, y)


def prepare(w, ws, g, plan=None):
    return WeightBank(w, ws, g).prepare(plan)
