"""Compile SM87 cubins with NVRTC only. No torch, driver or GPU needed."""
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import re
from functools import lru_cache
from .configs import SPECS

ROOT = Path(__file__).resolve().parent
CUBIN_DIR = ROOT / 'cubins'
P = C.c_void_p


@lru_cache(None)
def nvrtc():
    name = os.getenv('TC87_NVRTC', 'libnvrtc.so.12')
    try:
        lib = C.CDLL(name)
    except OSError as e:
        raise RuntimeError('Set TC87_NVRTC to the full path of libnvrtc.so.12') from e
    lib.nvrtcGetErrorString.restype = C.c_char_p
    return lib


def version():
    a, b = C.c_int(), C.c_int()
    if nvrtc().nvrtcVersion(C.byref(a), C.byref(b)):
        raise RuntimeError('nvrtcVersion failed')
    return f'{a.value}.{b.value}'


def source_id(key, k=0):
    if key == 'rotate':
        return key, 0
    return key, k if SPECS[key].fixed else 0


@lru_cache(None)
def source(key, k=0):
    options = ('--gpu-architecture=sm_87', '--std=c++17')
    ref = ROOT / 'reference'
    kernels = ROOT / 'kernels'
    if key == 'rotate':
        src = (kernels / 'rotate.cu').read_text(encoding='utf8')
    else:
        using_ref = key.startswith('ref')
        src = ((ref / 'fused.cu') if using_ref else (kernels / 'gemm.cu')).read_text(encoding='utf8')
        if SPECS[key].fixed and (k <= 0 or k > 8192 or k % 64):
            raise ValueError(f'invalid FIX_K={k}')
        options += SPECS[key].options(k, ref=using_ref)
    return src, options


def _source_digest(src, opts):
    h = hashlib.sha256()
    h.update(src.replace('\r\n', '\n').encode('utf-8'))
    h.update(b'\0')
    h.update(json.dumps(list(opts)).encode('utf-8'))
    return h.hexdigest()


def load_prebuilt(key, k=0):
    """Load precompiled SM87 CUBIN directly without NVRTC when hashes match."""
    if os.getenv('LOCALDRAW_TCX_JIT') == '1':
        return None
    manifest_path = CUBIN_DIR / 'manifest.json'
    if not manifest_path.is_file():
        return None
    key, k = source_id(key, k)
    tag = f'{key}_k{k}' if k else key
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        entry = manifest.get('tc87', {}).get(tag)
        if not entry:
            return None
        src, opts = source(key, k)
        if entry.get('source_sha256') != _source_digest(src, opts):
            return None
        cubin_path = CUBIN_DIR / entry['file']
        raw = cubin_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry.get('cubin_sha256'):
            return None
        return raw
    except (OSError, ValueError, KeyError):
        return None


def compile_one(key, k=0, verbose=False):
    src, opts = source(key, k)
    opts += ('--ptxas-options=-v',) if verbose else ()
    rtc = nvrtc()

    def check(status):
        if status:
            raise RuntimeError(rtc.nvrtcGetErrorString(status).decode())

    prog, size = P(), C.c_size_t()
    check(rtc.nvrtcCreateProgram(C.byref(prog), src.encode(), b'tc87.cu', 0, None, None))
    try:
        options = (C.c_char_p * len(opts))(*(x.encode() for x in opts))
        rc = rtc.nvrtcCompileProgram(prog, len(opts), options)
        check(rtc.nvrtcGetProgramLogSize(prog, C.byref(size)))
        logs = C.create_string_buffer(size.value)
        check(rtc.nvrtcGetProgramLog(prog, logs))
        log = logs.value.decode(errors='replace')
        if rc:
            raise RuntimeError(f'{key} K={k} failed, NVRTC {rc}\n{log}')
        check(rtc.nvrtcGetCUBINSize(prog, C.byref(size)))
        buf = C.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(prog, buf))
        return buf, log
    finally:
        rtc.nvrtcDestroyProgram(C.byref(prog))


def source_hash():
    h = hashlib.sha256()
    for f in [
        ROOT / 'configs.py',
        ROOT / 'linear87.py',
        ROOT / 'build87.py',
        ROOT / 'reference/fused.cu',
        *sorted((ROOT / 'kernels').glob('*.cu')),
    ]:
        if f.is_file():
            h.update(f.read_bytes().replace(b'\r\n', b'\n'))
    return h.hexdigest()


def parse(log):
    for part in log.split("Compiling entry function '")[1:]:
        symbol = part.split("'")[0]

        def number(regex, default=None):
            m = re.search(regex, part)
            if m:
                return int(m[1])
            if default is None:
                raise ValueError('unrecognized ptxas output for ' + symbol)
            return default

        yield dict(
            symbol=symbol,
            registers=number(r'Used (\d+) registers'),
            static_smem=number(r'(\d+) bytes smem', 0),
            stack=number(r'(\d+) bytes stack frame'),
            spill_store=number(r'(\d+) bytes spill stores'),
            spill_load=number(r'(\d+) bytes spill loads'),
        )
