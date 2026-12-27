"""Offline NVRTC builder. Explicit target and toolkit. Does not import PyTorch."""
import argparse
import csv
import ctypes as c
import hashlib
import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path
import re
import sys
from .targets import TABLE, CASES, MENUS, family, precision

HERE = Path(__file__).resolve().parent
CUBIN_DIR = HERE / 'cubins'
DLL_DIRS = []
P = c.c_void_p
CFLAGS = {87: ('--gpu-architecture=sm_87', '--std=c++17'), 89: ('--gpu-architecture=sm_89', '--std=c++17')}


def libraries(arch):
    if arch not in CFLAGS:
        raise ValueError(arch)
    override = os.getenv(f'TCX_NVRTC_{arch}')
    if override:
        yield str(Path(override).resolve())
        return
    major = 13 if arch == 89 else 12
    if os.name == 'nt':
        dirs = []
        spec = importlib.util.find_spec('torch')
        if spec and spec.origin:
            dirs.append(Path(spec.origin).parent / 'lib')
        for v in (os.getenv('CUDA_PATH'), os.getenv(f'CUDA_PATH_V{major}_0')):
            if v:
                dirs += [Path(v) / 'bin' / 'x64', Path(v) / 'bin' / 'x86_64', Path(v) / 'bin']
        for s in sys.path:
            if s and Path(s).is_absolute():
                dirs.extend([
                    Path(s) / 'nvidia' / f'cu{major}' / 'bin' / 'x86_64',
                    Path(s) / 'nvidia' / f'cu{major}' / 'bin',
                    Path(s) / 'nvidia' / 'cuda_nvrtc' / 'bin',
                ])
        for folder in dirs:
            if folder.is_dir():
                for f in sorted(folder.glob('nvrtc*.dll')):
                    if 'builtins' not in f.name.lower() and 'alt' not in f.name.lower() and (
                        str(major) in f.name or f.name.startswith('nvrtc-')
                    ):
                        yield str(f.resolve())
        yield f'nvrtc64_{major}0_0.dll'
        yield f'nvrtc64_{major}_0.dll'
    else:
        yield f'libnvrtc.so.{major}'


@lru_cache(None)
def runtime(arch):
    failures = []
    for name in dict.fromkeys(libraries(arch)):
        try:
            if os.name == 'nt' and Path(name).is_absolute():
                DLL_DIRS.append(os.add_dll_directory(str(Path(name).parent)))
            lib = c.CDLL(name)
            a, b = c.c_int(), c.c_int()
            if lib.nvrtcVersion(c.byref(a), c.byref(b)):
                raise RuntimeError('nvrtcVersion failed')
            version = (a.value, b.value)
            if version != ((13, 0) if arch == 89 else (12, 2)):
                failures.append(f'{name} wrong version {version}')
                continue
            lib.nvrtcGetErrorString.restype = c.c_char_p
            return lib, version
        except (OSError, AttributeError) as exc:
            failures.append(f'{name} {exc}')
    raise RuntimeError(f'Set TCX_NVRTC_{arch} to the matching library. ' + str(failures))


def unit(arch, key, k=0, dtype='fp'):
    opts = CFLAGS[arch]
    if arch == 87 and dtype != 'fp':
        raise ValueError('SM87 extension is FP16 only')
    if key == 'quant':
        src = 'kernels/rotate.cu' if arch == 87 else 'kernels89/quant.cu'
    else:
        t = TABLE[arch][key]
        src = {'ref': 'reference/fused.cu', 'prev': 'kernels/gemm.cu', 'new': 'kernels89/mm.cu'}[t.origin]
        opts += t.macros(k, dtype)
    return (HERE / src).read_text(encoding='utf8'), opts


def _source_digest(src, opts):
    h = hashlib.sha256()
    h.update(src.replace('\r\n', '\n').encode('utf-8'))
    h.update(b'\0')
    h.update(json.dumps(list(opts)).encode('utf-8'))
    return h.hexdigest()


def load_prebuilt(arch, key, k=0, dtype='fp'):
    """Load precompiled SM87/SM89 CUBIN directly without NVRTC when hashes match."""
    if os.getenv('LOCALDRAW_TCX_JIT') == '1':
        return None
    manifest_path = CUBIN_DIR / 'manifest.json'
    if not manifest_path.is_file():
        return None
    tag = f'sm{arch}_{key}_{dtype}_{k}'
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        entry = manifest.get('tcx', {}).get(tag)
        if not entry:
            return None
        src, opts = unit(arch, key, k, dtype)
        if entry.get('source_sha256') != _source_digest(src, opts):
            return None
        raw = (CUBIN_DIR / entry['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry.get('cubin_sha256'):
            return None
        return raw
    except (OSError, ValueError, KeyError):
        return None


def compile_one(arch, key, k=0, dtype='fp', verbose=False):
    rtc, _ = runtime(arch)
    src, opts = unit(arch, key, k, dtype)
    if verbose:
        opts += ('--ptxas-options=-v',)

    def ok(rc):
        if rc:
            raise RuntimeError(rtc.nvrtcGetErrorString(rc).decode())

    p = P()
    ok(rtc.nvrtcCreateProgram(c.byref(p), src.encode(), b'tcx.cu', 0, None, None))
    try:
        argv = (c.c_char_p * len(opts))(*(v.encode() for v in opts))
        rc = rtc.nvrtcCompileProgram(p, len(opts), argv)
        size = c.c_size_t()
        ok(rtc.nvrtcGetProgramLogSize(p, c.byref(size)))
        log = c.create_string_buffer(size.value)
        ok(rtc.nvrtcGetProgramLog(p, log))
        logs = log.value.decode(errors='replace')
        if rc:
            raise RuntimeError(f'sm_{arch}/{key}/{k}/{dtype}\n{logs}')
        ok(rtc.nvrtcGetCUBINSize(p, c.byref(size)))
        blob = c.create_string_buffer(size.value)
        ok(rtc.nvrtcGetCUBIN(p, blob))
        return blob, logs
    finally:
        rtc.nvrtcDestroyProgram(c.byref(p))


def jobs(arch):
    runs = {('quant', 0, 'fp')}
    for case, (_, k, n, g) in CASES.items():
        for tag in MENUS[arch][family(case)]:
            _, name = tag.split('@')[0].split('/')
            t = TABLE[arch][name]
            runs.add((name, 0 if t.origin == 'ref' else k, precision(arch, case)))
    for dt in (['fp', 'bf'] if arch == 89 else ['fp']):
        runs.update(('small', k, dt) for k in (128, 256, 640, 3072))
        runs.update((name, 3072, dt) for name in ('bw', 'ar'))
    return sorted(runs)


def digest(arch):
    h = hashlib.sha256(str(arch).encode())
    for name in ('targets.py', 'build_x.py', 'engine.py'):
        p = HERE / name
        if p.is_file():
            h.update(p.read_text(encoding='utf8').encode())
    for spec in jobs(arch):
        src, opts = unit(arch, *spec)
        h.update(src.encode())
        h.update(repr(opts).encode())
    return h.hexdigest()


def parse(log):
    for part in log.split("Compiling entry function '")[1:]:
        def get(pattern, default=None):
            m = re.search(pattern, part)
            if m:
                return int(m[1])
            if default is not None:
                return default
            raise RuntimeError(part[:800])

        yield dict(
            symbol=part.split("'")[0],
            registers=get(r'Used (\d+) registers'),
            shared=get(r'(\d+) bytes smem', 0),
            stack=get(r'(\d+) bytes stack frame'),
            spill_store=get(r'(\d+) bytes spill stores'),
            spill_load=get(r'(\d+) bytes spill loads'),
        )
