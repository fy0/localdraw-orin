"""Offline precompiler to generate core/tcx/cubins/*.cubin and manifest.json.

No GPU or PyTorch required; only needs NVRTC (CUDA 11.8+ recommended for broad
forward compatibility across JetPack 6 / CUDA 12.x / CUDA 13.x drivers).
"""
from __future__ import annotations

import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import sys

TCX_DIR = Path(__file__).resolve().parent
CORE_DIR = TCX_DIR.parent
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from tcx import build87, build_x

CUBIN_DIR = TCX_DIR / 'cubins'

# Default set covering all live Anima SM87 plans plus primary MOSS SM87/SM89 plans.
SM87_LINEAR_SPECS = [
    ('rotate', 0),
    ('bpw', 2048),
    ('ref', 0),
    ('ref8', 0),
    ('aw', 3072),
]

BUILDX_SPECS = [
    (87, 'quant', 0, 'fp'),
    (87, 'ref', 0, 'fp'),
    (87, 'ref8', 0, 'fp'),
    (87, 'aw', 3072, 'fp'),
    (87, 'aw', 2048, 'fp'),
    (89, 'quant', 0, 'fp'),
    (89, 'a', 3072, 'bf'),
    (89, 'aw', 3072, 'bf'),
    (89, 'ar', 3072, 'bf'),
    (89, 'aw', 2048, 'fp'),
]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_digest(src: str, opts: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    h.update(src.replace('\r\n', '\n').encode('utf-8'))
    h.update(b'\0')
    h.update(json.dumps(list(opts)).encode('utf-8'))
    return h.hexdigest()


def _load_nvrtc(explicit: str | None = None):
    candidates = []
    if explicit:
        candidates.append(explicit)
    for env_key in ('TCX_NVRTC', 'TC87_NVRTC', 'TCX_NVRTC_87', 'TCX_NVRTC_89'):
        v = os.getenv(env_key)
        if v:
            candidates.append(v)
    if os.name == 'nt':
        for ver, dll in (('v11.8', 'nvrtc64_112_0.dll'), ('v12.1', 'nvrtc64_120_0.dll'), ('v12.2', 'nvrtc64_120_0.dll')):
            p = Path(r'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA') / ver / 'bin' / dll
            if p.is_file():
                candidates.append(str(p))
    else:
        candidates.extend(['libnvrtc.so.12', 'libnvrtc.so.11.2', 'libnvrtc.so'])

    last_err = None
    for path in dict.fromkeys(candidates):
        try:
            if os.name == 'nt' and Path(path).is_absolute():
                os.add_dll_directory(str(Path(path).parent))
            lib = c.CDLL(path)
            a, b = c.c_int(), c.c_int()
            if lib.nvrtcVersion(c.byref(a), c.byref(b)):
                raise RuntimeError('nvrtcVersion failed')
            lib.nvrtcGetErrorString.restype = c.c_char_p
            return lib, (a.value, b.value), path
        except OSError as exc:
            last_err = exc
    raise RuntimeError(f'No usable NVRTC library found (last error: {last_err})')


def _compile_raw(rtc, src: str, opts: tuple[str, ...], unit_name: str):
    def ok(rc):
        if rc:
            raise RuntimeError(rtc.nvrtcGetErrorString(rc).decode())

    full_opts = (*opts, '--ptxas-options=-v')
    p = c.c_void_p()
    ok(rtc.nvrtcCreateProgram(c.byref(p), src.encode('utf-8'), unit_name.encode('utf-8'), 0, None, None))
    try:
        argv = (c.c_char_p * len(full_opts))(*(v.encode('utf-8') for v in full_opts))
        rc = rtc.nvrtcCompileProgram(p, len(full_opts), argv)
        sz = c.c_size_t()
        ok(rtc.nvrtcGetProgramLogSize(p, c.byref(sz)))
        log_buf = c.create_string_buffer(sz.value)
        ok(rtc.nvrtcGetProgramLog(p, log_buf))
        log = log_buf.value.decode(errors='replace')
        if rc:
            raise RuntimeError(f'NVRTC failed for {unit_name} {full_opts}:\n{log}')
        ok(rtc.nvrtcGetCUBINSize(p, c.byref(sz)))
        blob = c.create_string_buffer(sz.value)
        ok(rtc.nvrtcGetCUBIN(p, blob))
        return blob.raw, log
    finally:
        rtc.nvrtcDestroyProgram(c.byref(p))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--nvrtc', default=None, help='Explicit path to NVRTC shared library')
    ap.add_argument('--out', type=Path, default=CUBIN_DIR)
    args = ap.parse_args()

    rtc, ver, lib_path = _load_nvrtc(args.nvrtc)
    print(f'Using NVRTC {ver[0]}.{ver[1]} ({lib_path})')
    args.out.mkdir(parents=True, exist_ok=True)

    manifest = {
        'schema': 1,
        'nvrtc': list(ver),
        'tc87': {},
        'tcx': {},
    }

    for key, k in SM87_LINEAR_SPECS:
        src, opts = build87.source(key, k)
        raw, log = _compile_raw(rtc, src, opts, 'tc87.cu')
        syms = list(build87.parse(log))
        spills = sum(1 for s in syms if s['spill_store'] or s['spill_load'])
        tag = f'{key}_k{k}' if k else key
        fname = f'tc87_{tag}.cubin'
        (args.out / fname).write_bytes(raw)
        manifest['tc87'][tag] = {
            'file': fname,
            'key': key,
            'k': k,
            'flags': list(opts),
            'source_sha256': _source_digest(src, opts),
            'cubin_sha256': _sha256(raw),
            'bytes': len(raw),
            'entries': len(syms),
            'spills': spills,
        }
        print(f'  [tc87] {fname}: {len(raw)} B, entries={len(syms)}, spills={spills}')

    for arch, key, k, dt in BUILDX_SPECS:
        src, opts = build_x.unit(arch, key, k, dt)
        raw, log = _compile_raw(rtc, src, opts, 'tcx.cu')
        syms = list(build_x.parse(log))
        spills = sum(1 for s in syms if s['spill_store'] or s['spill_load'])
        tag = f'sm{arch}_{key}_{dt}_{k}'
        fname = f'{tag}.cubin'
        (args.out / fname).write_bytes(raw)
        manifest['tcx'][tag] = {
            'file': fname,
            'arch': arch,
            'key': key,
            'k': k,
            'dtype': dt,
            'flags': list(opts),
            'source_sha256': _source_digest(src, opts),
            'cubin_sha256': _sha256(raw),
            'bytes': len(raw),
            'entries': len(syms),
            'spills': spills,
        }
        print(f'  [tcx]  {fname}: {len(raw)} B, entries={len(syms)}, spills={spills}')

    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    total = sum(e['bytes'] for grp in ('tc87', 'tcx') for e in manifest[grp].values())
    print(f'Wrote manifest.json ({len(manifest["tc87"]) + len(manifest["tcx"])} cubins, {total / 1024:.1f} KiB total)')


if __name__ == '__main__':
    main()
