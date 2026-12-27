"""Standalone MOSS Mini encoder projection adapter (bundled, no custom_nodes dependency)."""
from __future__ import annotations

import functools
from pathlib import Path

import torch
from safetensors import safe_open

ADAPTER_FORMAT = 'potatoforge_moss_encoder_projection_v1'
REQUIRED_TENSORS = ('weight', 'mean_in', 'std_in', 'mean_out', 'std_out')
OPTIONAL_TENSORS = ('sink',)
OUT_DIM = 4096

_DEVICE_CACHE: dict[tuple, dict] = {}


def parse_taps(text: str) -> list[int]:
    taps = [int(part) for part in text.replace(' ', '').split(',') if part]
    if not taps:
        raise ValueError(f'抽头列表为空：{text!r}')
    return taps


def to_comfy_taps(taps: list[int], num_layers: int) -> list[int]:
    return [num_layers + 1 + tap if tap < 0 else tap for tap in taps]


def load_adapter(path: str | Path) -> dict:
    file = Path(str(path).strip().strip('"'))
    try:
        stat = file.stat()
    except OSError as error:
        raise ValueError(f'找不到适配器：{file}') from error
    return _load_adapter_cached(str(file.resolve()), stat.st_mtime_ns, stat.st_size)


@functools.lru_cache(maxsize=8)
def _load_adapter_cached(resolved: str, mtime_ns: int, size: int) -> dict:
    file = Path(resolved)
    with safe_open(str(file), framework='pt') as handle:
        meta = handle.metadata() or {}
        missing = [name for name in REQUIRED_TENSORS if name not in handle.keys()]
        if missing:
            raise ValueError(f'{file.name} 缺少张量：{missing}')
        keys = tuple(name for name in (*REQUIRED_TENSORS, *OPTIONAL_TENSORS) if name in handle.keys())
        tensors = {name: handle.get_tensor(name).float() for name in keys}

    fmt = meta.get('format', '')
    if fmt and fmt != ADAPTER_FORMAT:
        raise ValueError(f'适配器格式是 {fmt}，仅支持 {ADAPTER_FORMAT}')

    weight = tensors['weight']
    if weight.ndim != 2 or weight.shape[1] != OUT_DIM:
        raise ValueError(f'weight 形状应为 [d_in, {OUT_DIM}]，实际 {tuple(weight.shape)}')
    d_in = int(weight.shape[0])
    for name in ('mean_in', 'std_in'):
        if int(tensors[name].shape[0]) != d_in:
            raise ValueError(f'{name} 长度应为 {d_in}，实际 {int(tensors[name].shape[0])}')
    for name in ('mean_out', 'std_out'):
        if int(tensors[name].numel()) != OUT_DIM:
            raise ValueError(f'{name} 长度应为 {OUT_DIM}，实际 {int(tensors[name].numel())}')
    if 'sink' in tensors and int(tensors['sink'].numel()) != OUT_DIM:
        raise ValueError(f'sink 长度应为 {OUT_DIM}，实际 {int(tensors["sink"].numel())}')
    for name in ('std_in', 'std_out'):
        if bool((tensors[name] <= 0).any()):
            raise ValueError(f'{name} 必须为正数')
    for name, value in tensors.items():
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f'{name} 含非有限值')

    if 'sink' in tensors:
        tensors['sink'] = tensors['sink'].reshape(-1)
    return {
        **tensors,
        'key': (resolved, mtime_ns, size),
        'meta': meta,
        'taps': parse_taps(meta['taps']) if meta.get('taps') else [-1],
    }


def adapter_on(loaded: dict, device: torch.device) -> dict:
    if device.type == 'cpu':
        return loaded
    key = (loaded['key'], str(device))
    hit = _DEVICE_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_DEVICE_CACHE) > 15:
        _DEVICE_CACHE.clear()
    moved = {
        name: loaded[name].to(device)
        for name in (*REQUIRED_TENSORS, *OPTIONAL_TENSORS)
        if name in loaded
    }
    _DEVICE_CACHE[key] = moved
    return moved


def clear_cache() -> None:
    _DEVICE_CACHE.clear()
    _load_adapter_cached.cache_clear()


class ProjectedClip:
    """Wrap a ComfyUI CLIP instance to apply learned per-token projection."""

    def __init__(self, clip, adapter_path: str | Path) -> None:
        self._clip = clip
        self._adapter_path = str(adapter_path)
        loaded = load_adapter(self._adapter_path)
        self._loaded = loaded
        self._taps = list(loaded['taps'])
        inner = getattr(clip.cond_stage_model, clip.cond_stage_model.clip)
        self._layer_idx = to_comfy_taps(self._taps, int(inner.num_layers))

    def __getattr__(self, name: str):
        return getattr(self._clip, name)

    def _project(self, cond: torch.Tensor) -> torch.Tensor:
        if cond.ndim != 4:
            raise ValueError(f'期望多抽头输出 [B, taps, T, H]，实际 {tuple(cond.shape)}')
        batch, n_taps, n_tok, hidden = cond.shape
        feats = cond.permute(0, 2, 1, 3).reshape(batch, n_tok, n_taps * hidden)
        device = feats.device
        feats = feats.float()
        d_in = int(feats.shape[-1])
        if d_in != int(self._loaded['weight'].shape[0]):
            raise ValueError(
                f'抽头拼接后是 {d_in} 维，适配器需要 {int(self._loaded["weight"].shape[0])} 维'
            )

        out_batch = []
        w = adapter_on(self._loaded, device)
        head = w['sink'].unsqueeze(0) if 'sink' in w else None
        for row in feats:
            body = row[1:] if head is not None else row
            z = (body - w['mean_in']) / w['std_in']
            proj = (z @ w['weight'] * w['std_out'] + w['mean_out']).half().float()
            if not bool(torch.isfinite(proj).all()):
                raise ValueError('投影结果含 NaN/Inf，适配器或输入特征异常')
            out_batch.append(torch.cat([head, proj], dim=0) if head is not None else proj)
        return torch.stack(out_batch, dim=0).to(cond.dtype)

    def encode_from_tokens(self, tokens, return_pooled=False, return_dict=False):
        previous = getattr(self._clip, 'layer_idx', None)
        self._clip.layer_idx = self._layer_idx
        try:
            encoded = self._clip.encode_from_tokens(
                tokens, return_pooled=return_pooled, return_dict=return_dict
            )
        finally:
            self._clip.layer_idx = previous

        if return_dict:
            out = dict(encoded)
            out['cond'] = self._project(out['cond'])
            return out
        if return_pooled:
            cond, pooled = encoded
            return self._project(cond), pooled
        return self._project(encoded)

    def encode_from_tokens_scheduled(
        self, tokens, unprojected=False, add_dict: dict | None = None, show_pbar=True
    ):
        previous = getattr(self._clip, 'layer_idx', None)
        self._clip.layer_idx = self._layer_idx
        try:
            out = self._clip.encode_from_tokens_scheduled(
                tokens,
                unprojected=unprojected,
                add_dict=add_dict or {},
                show_pbar=show_pbar,
            )
        finally:
            self._clip.layer_idx = previous
        return [[self._project(cond), meta] for cond, meta in out]

    def clone(self, *args, **kwargs):
        return ProjectedClip(self._clip.clone(*args, **kwargs), self._adapter_path)
