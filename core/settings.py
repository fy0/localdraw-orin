"""Cross-platform path discovery, configuration, and request validation.

Supports MOSS SFT and Anima (Aesthetic / Base) with zero torch/CUDA imports
in the HTTP supervisor process.
"""
from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WEB_DIR = ROOT / 'web'

DEFAULT_PORT = 18257
DEFAULT_HOST = '127.0.0.1'
MODEL_TAG = 'moss-image-sft-int8-convrot'


def _load_file_config() -> dict[str, Any]:
    candidates = []
    env_cfg = os.environ.get('LOCALDRAW_CONFIG', '').strip()
    if env_cfg:
        candidates.append(Path(env_cfg))
    candidates.append(ROOT / 'config.json')
    for path in candidates:
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
    return {}


FILE_CONFIG: dict[str, Any] = _load_file_config()


def _cfg(env_key: str, cfg_key: str, default: str = '') -> str:
    val = os.environ.get(env_key)
    if val is not None and val.strip() != '':
        return val.strip()
    raw = FILE_CONFIG.get(cfg_key)
    if raw is not None and str(raw).strip() != '':
        return str(raw).strip()
    return default


def _first_existing_dir(candidates: list[Path], fallback: Path) -> Path:
    for p in candidates:
        if p and p.is_dir():
            return p
    return fallback


def _first_existing_file(candidates: list[Path], fallback: Path) -> Path:
    for p in candidates:
        if p and p.is_file():
            return p
    return fallback


def _detect_comfy_dir() -> Path:
    explicit = _cfg('LOCALDRAW_COMFY_DIR', 'comfy_dir')
    if explicit:
        return Path(explicit).expanduser()
    candidates = [
        ROOT / 'ComfyUI',
        ROOT.parent / 'ComfyUI',
        Path.home() / 'ComfyUI',
        Path('/opt/ComfyUI'),
    ]
    return _first_existing_dir(candidates, ROOT / 'ComfyUI')


def _detect_models_dir(comfy_dir: Path) -> Path:
    explicit = _cfg('LOCALDRAW_MODELS_DIR', 'models_dir')
    if explicit:
        return Path(explicit).expanduser()
    candidates = [
        ROOT / 'models',
        Path.home() / 'LocalDrawModels',
        comfy_dir / 'models',
        Path('/opt/sd-models'),
    ]
    return _first_existing_dir(candidates, Path.home() / 'LocalDrawModels')


def _detect_moss_dirs(models_dir: Path, comfy_dir: Path) -> list[Path]:
    dirs: list[Path] = []
    explicit = _cfg('LOCALDRAW_MOSS_DIR', 'moss_dir')
    if explicit:
        dirs.append(Path(explicit).expanduser())
    for p in (
        models_dir,
        models_dir / 'diffusion_models',
        comfy_dir / 'models',
    ):
        if p not in dirs:
            dirs.append(p)
    return dirs


def _detect_adapter_dirs(models_dir: Path, comfy_dir: Path) -> list[Path]:
    dirs: list[Path] = []
    explicit = _cfg('LOCALDRAW_ADAPTER_DIR', 'adapter_dir')
    if explicit:
        dirs.append(Path(explicit).expanduser())
    for p in (
        models_dir / 'moss_encoder_adapters',
        ROOT / 'adapters',
        comfy_dir / 'models' / 'moss_encoder_adapters',
        comfy_dir / 'custom_nodes' / 'localdraw_moss',
    ):
        if p not in dirs:
            dirs.append(p)
    return dirs


COMFY: Path = _detect_comfy_dir()
MODELS: Path = _detect_models_dir(COMFY)
MOSS_DIRS: list[Path] = _detect_moss_dirs(MODELS, COMFY)
ADAPTER_DIRS: list[Path] = _detect_adapter_dirs(MODELS, COMFY)

HOST: str = _cfg('LOCALDRAW_HOST', 'host', DEFAULT_HOST)
PORT: int = int(_cfg('LOCALDRAW_PORT', 'port', str(DEFAULT_PORT)))
API_KEY: str = _cfg('LOCALDRAW_API_KEY', 'api_key', '')
ALLOW_IPS: set[str] = {
    ip.strip()
    for ip in _cfg('LOCALDRAW_ALLOW_IPS', 'allow_ips', '').split(',')
    if ip.strip()
}
MIN_FREE_GIB: float = float(_cfg('LOCALDRAW_MIN_FREE_GIB', 'min_free_gib', '0'))
VAE_MODE: str = _cfg('LOCALDRAW_VAE_MODE', 'vae_mode', 'auto').lower()
if VAE_MODE not in ('auto', 'full', 'tiled'):
    VAE_MODE = 'auto'
WORKER_PYTHON: str = _cfg('LOCALDRAW_PYTHON', 'worker_python', '')


def _resolve_model_file(rel_paths: list[str], extra_roots: list[Path] | None = None) -> Path:
    roots = [MODELS, COMFY / 'models', *(extra_roots or [])]
    candidates: list[Path] = []
    for root in roots:
        for rel in rel_paths:
            candidates.append(root / rel)
    return _first_existing_file(candidates, candidates[0])


def _resolve_adapter_file(names: list[str]) -> Path:
    candidates = [d / name for d in ADAPTER_DIRS for name in names]
    return _first_existing_file(candidates, candidates[0])


def resolve_paths() -> dict[str, Any]:
    """Compute model weight paths from config/env overrides and standard directories."""
    explicit_moss_dit = _cfg('LOCALDRAW_MOSS_DIT', 'moss_dit')
    dit = (
        Path(explicit_moss_dit).expanduser()
        if explicit_moss_dit
        else _resolve_model_file(
            [
                'diffusion_models/moss_image_sft_int8_convrot.safetensors',
                'diffusion_models/moss_image_sft_int8_convrot_qkv.safetensors',
                'diffusion_models/moss_image_sft_bf16.safetensors',
                'moss_image_sft_int8_convrot.safetensors',
                'moss_image_sft_int8_convrot_qkv.safetensors',
            ],
            MOSS_DIRS,
        )
    )
    vae = _resolve_model_file(
        [
            'vae/flux2-vae.safetensors',
            'vae/flux2-vae_small.safetensors',
            'flux2-vae.safetensors',
            'flux2-vae_small.safetensors',
        ],
        MOSS_DIRS,
    )
    lora = _resolve_model_file(
        [
            'loras/moss_sft_4step_rank_64_lora.safetensors',
            'loras/moss_sft_4step_rank_64_lora_comfyui.safetensors',
            'moss_sft_4step_rank_64_lora.safetensors',
        ],
        MOSS_DIRS,
    )
    enc_08b = _resolve_model_file(
        [
            'text_encoders/qwen3.5-0.8b-int8.safetensors',
            'text_encoders/qwen3.5-0.8b-w4a8.safetensors',
            'qwen3.5-0.8b-int8.safetensors',
        ],
        MOSS_DIRS,
    )
    enc_2b = _resolve_model_file(
        [
            'text_encoders/qwen3.5-2b-int8.safetensors',
            'text_encoders/qwen3.5-2b-w4a8.safetensors',
            'qwen3.5-2b-int8.safetensors',
        ],
        MOSS_DIRS,
    )
    explicit_te_9b = _cfg('LOCALDRAW_MOSS_TE_9B', 'moss_te_9b')
    enc_9b = (
        Path(explicit_te_9b).expanduser()
        if explicit_te_9b
        else _resolve_model_file(
            [
                'text_encoders/qwen3.5_9b_int8_convrot.safetensors',
                'text_encoders/qwen3.5_9b_w4a8_gptq.safetensors',
                'text_encoders/qwen3.5_9b_bf16.safetensors',
                'qwen3.5_9b_int8_convrot.safetensors',
            ],
            MOSS_DIRS,
        )
    )
    enc_map = {
        '0.8b': (enc_08b, _resolve_adapter_file(['0.8b.safetensors', 'qwen3.5-0.8b/int8_linear.safetensors', 'qwen3.5-0.8b/w4a8_linear.safetensors'])),
        '2b': (enc_2b, _resolve_adapter_file(['2b.safetensors', 'qwen3.5-2b/int8_linear.safetensors', 'qwen3.5-2b/w4a8_linear.safetensors'])),
        '9b': (enc_9b,),
    }

    explicit_anima_dit = _cfg('LOCALDRAW_ANIMA_DIT', 'anima_dit')
    anima_dit = (
        Path(explicit_anima_dit).expanduser()
        if explicit_anima_dit
        else _resolve_model_file(
            [
                'diffusion_models/anima-aesthetic-v1.1-int8convrot.safetensors',
                'diffusion_models/anima-aesthetic-v1.1_int8_convrot.safetensors',
                'diffusion_models/anima-aesthetic-v1.1.safetensors',
                'diffusion_models/anima-base-v1.0.safetensors',
            ]
        )
    )
    anima_te = _resolve_model_file(['text_encoders/qwen_3_06b_base.safetensors'])
    anima_vae = _resolve_model_file(['vae/qwen_image_vae.safetensors'])

    return {
        'dit': dit,
        'vae': vae,
        'lora': lora,
        'encoders': enc_map,
        'anima_dit': anima_dit,
        'anima_te': anima_te,
        'anima_vae': anima_vae,
    }


PATHS = resolve_paths()
DIT: Path = PATHS['dit']
VAE: Path = PATHS['vae']
LORA: Path = PATHS['lora']
ENCODERS: dict[str, tuple[Path, ...]] = PATHS['encoders']
ANIMA_DIT: Path = PATHS['anima_dit']
ANIMA_TE: Path = PATHS['anima_te']
ANIMA_VAE: Path = PATHS['anima_vae']


def encoders() -> list[str]:
    return [k for k, paths in ENCODERS.items() if all(p.is_file() for p in paths)]


def has_moss_lora() -> bool:
    return LORA.is_file()


def models() -> list[str]:
    choices: list[str] = []
    if encoders() and all(p.is_file() for p in (DIT, VAE)):
        choices.append('moss')
    if all(p.is_file() for p in (ANIMA_DIT, ANIMA_TE, ANIMA_VAE)):
        choices.append('anima')
    return choices


def path_diagnostics() -> dict[str, Any]:
    return {
        'comfy_dir': str(COMFY),
        'comfy_exists': COMFY.is_dir(),
        'models_dir': str(MODELS),
        'models_exists': MODELS.is_dir(),
        'vae_mode': VAE_MODE,
        'min_free_gib': MIN_FREE_GIB,
        'moss_lora': has_moss_lora(),
    }


def validate(
    data: Any,
    *,
    available_models: list[str] | None = None,
    available_encoders: list[str] | None = None,
    moss_lora_available: bool | None = None,
) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError('请求体必须是 JSON 对象')
    prompt = data.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 8192:
        raise ValueError('请填写 1–8192 字符的提示词')

    installed_models = models() if available_models is None else available_models
    installed_encoders = encoders() if available_encoders is None else available_encoders
    lora_ok = has_moss_lora() if moss_lora_available is None else moss_lora_available

    model = data.get('model', 'moss')
    if model not in ('moss', 'anima'):
        raise ValueError(f'不支持的模型: {model}（仅支持 moss 与 anima）')
    if model not in installed_models:
        raise ValueError(f'当前环境未安装所选模型或相关权重: {model}')

    enc = (
        data.get('encoder', installed_encoders[0] if installed_encoders else '0.8b')
        if model == 'moss'
        else 'qwen3-0.6b'
    )
    if model == 'moss' and (not isinstance(enc, str) or enc not in installed_encoders):
        raise ValueError('找不到所选文本编码器或投影文件')

    width, height = data.get('width', 768), data.get('height', 896)
    if (
        any(type(v) is not int or v % 16 or not 256 <= v <= 1536 for v in (width, height))
        or width * height > 1048576
    ):
        raise ValueError('宽高需为 256–1536 内的 16 倍数，总像素不超过 1048576')

    seed = data.get('seed')
    if seed is None or seed == -1:
        seed = secrets.randbits(52)
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError('种子必须是非负 64 位整数，或用 -1 随机生成')

    vae_mode = data.get('vae_mode', VAE_MODE)
    if vae_mode not in ('auto', 'full', 'tiled'):
        raise ValueError('vae_mode 仅支持 auto / full / tiled')

    mode = data.get('spectrum_mode')
    if mode is not None:
        compatible = model == 'anima' or (model == 'moss' and enc == '2b')
        if (
            not compatible
            or mode not in ('safe', 'speed')
            or data.get('steps') != 28
            or data.get('spectrum') is not True
            or data.get('lora', False) is not False
        ):
            raise ValueError('28S 预测仅支持 MOSS 2B 与 Anima 的 28 步档位')

    if model == 'anima':
        steps = data.get('steps', 28)
        cfg = data.get('cfg', 4)
        negative = data.get('negative_prompt', '')
        if (
            type(steps) is not int
            or steps not in (16, 20, 28)
            or type(cfg) not in (int, float)
            or not 0 <= cfg <= 30
            or data.get('spectrum', False) is not (mode is not None)
            or data.get('sampler', 'euler') != 'euler'
            or data.get('scheduler', 'simple') != 'simple'
            or not isinstance(negative, str)
            or len(negative) > 8192
        ):
            raise ValueError('Anima 支持 16/20/28 步 Euler / simple，28S 预测需搭配 28 步')
        return dict(
            model=model,
            steps=steps,
            prompt=prompt.strip(),
            encoder=enc,
            width=width,
            height=height,
            seed=seed,
            spectrum=bool(mode),
            spectrum_mode=mode,
            cfg=float(cfg),
            negative_prompt=negative,
            vae_mode=vae_mode,
        )

    # MOSS SFT
    steps = data.get('steps', 4 if lora_ok else 28)
    if type(steps) is int and steps in (16, 25, 28):
        neg = data.get('negative_prompt', '')
        legacy = data.get('cfg', 2.5) == 2.5 and data.get('sampler', 'er_sde') == 'er_sde'
        mini_sft = enc == '2b' and data.get('cfg', 3) == 3 and data.get('sampler', 'euler') == 'euler'
        if (
            data.get('lora', False) is not False
            or data.get('spectrum', False) is not (mode is not None)
            or not (legacy or mini_sft)
            or not isinstance(neg, str)
            or len(neg) > 8192
        ):
            raise ValueError('MOSS 原生需关闭 LoRA，Mini 2B 使用 Euler 与 CFG 3，其余使用 ER-SDE 与 CFG 2.5')
        return dict(
            model=model,
            steps=steps,
            prompt=prompt.strip(),
            encoder=enc,
            width=width,
            height=height,
            seed=seed,
            spectrum=bool(mode),
            spectrum_mode=mode,
            negative_prompt=neg,
            vae_mode=vae_mode,
        )

    if type(steps) is not int or steps != 4 or data.get('cfg', 1) != 1 or data.get('lora', True) is not True:
        raise ValueError('MOSS 支持 4 步 LoRA 加速（CFG 1）或 16/25/28 步原生')
    if not lora_ok:
        raise ValueError('未检测到 MOSS 4 步 LoRA 权重，请使用 16/25/28 步原生档或放入 LoRA 文件')
    spectrum = data.get('spectrum', True)
    if type(spectrum) is not bool:
        raise ValueError('spectrum 需为布尔值')
    return dict(
        model=model,
        steps=4,
        prompt=prompt.strip(),
        encoder=enc,
        width=width,
        height=height,
        seed=seed,
        spectrum=spectrum,
        vae_mode=vae_mode,
    )
