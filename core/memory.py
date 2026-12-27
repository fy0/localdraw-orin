"""Cross-platform memory & GPU telemetry for Windows PCs and Linux/Orin boards."""
from __future__ import annotations

import ctypes as ct
import os
import platform
from pathlib import Path
from typing import Any


def is_tegra_board() -> bool:
    if os.name == 'nt':
        return False
    return (
        Path('/etc/nv_tegra_release').is_file()
        or Path('/sys/module/tegra_fuse').exists()
        or 'tegra' in platform.release().lower()
    )


def _read_linux_meminfo() -> dict[str, int]:
    info: dict[str, int] = {}
    try:
        for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
            parts = line.split(':')
            if len(parts) != 2:
                continue
            key = parts[0].strip()
            fields = parts[1].strip().split()
            if fields and fields[0].isdigit():
                info[key] = int(fields[0])  # KiB
    except OSError:
        pass
    return info


def _read_windows_memory() -> tuple[float, float, float]:
    """Return (free_commit_gib, free_ram_gib, total_ram_gib) on Windows."""
    info = (ct.c_size_t * 16)()
    if not ct.windll.psapi.GetPerformanceInfo(ct.byref(info), ct.sizeof(info)):
        raise ct.WinError()
    page_gib = info[10] / (2**30)
    free_commit = max(0.0, (info[2] - info[1]) * page_gib)
    free_ram = max(0.0, info[5] * page_gib)
    total_ram = max(0.0, info[4] * page_gib)
    return free_commit, free_ram, total_ram


class MemoryMonitor:
    """Reads host RAM/commit and optional NVML discrete VRAM safely."""

    def __init__(self) -> None:
        self.unified = is_tegra_board()
        self.nv = None
        self.gpu = ct.c_void_p()
        self.gpu_name = ''
        self._init_nvml()

    def _init_nvml(self) -> None:
        if self.unified:
            return
        try:
            nv = ct.WinDLL('nvml.dll') if os.name == 'nt' else ct.CDLL('libnvidia-ml.so.1')
            if nv.nvmlInit_v2() == 0 and nv.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(self.gpu)) == 0:
                self.nv = nv
                buf = ct.create_string_buffer(96)
                if hasattr(nv, 'nvmlDeviceGetName') and nv.nvmlDeviceGetName(self.gpu, buf, 96) == 0:
                    self.gpu_name = buf.value.decode('utf-8', errors='replace')
        except OSError:
            self.nv = None

    def snapshot(self) -> dict[str, Any]:
        free_commit_gib = 0.0
        free_ram_gib = 0.0
        total_ram_gib = 0.0
        free_vram_mib: int | None = None
        total_vram_mib: int | None = None

        if os.name == 'nt':
            try:
                free_commit_gib, free_ram_gib, total_ram_gib = _read_windows_memory()
            except OSError:
                pass
        else:
            mi = _read_linux_meminfo()
            avail_kb = mi.get('MemAvailable', mi.get('MemFree', 0))
            total_kb = mi.get('MemTotal', 0)
            swap_free_kb = mi.get('SwapFree', 0)
            free_ram_gib = avail_kb / 1048576.0
            total_ram_gib = total_kb / 1048576.0
            free_commit_gib = (avail_kb + swap_free_kb) / 1048576.0
            if self.unified:
                free_vram_mib = avail_kb // 1024
                total_vram_mib = total_kb // 1024

        if self.nv is not None:
            try:
                mem = (ct.c_ulonglong * 3)()
                if self.nv.nvmlDeviceGetMemoryInfo(self.gpu, ct.byref(mem)) == 0:
                    total_vram_mib = int(mem[0] // 1048576)
                    free_vram_mib = int(mem[1] // 1048576)
            except OSError:
                pass

        return {
            'platform': 'orin-unified' if self.unified else ('windows' if os.name == 'nt' else 'linux'),
            'unified_memory': self.unified,
            'gpu_name': self.gpu_name or ('Jetson Orin (Unified)' if self.unified else ''),
            'free_commit_gib': round(free_commit_gib, 2),
            'free_ram_gib': round(free_ram_gib, 2),
            'total_ram_gib': round(total_ram_gib, 2),
            'free_vram_mib': free_vram_mib,
            'total_vram_mib': total_vram_mib,
        }


def linux_available_gib() -> float | None:
    if os.name == 'nt':
        return None
    mi = _read_linux_meminfo()
    if 'MemAvailable' in mi:
        return mi['MemAvailable'] / 1048576.0
    if 'MemFree' in mi:
        return mi['MemFree'] / 1048576.0
    return None
