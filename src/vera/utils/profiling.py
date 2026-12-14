"""CPU thread control, parameter counting, FLOPs estimation, latency, and RSS."""

from __future__ import annotations

import ctypes
import os
import sys
import time
from typing import Any, Callable

import torch
import torch.nn as nn


def configure_cpu_threads(num_threads: int = 4, interop_threads: int = 1) -> None:
    """Configure PyTorch CPU intra-op and inter-op thread pools safely."""
    if num_threads < 1 or interop_threads < 1:
        raise ValueError("num_threads and interop_threads must be >= 1.")
    torch.set_num_threads(int(num_threads))
    if torch.get_num_interop_threads() != int(interop_threads):
        try:
            torch.set_num_interop_threads(int(interop_threads))
        except RuntimeError:
            # PyTorch disallows changing interop threads once parallel work has started.
            pass


def count_total_params(model: nn.Module) -> int:
    """Count all parameters (trainable and frozen) in a module."""
    return sum(p.numel() for p in model.parameters())


def count_active_params(model: nn.Module) -> int:
    """Count active parameters, delegating to model.count_active_params() if present."""
    hook = getattr(model, "count_active_params", None)
    if callable(hook):
        return int(hook())
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def estimate_step_flops(
    model: nn.Module | int,
    batch_tokens: int = 1,
    steps: float = 1.0,
) -> int:
    """Estimate forward FLOPs (~2 MAC ops per active parameter * tokens * steps)."""
    if isinstance(model, nn.Module):
        hook = getattr(model, "estimate_flops", None)
        if callable(hook):
            try:
                return int(hook(batch_tokens, steps=steps))
            except TypeError:
                return int(round(float(hook(batch_tokens)) * max(1.0, float(steps))))
        params = count_active_params(model)
    else:
        params = int(model)
    return int(round(2.0 * params * max(1, int(batch_tokens)) * max(1.0, float(steps))))


def measure_cpu_latency(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 2,
    runs: int = 10,
    batch_size: int = 1,
    **kwargs: Any,
) -> float:
    """Measure average CPU inference latency in milliseconds (per sample if batch_size > 1)."""
    if runs < 1:
        raise ValueError("runs must be >= 1.")
    with torch.no_grad():
        for _ in range(max(0, warmup)):
            fn(*args, **kwargs)
        start = time.perf_counter()
        for _ in range(runs):
            fn(*args, **kwargs)
        elapsed_s = time.perf_counter() - start
    avg_ms = (elapsed_s / runs) * 1000.0
    return avg_ms / max(1, int(batch_size))


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_rss_mb() -> float:
    """Return current process resident set size (RSS) in megabytes."""
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = kernel32.GetCurrentProcess()
            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
            get_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if get_mem is None:
                psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
                get_mem = psapi.GetProcessMemoryInfo
            get_mem.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_ProcessMemoryCounters),
                ctypes.c_uint32,
            ]
            get_mem.restype = ctypes.c_int
            if get_mem(handle, ctypes.byref(counters), counters.cb):
                return float(counters.WorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            return 0.0
        return 0.0

    # POSIX fallback (/proc/self/statm or resource.getrusage)
    statm_path = "/proc/self/statm"
    if os.path.exists(statm_path):
        try:
            with open(statm_path, "r", encoding="utf-8") as handle:
                rss_pages = int(handle.read().split()[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (rss_pages * page_size) / (1024.0 * 1024.0)
        except Exception:
            pass
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 1024.0 * 1024.0 if sys.platform == "darwin" else 1024.0
        return float(usage) / divisor
    except Exception:
        return 0.0
