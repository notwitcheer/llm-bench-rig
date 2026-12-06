"""Fit and decode-roofline diagnostics for benchmark results.

All memory sizes are binary units (MiB/GiB). The roofline is deliberately an
explicit-input calculation: total GGUF size is not the active byte count of an
MoE, so the generic harness must leave it unknown until the caller supplies that
number. No efficiency target or automatic tuning decision lives here.
"""

import math
import os
from pathlib import Path


def parse_vmstat_swap(raw: str) -> dict:
    """Read Linux's cumulative swap-in/out page counters from /proc/vmstat."""
    counters = {}
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) == 2 and fields[0] in {"pswpin", "pswpout"}:
            counters[fields[0]] = int(fields[1])
    missing = {"pswpin", "pswpout"} - counters.keys()
    if missing:
        raise ValueError(f"vmstat missing swap counters: {sorted(missing)}")
    return counters


def read_swap_io(path: str = "/proc/vmstat") -> dict | None:
    """Return cumulative swap pages plus the host page size, if available."""
    try:
        counters = parse_vmstat_swap(Path(path).read_text())
        counters["page_size_bytes"] = os.sysconf("SC_PAGE_SIZE")
        return counters
    except (OSError, ValueError):
        return None


def swap_io_delta(before: dict | None, after: dict | None) -> dict | None:
    """Return actual swap I/O during a leg, never the static amount of swap used."""
    if before is None or after is None:
        return None
    pages_in = after["pswpin"] - before["pswpin"]
    pages_out = after["pswpout"] - before["pswpout"]
    if pages_in < 0 or pages_out < 0:
        return None
    page_size = after["page_size_bytes"]
    return {
        "pages_in": pages_in,
        "pages_out": pages_out,
        "mib_in": round(pages_in * page_size / 1024**2, 3),
        "mib_out": round(pages_out * page_size / 1024**2, 3),
    }


def _nonnegative(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number")
    return value


def _positive(name: str, value: float) -> float:
    value = _nonnegative(name, value)
    if value == 0:
        raise ValueError(f"{name} must be greater than zero")
    return value


def fit_budget(
    capacity_mib: float,
    weights_mib: float,
    kv_cache_mib: float,
    compute_buffers_mib: float,
    extras_mib: float = 0,
) -> dict:
    """Calculate a pre-flight fit budget from its four explicit components."""
    capacity = _positive("capacity_mib", capacity_mib)
    components = {
        "weights_mib": _nonnegative("weights_mib", weights_mib),
        "kv_cache_mib": _nonnegative("kv_cache_mib", kv_cache_mib),
        "compute_buffers_mib": _nonnegative("compute_buffers_mib", compute_buffers_mib),
        "extras_mib": _nonnegative("extras_mib", extras_mib),
    }
    required = sum(components.values())
    headroom = capacity - required
    return {
        "capacity_mib": capacity,
        **components,
        "required_mib": required,
        "headroom_mib": headroom,
        "fits": headroom >= 0,
        "constraint": "unresolved" if headroom >= 0 else "capacity",
    }


def roofline_check(
    measured_decode_tps: float,
    memory_bandwidth_gib_s: float,
    active_weight_gib: float,
) -> dict:
    """Compare decode with the rough bandwidth / active-bytes expectation.

    This is a diagnostic, not a proof of a bandwidth limit or a stopping rule.
    MoE, hybrid architectures, drafting, cache behaviour and kernels all require
    interpretation beyond this scalar calculation.
    """
    measured = _positive("measured_decode_tps", measured_decode_tps)
    bandwidth = _positive("memory_bandwidth_gib_s", memory_bandwidth_gib_s)
    active = _positive("active_weight_gib", active_weight_gib)
    ceiling = bandwidth / active
    return {
        "measured_decode_tps": measured,
        "memory_bandwidth_gib_s": bandwidth,
        "active_weight_gib": active,
        "rough_ceiling_tps": ceiling,
        "measured_fraction_of_rough_ceiling": measured / ceiling,
        "diagnostic_only": True,
    }


def build_run_diagnostics(
    *,
    weight_file_gib: float | None,
    vram_before_mib: int,
    vram_peak_mib: int,
    vram_total_mib: int,
    swap_before: dict | None,
    swap_after: dict | None,
    intentional_cpu_offload: bool,
    cpu_offload_detected: bool | None = None,
    measured_decode_tps: float | None = None,
    memory_bandwidth_gib_s: float | None = None,
    active_weight_gib: float | None = None,
) -> dict:
    """Build the diagnostic object stored beside every new speed result."""
    swap = swap_io_delta(swap_before, swap_after)
    swap_active = bool(swap and (swap["pages_in"] or swap["pages_out"]))
    unexpected_swap = swap_active and not intentional_cpu_offload
    unexpected_offload = cpu_offload_detected is True and not intentional_cpu_offload
    roofline = None
    if (
        measured_decode_tps is not None
        and memory_bandwidth_gib_s is not None
        and active_weight_gib is not None
    ):
        roofline = roofline_check(measured_decode_tps, memory_bandwidth_gib_s, active_weight_gib)

    warnings = []
    if unexpected_swap:
        warnings.append("swap_io_during_full_gpu_leg")
    if unexpected_offload:
        warnings.append("unexpected_cpu_offload_during_full_gpu_leg")
    if intentional_cpu_offload:
        warnings.append("intentional_cpu_offload_is_a_separate_regime")

    return {
        "constraint": "capacity" if (unexpected_swap or unexpected_offload) else "unresolved",
        "regime": "intentional_cpu_offload" if intentional_cpu_offload else "full_gpu",
        "fit": {
            "weight_file_gib": weight_file_gib,
            "kv_cache_mib": None,
            "compute_buffers_mib": None,
            "extras_mib": None,
            "component_status": "not separated by llama-bench; use fit_budget for a pre-flight budget",
            "cpu_offload_detected": cpu_offload_detected,
            "measured_run_vram_mib": max(0, vram_peak_mib - vram_before_mib),
            "measured_peak_vram_mib": vram_peak_mib,
            "measured_headroom_mib": vram_total_mib - vram_peak_mib,
        },
        "swap_io": swap,
        "unexpected_swap_io": unexpected_swap,
        "unexpected_cpu_offload": unexpected_offload,
        "roofline": roofline,
        "warnings": warnings,
    }
