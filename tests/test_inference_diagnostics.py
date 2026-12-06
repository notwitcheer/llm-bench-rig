import pytest

from lib.inference_diagnostics import (
    build_run_diagnostics,
    fit_budget,
    parse_vmstat_swap,
    roofline_check,
    swap_io_delta,
)


def test_fit_budget_accounts_for_every_component():
    result = fit_budget(32607, 24000, 3000, 1500, 1100)
    assert result["required_mib"] == 29600
    assert result["headroom_mib"] == 3007
    assert result["fits"] is True
    assert result["constraint"] == "unresolved"


def test_fit_budget_names_capacity_only_when_it_does_not_fit():
    result = fit_budget(24000, 22000, 2000, 1000, 500)
    assert result["required_mib"] == 25500
    assert result["headroom_mib"] == -1500
    assert result["fits"] is False
    assert result["constraint"] == "capacity"


def test_fit_budget_rejects_negative_components():
    with pytest.raises(ValueError, match="kv_cache_mib"):
        fit_budget(32607, 24000, -1, 1500)


def test_roofline_uses_active_bytes_not_total_model_size():
    result = roofline_check(80, 1600, 8)
    assert result["rough_ceiling_tps"] == pytest.approx(200)
    assert result["measured_fraction_of_rough_ceiling"] == pytest.approx(0.4)
    assert result["diagnostic_only"] is True


def test_vmstat_delta_measures_io_not_static_swap_usage():
    before = parse_vmstat_swap("pswpin 100\npswpout 200\n")
    after = parse_vmstat_swap("pswpin 103\npswpout 207\n")
    before["page_size_bytes"] = after["page_size_bytes"] = 4096
    result = swap_io_delta(before, after)
    assert result is not None
    assert result["pages_in"] == 3
    assert result["pages_out"] == 7
    assert result["mib_in"] == round(3 * 4096 / 1024**2, 3)
    assert result["mib_out"] == round(7 * 4096 / 1024**2, 3)


def test_full_gpu_leg_flags_real_swap_io_and_leaves_roofline_unknown():
    result = build_run_diagnostics(
        weight_file_gib=20.0,
        vram_before_mib=2,
        vram_peak_mib=28000,
        vram_total_mib=32607,
        swap_before={"pswpin": 10, "pswpout": 20, "page_size_bytes": 4096},
        swap_after={"pswpin": 11, "pswpout": 22, "page_size_bytes": 4096},
        intentional_cpu_offload=False,
        measured_decode_tps=80,
    )
    assert result["constraint"] == "capacity"
    assert result["unexpected_swap_io"] is True
    assert result["roofline"] is None
    assert result["fit"]["measured_run_vram_mib"] == 27998
    assert result["fit"]["measured_headroom_mib"] == 4607


def test_intentional_offload_is_a_regime_not_unexpected_swap():
    result = build_run_diagnostics(
        weight_file_gib=50.0,
        vram_before_mib=2,
        vram_peak_mib=25000,
        vram_total_mib=32607,
        swap_before={"pswpin": 0, "pswpout": 0, "page_size_bytes": 4096},
        swap_after={"pswpin": 1, "pswpout": 2, "page_size_bytes": 4096},
        intentional_cpu_offload=True,
    )
    assert result["constraint"] == "unresolved"
    assert result["regime"] == "intentional_cpu_offload"
    assert result["unexpected_swap_io"] is False
    assert result["warnings"] == ["intentional_cpu_offload_is_a_separate_regime"]


def test_silent_cpu_offload_is_capacity_evidence_without_swap():
    result = build_run_diagnostics(
        weight_file_gib=20.0,
        vram_before_mib=2,
        vram_peak_mib=18000,
        vram_total_mib=32607,
        swap_before={"pswpin": 0, "pswpout": 0, "page_size_bytes": 4096},
        swap_after={"pswpin": 0, "pswpout": 0, "page_size_bytes": 4096},
        intentional_cpu_offload=False,
        cpu_offload_detected=True,
    )
    assert result["constraint"] == "capacity"
    assert result["unexpected_cpu_offload"] is True
    assert "unexpected_cpu_offload_during_full_gpu_leg" in result["warnings"]


def test_roofline_is_emitted_only_with_all_explicit_inputs():
    result = build_run_diagnostics(
        weight_file_gib=8.0,
        vram_before_mib=2,
        vram_peak_mib=12000,
        vram_total_mib=32607,
        swap_before=None,
        swap_after=None,
        intentional_cpu_offload=False,
        measured_decode_tps=80,
        memory_bandwidth_gib_s=1600,
        active_weight_gib=8,
    )
    assert result["constraint"] == "unresolved"
    assert result["roofline"]["rough_ceiling_tps"] == pytest.approx(200)
