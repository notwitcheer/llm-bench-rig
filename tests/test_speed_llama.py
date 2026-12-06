import pytest
from pathlib import Path
from lib.speed_llama import (
    build_bench_command,
    parse_llama_bench_output,
    parse_llama_runtime,
    run_llama_bench,
)

FIXTURE = Path(__file__).parent / "fixtures" / "llama-bench-output.txt"

def test_parse_llama_bench_output():
    raw = FIXTURE.read_text()
    results = parse_llama_bench_output(raw)
    assert results["pp128"]["tokens_per_sec"] == pytest.approx(10234.56, abs=0.01)
    assert results["pp512"]["tokens_per_sec"] == pytest.approx(9302.33, abs=0.01)
    assert results["pp2048"]["tokens_per_sec"] == pytest.approx(8150.21, abs=0.01)
    assert results["pp4096"]["tokens_per_sec"] == pytest.approx(7420.88, abs=0.01)
    assert results["pp8192"]["tokens_per_sec"] == pytest.approx(6135.44, abs=0.01)
    assert results["pp16384"]["tokens_per_sec"] == pytest.approx(4802.17, abs=0.01)
    assert results["tg128"]["tokens_per_sec"] == pytest.approx(273.05, abs=0.01)
    assert results["pp512"]["stddev"] == pytest.approx(52.36, abs=0.01)

def test_parse_extracts_model_info():
    raw = FIXTURE.read_text()
    results = parse_llama_bench_output(raw)
    assert results["model_size_gib"] == pytest.approx(20.60, abs=0.01)
    assert results["params"] == "34.66 B"
    assert results["backend"] == "CUDA"

def test_build_bench_command_default_full_vram():
    cmd = build_bench_command("/m/model.gguf")
    assert "-ngl" in cmd
    ngl_val = cmd[cmd.index("-ngl") + 1]
    assert ngl_val == "99"
    assert "--n-cpu-moe" not in cmd

def test_build_bench_command_with_cpu_moe_offload():
    cmd = build_bench_command("/m/model.gguf", n_cpu_moe=28)
    assert "--n-cpu-moe" in cmd
    assert cmd[cmd.index("--n-cpu-moe") + 1] == "28"

def test_build_bench_command_ngl_override():
    cmd = build_bench_command("/m/model.gguf", n_gpu_layers=20)
    assert cmd[cmd.index("-ngl") + 1] == "20"

def test_build_bench_command_cpu_moe_zero_is_included():
    cmd = build_bench_command("/m/model.gguf", n_cpu_moe=0)
    assert "--n-cpu-moe" in cmd
    assert cmd[cmd.index("--n-cpu-moe") + 1] == "0"

def test_parse_llama_runtime_detects_actual_partial_offload():
    result = parse_llama_runtime("llm_load_tensors: offloaded 31/41 layers to GPU\n")
    assert result["layers_to_gpu"] == 31
    assert result["layers_total"] == 41
    assert result["cpu_offload_detected"] is True
    assert result["offload_evidence"] == "llm_load_tensors: offloaded 31/41 layers to GPU"


def test_parse_llama_runtime_accepts_full_gpu_and_unknown():
    full = parse_llama_runtime("llm_load_tensors: offloaded 41/41 layers to GPU\n")
    assert full["cpu_offload_detected"] is False
    unknown = parse_llama_runtime("older llama.cpp build with no layer line\n")
    assert unknown["cpu_offload_detected"] is None
    assert unknown["offload_evidence"] is None


def test_run_llama_bench_keeps_runtime_offload_evidence(monkeypatch):
    class Result:
        returncode = 0
        stdout = FIXTURE.read_text()
        stderr = "llm_load_tensors: offloaded 31/41 layers to GPU\n"

    monkeypatch.setattr("lib.speed_llama.subprocess.run", lambda *a, **k: Result())
    result = run_llama_bench("/m/model.gguf")
    assert result["runtime"]["cpu_offload_detected"] is True
    assert result["runtime"]["layers_to_gpu"] == 31


FIXTURE_CPUMOE = Path(__file__).parent / "fixtures" / "llama-bench-cpumoe.txt"

def test_parse_llama_bench_cpumoe_8col():
    raw = FIXTURE_CPUMOE.read_text()
    results = parse_llama_bench_output(raw)
    assert results["pp512"]["tokens_per_sec"] == pytest.approx(447.70)
    assert results["pp512"]["stddev"] == pytest.approx(80.55)
    assert results["tg64"]["tokens_per_sec"] == pytest.approx(45.89)
    assert results["tg64"]["stddev"] == pytest.approx(0.45)
    assert results["model_size_gib"] == pytest.approx(59.02)
    assert results["params"] == "116.83 B"
    assert results["backend"] == "CUDA"
