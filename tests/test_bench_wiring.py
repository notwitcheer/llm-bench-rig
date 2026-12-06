import json

import bench


def test_run_quality_forwards_offload(monkeypatch, tmp_path):
    captured = {}

    def fake_run_quality_bench(model_path, engine, results_dir=None, offload=None):
        captured["offload"] = offload
        return {}

    monkeypatch.setattr(bench, "run_quality_bench", fake_run_quality_bench)

    class P:
        def update(self, *a, **k): pass

    bench._run_quality("/m/x.gguf", "llama.cpp", {"slug": "x"}, tmp_path, P(), {"n_cpu_moe": 28})
    assert captured["offload"] == {"n_cpu_moe": 28}


def test_run_speed_passes_offload_kwargs_to_llama_bench(monkeypatch, tmp_path):
    captured = {}

    def fake_run_llama_bench(model_path, **kwargs):
        captured.update(kwargs)
        return {"tg128": {"tokens_per_sec": 1.0, "stddev": 0.0}}

    monkeypatch.setattr(bench, "run_llama_bench", fake_run_llama_bench)
    monkeypatch.setattr(bench, "get_gpu_stats", lambda: {"vram_used_mib": 0, "vram_total_mib": 32607})
    monkeypatch.setattr(bench, "get_vram_used_mib", lambda: 0)

    class P:  # minimal progress stub
        def update(self, *a, **k): pass

    bench._run_speed("/m/x.gguf", "llama.cpp", {"slug": "x"}, tmp_path, P(), {"n_cpu_moe": 28})
    assert captured == {"n_cpu_moe": 28}
    speed = json.loads((tmp_path / "speed.json").read_text())
    assert speed["diagnostics"]["regime"] == "intentional_cpu_offload"
    assert speed["diagnostics"]["fit"]["measured_headroom_mib"] == 32607
    assert speed["diagnostics"]["roofline"] is None
