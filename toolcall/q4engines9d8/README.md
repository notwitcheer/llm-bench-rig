# Qwen4-35B-A3B: three inference engines on one RTX 5090

Run finished on 2026-12-10. This comparison asks whether newer local inference engines keep tool-call accuracy and real Hermes Agent behaviour while increasing decode speed.

## Result

Basalt v0.7.2 with NVFP4 and DFlash 2 reached **760.25 weighted server tok/s**, against **282.96** for llama.cpp with UD-Q4_K_M and MTP. That is **2.69x** on the synthetic decode leg, with lower peak VRAM.

Strata v0.2.29 reached **367.62 weighted server tok/s** on a byte-identical UD-Q4_K_M trunk with native MTP. This is **1.30x** against llama.cpp under the same prompt set.

Both challengers passed the pre-registered tool-quality check against llama.cpp:

| engine | BFCL v4 single-turn | difference vs llama.cpp | verdict |
| --- | ---: | ---: | --- |
| llama.cpp 72a780e6a, UD-Q4_K_M + MTP | 777 / 899 | reference | reference |
| Strata v0.2.29, UD-Q4_K_M + MTP | 794 / 899 | +1.89 pp, 95% CI [+0.54, +3.25] | HOLDS |
| Basalt v0.7.2, NVFP4 + DFlash 2 | 787 / 899 | +1.11 pp, 95% CI [-0.26, +2.49] | HOLDS |

`HOLDS` means the paired 95% interval's lower bound is at or above the pre-registered -2.0 pp floor. There were 0 HTTP errors. The comparison is not evidence that Basalt and llama.cpp use identical weights: Basalt uses NVFP4, while llama.cpp and Strata use UD-Q4_K_M. Strata is the byte-identical-weights engine control.

## Test conditions

- GPU: one RTX 5090, 32 GB VRAM.
- Model: Qwen4-35B-A3B.
- Context: 65,536 tokens, 8-bit KV, PLE n-gram table in host RAM.
- Speed: 3 fixed prompts, 3 repetitions each, temperature 0, thinking off, plus 16K and 32K prefill probes.
- Quality: all 899 frozen BFCL v4 single-turn items, unchanged AST checker, paired McNemar tests and 95% intervals.
- Agent check: two real Hermes Agent takes per engine on `fix-shopcart`. Every take passed all 5 tests with the tests untouched. Independent SSE recounts passed on all 6 takes.

## Speed and memory

| arm | weighted srv tok/s | wall tok/s | draft acceptance | 16K prefill tok/s | 32K prefill tok/s | peak VRAM MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Basalt base | 355.49 | 351.00 | n/a | 39,125.24 | 36,772.39 | 20,986 |
| Basalt MTP | 673.05 | 656.85 | 70.3% | 38,337.10 | 33,193.58 | 21,524 |
| Basalt DFlash 2 | 760.25 | 739.93 | 73.6% | 39,010.67 | 36,617.78 | 21,642 |
| llama.cpp base | 198.83 | 196.36 | n/a | 9,768.14 | 8,795.05 | 23,802 |
| llama.cpp MTP | 282.96 | 277.72 | 66.7% | 9,103.68 | 8,125.62 | 24,972 |
| Strata base | 254.36 | 248.29 | n/a | 8,581.88 | 8,571.02 | 31,194 |
| Strata MTP | 367.62 | 361.65 | 40.9% | 8,846.04 | 8,596.91 | 31,314 |

The ratio belongs to this weighted synthetic decode leg. It is not a multiplier for end-to-end agent wall time.

## Real Hermes Agent race

| engine | takes passing pytest 5/5 | median go-to-done | take 1 race time | take 1 exact generated tokens | take 1 full-take average |
| --- | ---: | ---: | ---: | ---: | ---: |
| llama.cpp + MTP | 2 / 2 | 37.53 s | 15.8 s | 3,323 | 209.7 tok/s |
| Strata + MTP | 2 / 2 | 35.26 s | 18.2 s | 1,762 | 96.6 tok/s |
| Basalt + DFlash 2 | 2 / 2 | 29.07 s | 8.8 s | 4,475 | 506.5 tok/s |

Race time is the recorded prompt-to-last-change interval shown in the clips. Go-to-done wall is the independent `go-epoch.txt` to `result.json` interval. These are distinct measurements.

The finished videos open on take 1's result, then show the live race at real speed. Final token counts and full-take averages come from the independent SSE recount. The initial live proxy double-counted Basalt and Strata usage totals; the public clips rebuild the token series from the saved request logs instead of using those inflated HUD values. No model request was re-run for this media correction.

## As-run notes

- `9d8-qwen4-engines.as-run.sh` is the exact archived queue script, md5 `470cc8d573bb448255d98f1fbe51a545`. It uses llama.cpp's required spelling `--spec-type draft-mtp` with `--spec-draft-n-max 2`. This is an executable-flag correction to the prose in the pre-registration, with the same intended drafter and budget.
- `9d8-qwen4-engines.sh` is the reusable copy, md5 `926d9932c97743f8bfbfb941be7b28db`. Its preflight now validates the exact llama.cpp argument vector with `--version` before loading a model.
- The host rebooted for fan work between the first agent take and the remaining takes. Resume checks confirmed that completed speed and tool-call arms were preserved; only the interrupted agent take restarted.
- `post-media/readout/readout.json` and the two clip summaries are published with relative paths. `post-media/q4e_summary.py --selftest` passes. `h/FROZEN.sha256` passes against the harness copy used for the run.

## Reproduce

Prerequisites are the pinned engine builds, model files, CUDA environment, Hermes Agent, the frozen BFCL item ids, and the harness paths declared in `9d8-qwen4-engines.sh`.

```bash
cd toolcall/q4engines9d8/h
sha256sum -c FROZEN.sha256
bash ../9d8-qwen4-engines.as-run.sh   # full GPU run; inspect and dry-run first
python3 ../post-media/q4e_summary.py --selftest
bash ../post-media/render-postmedia.sh # CPU-only media rebuild after a run
```

Source engines and model files:

- https://github.com/jesdga95/basalt
- https://github.com/Niko1221/Strata
- https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt
- https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
