# When does running four workers help on one RTX 5090?

For the first correct file, one worker was quicker: 0.90 vs 2.21 seconds. For a queue of 240 short file tasks, the four-worker configuration finished in 147 vs 234 seconds. Those are medians across six batches with Qwen4-35B-A3B, not estimates for a coding agent.

[Report with all six batches](../reports/qwen4-worker-queues.md) · [Pre-run protocol](PREREG.md) · [Hugging Face data](https://huggingface.co/datasets/witcheer/rtx-5090-benchmarks/tree/main/qwen4-workers)

## Replay without a GPU

From the repository root, Python 3.10+ with the standard library only:

```sh
cd agent-capacity-followup
python3 replay.py
python3 proof.py plan
python3 -m unittest test_replay
```

`replay.py` checks the table digests, regenerates the six batches, validates the job identities, counts and times, then prints matched results. Look for `r9-j120` (position 121, last batch). Of the 1,269 jobs correct with both 1 and 4 workers, 1,241 took longer to process but finished earlier with 4. This intersection is a post-run observation. The planned comparison was verified files per second (4 vs 1: median 1.543x across six paired ratios).

To inspect the CSV in the example and the expected output:

```sh
python3 -c 'import tasks; print(tasks.build("csv_sum", 9120))'
```

`python3 prepare.py` prints the plan, including seed, family and input digest. `tasks.build(family, seed)` returns synthetic inputs, the output filename, expected text and instruction. `tasks.verify` checks an output directory. A pass also required a successful finish call. The release contains timing and outcome records, not model responses or raw logs. Offline replay checks the published records; it does not repeat inference or independently regrade private outputs.

## Tables

- [attempts.csv](data/attempts.csv): 4,320 attempts. Join configurations on `rep, job_id, family, seed`. `position` is one-based input order. `wait_s` runs from batch release to session start, `active_s` from start through completion, and `elapsed_s` is their sum up to rounding. `verified` is 1 for a pass. `outcome` retains failures. Requests and tool calls are counts.
- [windows.csv](data/windows.csv): 24 windows, joined on `rep, workers`. `workers=0` denotes the chat-only reference. `run_order` starts at 0 in each batch. `wall_s` includes failed attempts. `probes` counts valid probes, `excluded` counts out-of-window probes, and `ttft` is time to first visible token in seconds. `board_j` and `peak_mib` are GPU readings during the batch, not whole-system measurements. Empty fields are not measured. `think=False` applies throughout.

## Try a window on your hardware

The Python worker, verifier, probe, observer and audit code are the measured versions. `one_window.py` is a new portable driver for an already running local server. It replaces machine-specific scheduling and service management, not the model loop. The driver was exercised with the CPU mock; the hardware results used the original orchestration. Use a dedicated machine with a single visible NVIDIA GPU, `nvidia-smi`, and a fresh output folder. The sampler reads the first GPU. No weights included.

For a CPU mechanics check, run `MOCK_SLOTS=2 python3 mock_server.py 8294` in another terminal, then `python3 one_window.py mock-run 2 1 --mock`. Mock timings are not model results. Stop that mock before using a real server.

For real runs, use llama.cpp build `72a780e6a`, Qwen4-35B-A3B UD-Q4_K_M. Set `MODEL` to the first GGUF shard with the other beside it. Run `python3 proof.py plan` for the exact order: each line gives a rep ID followed by three worker counts. For each rep run a chat-only window first, then each count in order. Start a fresh server for every window. Example for rep 2, one worker:

```sh
export OUT="$PWD/my-run" REP=2 N=1
mkdir -p "$OUT"
LABEL=S$N; SLOTS=$((N+1))
if [ "$N" = 0 ]; then LABEL=chat; SLOTS=2; fi
llama-server -m "$MODEL" --alias qwen4-9e0 --host 127.0.0.1 --port 8294 \
  --parallel "$SLOTS" --slots --no-kv-unified -c "$((32768*SLOTS))" \
  -ngl 99 -ctk q8_0 -ctv q8_0 -fa on --jinja --fit off \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --spec-type draft-mtp --spec-draft-n-max 2 --reasoning-budget 0 \
  --log-timestamps >"$OUT/$LABEL-rep$REP.log" 2>&1
```

In a second terminal in this directory, set the same `OUT`, `REP` and `N` values. Use `N=0` for chat. Once the server is ready:

```sh
python3 one_window.py "$OUT" "$REP" "$N"
```

Stop that server after completion. From the first terminal audit its log and outputs before the next window:

```sh
python3 proof.py "$OUT" nvidia "$REP" "$LABEL"
```

After all 24 real windows, create the run marker once and run the full audit:

```sh
python3 -c 'import json,sys; json.dump({"backend":"real","kind":"followup"},open(sys.argv[1],"x"))' "$OUT/run-mode.json"
python3 proof.py "$OUT" nvidia
```

Keep failed runs separate. The audit checks this build's log format, observed MTP, slot layout and telemetry. Different builds can require different flags and checks. Keep independent hardware results labelled with the build, quant, context, probe settings and any deviations from the protocol. The original hardware smoke and time limits are documented in the protocol; the portable driver does not enforce the study-wide time budget.

Measured GGUF shard SHA-256 in order:

```text
e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76
419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
```
