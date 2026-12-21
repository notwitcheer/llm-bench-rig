#!/usr/bin/env python3
# Fake llama-server for PILOT_TEST. Parses the real argv, records every start, then execs the CPU mock
# (same pid, so the orchestrator's port-ownership and process-group checks run for real).
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MOCK = os.path.join(HERE, "..", "..", "mock_server.py")
argv = sys.argv[1:]
if "--version" in argv:
    print("version: 1.1.0-dev (build 12974, commit 72a780e6a)")
    sys.exit(0)


def val(flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


state = os.environ["FAKE_STATE"]
port = int(val("--port", "0"))
parallel = int(val("--parallel", "1"))
need = ["--alias", "--no-kv-unified", "--slots", "--reasoning-budget", "-c", "--parallel", "--spec-type"]
missing = [f for f in need if f not in argv]
with open(os.path.join(state, "starts.log"), "a") as fh:
    fh.write(f"{os.getpid()} parallel={parallel} port={port} missing={','.join(missing) or '-'}\n")
if missing:
    print(f"fake: missing flags {missing}", file=sys.stderr)
    sys.exit(2)
if str(parallel) == os.environ.get("FAKE_OOM_PARALLEL", ""):
    print("ggml_cuda: CUDA error: out of memory (cudaMalloc failed)", file=sys.stderr, flush=True)
    sys.exit(1)
if str(parallel) == os.environ.get("FAKE_CRASH_PARALLEL", ""):
    print("fake: segmentation fault during load", file=sys.stderr, flush=True)
    sys.exit(139)
if os.getenv('FAKE_RESIDUAL') == '1':
    with open(os.path.join(state,'mem'),'w') as f: f.write('2050')
print(f"0.01 I srv    load_model: initializing, n_slots = {parallel}, n_ctx_slot = 32768, kv_unified = 'false'",flush=True)
if os.getenv('FAKE_NO_MTP') != '1':
    print('0.01 I common_speculative_init_result: creating MTP draft context against the target model',flush=True)
    if os.getenv('FAKE_NO_DRAFT') != '1':
        print('0.02 I slot print_timing: id  0 | task 12 | draft acceptance = 0.50000 (    1 accepted /    2 generated), mean len =  2.00',flush=True)
env = dict(os.environ, MOCK_PORT=str(port), MOCK_SLOTS=str(parallel))
os.execve(sys.executable, [sys.executable, MOCK], env)
