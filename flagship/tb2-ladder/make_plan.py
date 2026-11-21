#!/usr/bin/env python3
"""make_plan.py <L> <tb2_dir>: write <L>/plan.json from the pilot's final qualifying list (9b0-status.json), minus the tasks PREREG section 2 excludes
before any ladder take (decision A: mteb-retrieve). rungs, seed, chunk and passes are the PREREG values. also copies the pilot's task_table.json."""
import json, math, os, shutil, sys
L, F = sys.argv[1], sys.argv[2]
EXCLUDE = {"mteb-retrieve": "verifier installs mteb at verify time and used 29.8 of its 30 min cap on its one valid screening take (decision A)"}
M = os.path.expanduser("~/models")
RUNGS = [("UD-Q6_K", M + "/qwen38-27b-ud/Qwen3.8-27B-UD-Q6_K.gguf", 21980441504),
         ("UD-Q4_K_M", M + "/qwen38-27b-v31/Qwen3.8-27B-UD-Q4_K_M.gguf", 16564259744),
         ("UD-Q3_K_XL", M + "/qwen38-27b-ud/Qwen3.8-27B-UD-Q3_K_XL.gguf", 13146393504),
         ("UD-IQ3_XXS", M + "/qwen38-27b-ud/Qwen3.8-27B-UD-IQ3_XXS.gguf", 10934860704),
         ("UD-IQ2_S", M + "/qwen38-27b-ud/Qwen3.8-27B-UD-IQ2_S.gguf", 8422719488),
         ("UD-IQ1_M", M + "/qwen38-27b-ud/Qwen3.8-27B-UD-IQ1_M.gguf", 6729166848)]
st = json.load(open(os.path.join(F, "runs", "9b0-status.json")))
tasks = sorted(t for t in st["qualifying"] if t not in EXCLUDE)
plan = {"rungs": [{"name": n, "gguf": g, "bytes": b} for n, g, b in RUNGS], "tasks": tasks, "excluded": EXCLUDE,
        "screening_status_written": st["written"], "seed": 1119, "chunk": 7, "passes": max(3, math.ceil(85 / len(tasks)))}
json.dump(plan, open(os.path.join(L, "plan.json"), "w"), indent=1)
shutil.copy(os.path.join(F, "task_table.json"), os.path.join(L, "task_table.json"))
print("plan: %d tasks, %d passes, %d rungs, %d takes" % (len(tasks), plan["passes"], len(RUNGS), len(tasks) * plan["passes"] * len(RUNGS)))
