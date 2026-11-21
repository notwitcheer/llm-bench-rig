#!/usr/bin/env python3
"""make_tasks.py <tb2_dir> <ladder_dir> <task>...: copy each task dir from <tb2_dir>/tasks into <ladder_dir>/tasks and point its
[environment] docker_image at the baked image tb2l/<task>:hermes-v0.22.7. Nothing else in the task changes (instruction, tests,
timeouts, resources). Refuses a task whose baked image is not BAKED in bake/bake_status.json. Writes tasks/MANIFEST.json with
the sha256 of every copied file so the ladder can freeze the set."""
import hashlib, json, os, re, shutil, sys
src, dst, tasks = sys.argv[1], sys.argv[2], sys.argv[3:]
baked = {r["task"]: r for r in json.load(open(os.path.join(dst, "bake", "bake_status.json"))) if r["status"] == "BAKED"}
os.makedirs(os.path.join(dst, "tasks"), exist_ok=True)
man = {}
for t in tasks:
    if t not in baked:
        print("SKIP not baked:", t); continue
    d = os.path.join(dst, "tasks", t)
    if os.path.exists(d): shutil.rmtree(d)
    shutil.copytree(os.path.join(src, "tasks", t), d)
    p = os.path.join(d, "task.toml"); s = open(p).read()
    s2, n = re.subn(r'(?m)^docker_image\s*=\s*"[^"]*"', 'docker_image = "%s"' % baked[t]["image"], s)
    assert n == 1, t
    open(p, "w").write(s2)
    for root, _, files in os.walk(d):
        for f in files:
            fp = os.path.join(root, f)
            man[os.path.relpath(fp, dst)] = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    print("ok", t, baked[t]["image"])
json.dump(man, open(os.path.join(dst, "tasks", "MANIFEST.json"), "w"), indent=1, sort_keys=True)
