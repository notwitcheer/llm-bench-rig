#!/usr/bin/env python3
"""bake_record.py <status.json> <task> <status> <image> <bytes> <secs>: upsert one row, atomic write."""
import json, os, sys, time
p, t, st, img, sz, secs = sys.argv[1:7]
rows = json.load(open(p)) if os.path.exists(p) else []
rows = [r for r in rows if r["task"] != t]
rows.append({"task": t, "status": st, "image": img, "bytes": int(sz or 0), "secs": int(secs or 0), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
tmp = p + ".tmp"; json.dump(sorted(rows, key=lambda r: r["task"]), open(tmp, "w"), indent=1); os.replace(tmp, p)
