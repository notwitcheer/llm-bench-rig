"""CPU-only input preparation for a longer controlled concurrency calibration."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import hashlib, json, sys, tempfile
sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
tasks = import_module("tasks")
FAMILIES, build, verify = tasks.FAMILIES, tasks.build, tasks.verify
job_list = import_module("run_arm").job_list


def key(family, seed):
    raw = json.dumps(build(family, seed)[0], sort_keys=True).encode()
    return hashlib.sha256(raw).hexdigest()


def prepare():
    seen = {key(r['family'], r['seed']) for r in job_list(24, 1)}
    batches = []
    with tempfile.TemporaryDirectory() as wd:
        rep = 1
        for order in permutations([1, 2, 4]):
            # Keep whole batches so the pilot generator can recreate them by rep ID.
            while rep < 1000:
                rep += 1
                jobs = job_list(240, rep)
                keys = {key(r['family'], r['seed']) for r in jobs}
                if len(keys) == len(jobs) and keys.isdisjoint(seen):
                    break
            else:
                raise ValueError('no disjoint batch')
            counts = Counter(r['family'] for r in jobs)
            assert counts == Counter({f: 30 for f in FAMILIES})
            for row in jobs:
                f, seed = row['family'], row['seed']
                digest = key(f, seed)
                if digest in seen:
                    raise ValueError('input overlap: ' + row['job_id'])
                seen.add(digest)
                _, name, gold, _ = build(f, seed)
                path = Path(wd) / name
                path.write_text(gold, encoding='utf8')
                assert verify(wd, f, seed) == (True, None)
                path.write_text('invalid-check',encoding='utf8')
                assert verify(wd, f, seed)[0] is False
                row['input_sha256'] = digest
            batches.append(dict(rep=rep, order=order, jobs=jobs))
    return batches


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required for validation')
    plan = prepare()
    print(json.dumps(plan, sort_keys=True, indent=2))
