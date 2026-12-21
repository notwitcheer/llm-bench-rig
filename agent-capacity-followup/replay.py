"""Recompute the published figures from the two public tables. Python 3.10+."""
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from prepare import prepare
from tasks import build

DATA = Path(__file__).resolve().parent / 'data'


def rows(name):
    with (DATA / (name + '.csv')).open(encoding='utf8', newline='') as f:
        yield from csv.DictReader(f)


def paired(a, b):
    """Match by identity, never by the order in which work completed."""
    assert a.keys() == b.keys()
    counts = Counter()
    for job, (active, end, passed) in a.items():
        work, elapsed, ok = b[job]
        counts[(passed, ok)] += 1
        if work > active and elapsed < end:
            counts['all'] += 1
            if passed and ok:
                counts['both'] += 1
    return counts


def main():
    if not __debug__:
        raise RuntimeError('Run without -O: validation uses assertions')
    for line in (DATA / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == digest, name
    windows = {}
    for w in rows('windows'):
        key = int(w['rep']), int(w['workers'])
        assert key not in windows and w['think'] == 'False'
        assert int(w['probes']) >= 20 and int(w['errors']) == 0
        windows[key] = w
    attempts = defaultdict(dict)
    for row in rows('attempts'):
        group = attempts[int(row['rep']), int(row['workers'])]
        pos = int(row['position'])
        assert pos not in group and row['think'] == 'False'
        assert row['verified'] in ('0', '1') and (row['outcome'] == 'pass') == (row['verified'] == '1')
        group[pos] = row
    assert len(windows) == 24 and len(attempts) == 18
    metrics = defaultdict(list)
    pairs = [(1, 2), (1, 4), (2, 4)]
    paired_counts = {pair: Counter() for pair in pairs}
    ratios = defaultdict(list)
    for batch in prepare():
        r = batch['rep']
        rates, runs = {}, {}
        assert windows[r, 0]['run_order'] == '0'
        for i, n in enumerate(batch['order'], 1):
            w = windows[r, n]
            wall = float(w['wall_s'])
            assert int(w['run_order']) == i
            group = attempts[r, n]
            assert len(group) == int(w['attempts']) == len(batch['jobs']) == 240
            run = runs[n] = {}
            waits = []
            for pos, job in enumerate(batch['jobs'], 1):
                row = group[pos]
                key = row['job_id'], row['family'], int(row['seed'])
                assert key == (job['job_id'], job['family'], job['seed'])
                wait, work, end = (float(row[k]) for k in ('wait_s', 'active_s', 'elapsed_s'))
                assert 0 <= wait < end <= wall and abs(wait + work - end) < 1e-6
                run[key] = (work, end, row['verified'] == '1')
                waits.append(wait)
                if (r, pos) == (9, 121):
                    files, _, gold, _ = build(key[1], key[2])
                    total = sum(int(x['amount']) for x in csv.DictReader(files['data.csv'].splitlines()))
                    assert str(total) == gold == '6240'
                    print(f'job 121: {n} worker(s), {wait:.2f}s wait + {work:.2f}s active = {end:.2f}s; expected {gold}, {row["outcome"]}')
            times = sorted(end for work, end, ok in run.values() if ok)
            assert len(times) == int(w['verified']) and len(times) >= 120
            rates[n] = len(times) / wall
            metrics[n].append((len(times), wall, times[0], times[119], median(waits),
                               median(x[0] for x in run.values()), float(w['board_j']) / len(times)))
        for x, y in pairs:
            ratios[x, y].append(rates[y] / rates[x])
            paired_counts[x, y].update(paired(runs[x], runs[y]))
        print(f'rep {r}: {rates[4] / rates[1]:.4f}x verified/s (4 vs 1)')
    print('workers, passes, medians: batch_s first_s 120th_s wait_s active_s J/pass')
    for n in (1, 2, 4):
        totals, *columns = zip(*metrics[n])
        print(n, sum(totals), *(round(median(c), 4) for c in columns))
    for n in (0, 1, 2, 4):
        probes = [w for (_, k), w in windows.items() if k == n]
        p95s = [float(w['ttft_p95_s']) * 1000 for w in probes]
        print(n, 'probes', sum(int(w['probes']) for w in probes), 'median/max p95 ms', median(p95s), max(p95s))
    for x, y in pairs:
        v, c = ratios[x, y], paired_counts[x, y]
        print(f'{y} vs {x}: median {median(v):.4f}x, range {min(v):.4f} to {max(v):.4f};',
              f'longer active but earlier finish: {c["all"]}/1440, {c["both"]}/{c[True, True]} among both correct;',
              f'only {x}: {c[True, False]}, only {y}: {c[False, True]}, neither: {c[False, False]}')


if __name__ == '__main__':
    main()
