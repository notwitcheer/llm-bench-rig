"""Recheck saved, normalised calls offline across both weekend legs. Standard library only."""
import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from itertools import product
from pathlib import Path
from ledger import build, evaluate, require

PRIMARY_BATCHES = list(range(0, 10))
MAIN_EXT_BATCHES = list(range(10, 56))
LATE_EXT_BATCHES = list(range(240, 284))
ALL_BATCHES = PRIMARY_BATCHES + MAIN_EXT_BATCHES + LATE_EXT_BATCHES

FAMILY_NAMES = {
    0: 'unique',
    1: 'near_duplicate',
    2: 'last_row',
    3: 'last_approved',
}


def phase_of(b):
    if 0 <= b < 10:
        return 'primary'
    if 10 <= b < 56:
        return 'main_extension'
    if 240 <= b < 284:
        return 'late_extension'
    raise RuntimeError(f'unexpected batch {b}')


def mcnemar_exact(n10, n01):
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def wilson(k, n, z=1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return centre - half, centre + half


def newcombe_paired(n11, n10, n01, n00):
    """Newcombe method 10 paired 95% CI for diff = pA - pB (in percentage points)."""
    n = n11 + n10 + n01 + n00
    a = n11 + n10
    b = n11 + n01
    p1 = a / n
    p2 = b / n
    l1, u1 = wilson(a, n)
    l2, u2 = wilson(b, n)
    # Phi correlation coefficient
    den = math.sqrt((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00))
    if den == 0:
        phi = 0.0
    else:
        num = abs(n11 * n00 - n10 * n01) - n / 2.0
        if num <= 0:
            phi = 0.0
        else:
            phi = math.copysign(num / den, n11 * n00 - n10 * n01)
    delta_l = math.sqrt((p1 - l1) ** 2 - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2)
    delta_u = math.sqrt((p2 - l2) ** 2 - 2.0 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2)
    diff = p1 - p2
    return diff * 100.0, (diff - delta_l) * 100.0, (diff + delta_u) * 100.0


def default_data_path():
    here = Path(__file__).resolve().parent
    for candidate in (here / 'pairs.jsonl', here / 'data' / 'pairs.jsonl'):
        if candidate.exists():
            return candidate
    raise FileNotFoundError('pairs.jsonl not found next to replay.py or in data/')


def replay(data_path=None):
    data_path = Path(data_path) if data_path else default_data_path()
    records = {}
    for line in data_path.read_text().splitlines():
        b, j, a, request_hash, part, batch, grade, wall, tokens = json.loads(line)
        key = (b, j, a)
        require(key not in records, f'duplicate key {key}')
        records[key] = (request_hash, part, batch, grade, wall, tokens)

    expected_keys = set(product(ALL_BATCHES, range(60), 'AB'))
    require(set(records) == expected_keys, f'incomplete or unexpected batch manifest: {len(records)} vs {len(expected_keys)}')

    totals = Counter()
    pair_outcomes = Counter()
    fam_pair_outcomes = Counter()
    latest = Counter()
    wrong_by_fam = Counter()
    wrong_detail = Counter()
    part_mismatch = Counter()
    times = {}
    faster = Counter()
    seen = set()
    examples = {}

    for b in ALL_BATCHES:
        sec = phase_of(b)
        groups = [sec, 'all_complete']
        if sec in ('main_extension', 'late_extension'):
            groups.append('combined_extension')

        for j in range(60):
            req, expected, (family, loc, depth) = build(b, j)
            digest = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()
            require(digest not in seen, 'duplicate prompt')
            seen.add(digest)

            content_lines = req['messages'][0]['content'].splitlines()
            ledger_lines = content_lines[1:-2]
            batch_to_part = {}
            for row_s in ledger_lines:
                toks = row_s.split()
                batch_to_part[toks[1].split('=')[1]] = toks[0]

            if family == 3:
                rows = [s for s in ledger_lines if s.startswith(expected['part'] + ' ')]
                require(len(rows) == 3 and [s.split()[-1] for s in rows] == ['APPROVED', 'APPROVED', 'PENDING'], 'bad fam3 input')
                values = [s.split()[1].split('=')[1] for s in rows]
                require(expected['batch'] == values[1] and len(set(values)) == 3, 'bad fam3 expectation')
            elif family == 2:
                rows = [s for s in ledger_lines if s.startswith(expected['part'] + ' ')]
                require(len(rows) == 2, 'bad fam2 input')
                superseded_val = rows[0].split()[1].split('=')[1]
            elif family == 1:
                near_batches = {
                    s.split()[1].split('=')[1]
                    for s in ledger_lines
                    if s.split()[0].startswith(expected['part'][:-2]) and s.split()[0] != expected['part']
                }

            pair = {}
            wall_pair = {}
            pass_pair = {}
            for a in 'AB':
                recorded, part, batch, grade, wall, tokens = records[b, j, a]
                require(digest == recorded and wall > 0 and tokens > 10000, 'hash or measurement mismatch')
                args = dict(part=part, batch=batch)
                # The exporter verified one native dispatch call before retaining its arguments.
                fn = dict(name='dispatch', arguments=json.dumps(args))
                choice = dict(finish_reason='tool_calls', message=dict(tool_calls=[dict(function=fn)]))
                require(evaluate(dict(choices=[choice]), expected) == grade, 'grade mismatch')

                if part != expected['part']:
                    part_mismatch[sec, a] += 1
                wall_pair[a] = wall
                pass_pair[a] = (grade == 'pass')

                for grp in groups:
                    totals[grp, a, grade] += 1
                    times.setdefault((grp, a, depth), []).append(wall)
                    if grade != 'pass':
                        wrong_by_fam[grp, a, family] += 1
                        if family == 3:
                            if part == expected['part'] and batch == values[0]:
                                cat = 'fam3_older_approved'
                            elif part == expected['part'] and batch == values[2]:
                                cat = 'fam3_pending'
                            else:
                                cat = 'fam3_other'
                        elif family == 1:
                            cat = 'fam1_near_duplicate' if batch in near_batches else 'fam1_other_ledger_row'
                        elif family == 2:
                            cat = 'fam2_superseded' if batch == superseded_val else 'fam2_other_ledger_row'
                        else:
                            cat = 'fam0_other'
                        wrong_detail[grp, a, cat] += 1

                    if family == 3:
                        if part == expected['part'] and batch in values:
                            label = ('older approved', 'latest approved', 'pending')[values.index(batch)]
                        else:
                            label = 'other'
                        latest[grp, a, label] += 1
                        if grp == sec:
                            pair[a] = (label, args)

            outcome = (pass_pair['A'], pass_pair['B'])
            for grp in groups:
                pair_outcomes[grp, outcome] += 1
                fam_pair_outcomes[grp, family, outcome] += 1
                if wall_pair['A'] > wall_pair['B']:
                    faster[grp, depth, 'B'] += 1
                elif wall_pair['A'] < wall_pair['B']:
                    faster[grp, depth, 'A'] += 1
                else:
                    faster[grp, depth, 'tie'] += 1

            if family == 3 and 'first_main_stale' not in examples and sec == 'main_extension' and pair['A'][0] == 'older approved' and pair['B'][0] == 'latest approved':
                examples['first_main_stale'] = (b, j, rows, pair, wall_pair)
            if family == 3 and 'first_late_stale' not in examples and sec == 'late_extension' and pair['A'][0] == 'older approved' and pair['B'][0] == 'latest approved':
                examples['first_late_stale'] = (b, j, rows, pair, wall_pair)
            if family == 3 and pair['A'][0] == 'other':
                examples.setdefault('fam3_other', []).append((b, j, rows, pair, expected))

    print(f'{len(seen)} distinct matched prompts; {len(records)} calls checked; part-arg mismatches: {sum(part_mismatch.values())}')
    for grp in ('primary', 'main_extension', 'late_extension', 'combined_extension', 'all_complete'):
        n11 = pair_outcomes[grp, (True, True)]
        n10 = pair_outcomes[grp, (True, False)]
        n01 = pair_outcomes[grp, (False, True)]
        n00 = pair_outcomes[grp, (False, False)]
        n_pairs = n11 + n10 + n01 + n00
        diff, lo, hi = newcombe_paired(n11, n10, n01, n00)
        pval = mcnemar_exact(n10, n01)
        print(f'\n[{grp}] N={n_pairs} pairs | paired (n11,n10,n01,n00)=({n11},{n10},{n01},{n00}) | diff={diff:+.2f} pp 95% CI [{lo:+.2f}, {hi:+.2f}] pp | exact McNemar p={pval:.6f}')
        for a in 'AB':
            p_cnt = totals[grp, a, 'pass']
            w_cnt = totals[grp, a, 'wrong']
            meds = [round(statistics.median(times[grp, a, d]), 3) for d in (1024, 2304)]
            fams = [wrong_by_fam[grp, a, i] for i in range(4)]
            print(f'  {a}: pass={p_cnt}/{n_pairs} ({p_cnt/n_pairs*100:.2f}%) wrong={w_cnt} | wrong_by_family={fams} | median_s(1024,2304)={meds}')
            rev = {k: latest[grp, a, k] for k in ('latest approved', 'older approved', 'pending', 'other') if latest[grp, a, k]}
            print(f'     last_approved breakdown (n={n_pairs//4}): {rev}')
            det = {k: v for (g_, a_, k), v in sorted(wrong_detail.items()) if g_ == grp and a_ == a}
            if det:
                print(f'     error categories: {det}')
        fn11 = fam_pair_outcomes[grp, 3, (True, True)]
        fn10 = fam_pair_outcomes[grp, 3, (True, False)]
        fn01 = fam_pair_outcomes[grp, 3, (False, True)]
        fn00 = fam_pair_outcomes[grp, 3, (False, False)]
        fdiff, flo, fhi = newcombe_paired(fn11, fn10, fn01, fn00)
        fpval = mcnemar_exact(fn10, fn01)
        print(f'  last_approved paired (n={n_pairs//4}): (n11,n10,n01,n00)=({fn11},{fn10},{fn01},{fn00}) | diff={fdiff:+.2f} pp 95% CI [{flo:+.2f}, {fhi:+.2f}] pp | p={fpval:.6f}')
        for d in (1024, 2304):
            b_fast = faster[grp, d, 'B']
            a_fast = faster[grp, d, 'A']
            ties = faster[grp, d, 'tie']
            med_a = statistics.median(times[grp, 'A', d])
            med_b = statistics.median(times[grp, 'B', d])
            paired_diffs = [ta - tb for ta, tb in zip(times[grp, 'A', d], times[grp, 'B', d])]
            med_diff = statistics.median(paired_diffs)
            print(f'  depth {d} (n={n_pairs//2}): A med {med_a:.3f}s vs B med {med_b:.3f}s (ratio {med_a/med_b:.2f}x, median paired A-B +{med_diff:.3f}s); B faster {b_fast}/{n_pairs//2}, A faster {a_fast}, tie {ties}')

    for key, label in (('first_main_stale', 'First main-extension stale A / current B example'),
                       ('first_late_stale', 'First late-extension (Sunday) stale A / current B example')):
        if key in examples:
            b, j, rows, pair, wall_pair = examples[key]
            print(f'\n{label}: python3 ledger.py {b} {j}')
            print(*rows, sep='\n')
            print(json.dumps({'A': pair['A'], 'B': pair['B'], 'wall_s': {k: round(v, 3) for k, v in wall_pair.items()}}, indent=2))
    if 'fam3_other' in examples:
        print('\nlast_approved non-revision ("other") errors:')
        for b, j, rows, pair, expected in examples['fam3_other']:
            print(f'  batch {b} row {j}: expected={expected["batch"]} A={pair["A"][1]["batch"]} B={pair["B"][1]["batch"]}')
            print('   ', ' | '.join(rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jsonl', type=Path, default=None, help='Optional path to pairs.jsonl')
    args = ap.parse_args()
    replay(args.jsonl)
