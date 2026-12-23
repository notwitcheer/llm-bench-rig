"""Recompute the paired estimates on CPU. No inference or tool execution."""

import argparse, csv, hashlib, math, statistics as stats
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = "afdb14c3d0425593a9af9cf4de828ec644f9805d64222b99d19aac9bcf02984a"


def read(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != EXPECTED:
        raise ValueError("wrong pairs.csv: check the release and original bytes")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if (
        len(rows) != 899
        or len({r["id"] for r in rows}) != 899
        or len({r["request_sha256"] for r in rows}) != 899
    ):
        raise ValueError("incomplete or duplicate input")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data/pairs.csv")
    parser.add_argument("--show", metavar="ID")
    parser.add_argument(
        "--changes", action="store_true", help="list every pair where one model passed"
    )
    args = parser.parse_args()
    rows = read(args.csv)
    if args.show and not any(r["id"] == args.show for r in rows):
        parser.error("unknown ID")
    n = len(rows)
    pairs = Counter(
        (r["pups_result"] == "pass", r["iq3_result"] == "pass") for r in rows
    )
    both, a, b, neither = [pairs[k] for k in [(1, 1), (1, 0), (0, 1), (0, 0)]]
    d = (a - b) / n
    half = 1.96 * math.sqrt(((a + b) / n - d * d) / n)
    exact = min(
        1, 2 * sum(math.comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b)
    )
    print(
        f"{n} paired tests: both pass {both}, Pups only {a}, IQ3 only {b}, neither {neither}"
    )
    print(
        f"Pups minus IQ3 {100 * d:+.2f} pp; paired Wald 95% CI [{100 * (d - half):+.2f}, {100 * (d + half):+.2f}] pp"
    )
    print(f"Exact McNemar p={exact:.6f}; lower bound >= -5 pp: {d - half >= -0.05}")
    for name in ["pups", "iq3"]:

        def col(key):
            return [float(r[name + "_" + key]) for r in rows]

        passed = sum(r[name + "_result"] == "pass" for r in rows)
        wall = col("wall_s")
        print(
            f"{name}: {passed}/{n} ({100 * passed / n:.2f}%), wall median {stats.median(wall):.3f}s, total {sum(wall):.3f}s"
        )
        print(
            "median prefill / decode (tokens/s):",
            *(round(stats.median(col(k)), 2) for k in ["prefill_tps", "decode_tps"]),
        )
    diffs = [float(r["pups_wall_s"]) - float(r["iq3_wall_s"]) for r in rows]
    print(
        "IQ3 faster:",
        sum(v > 0 for v in diffs),
        "Pups faster:",
        sum(v < 0 for v in diffs),
        "median paired difference (s):",
        round(stats.median(diffs), 3),
    )
    for cat in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == cat]
        print(
            cat,
            "passes (Pups, IQ3, out of):",
            *(sum(r[p + "_result"] == "pass" for r in group) for p in ("pups", "iq3")),
            len(group),
        )
    for r in rows:
        if r["id"] == args.show or (
            args.changes
            and ((r["pups_result"] == "pass") != (r["iq3_result"] == "pass"))
        ):
            print(r["id"], r["pups_result"], r["iq3_result"], r["request_sha256"])


if __name__ == "__main__":
    main()
