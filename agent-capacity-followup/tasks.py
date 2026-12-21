"""Fixed, checkable task families for the agent-capacity pilot.

Every task is generated from (family, seed) with a seeded RNG, so the same
job id gives the same inputs on every arm. The verifier is ours: it reads the
output file and compares it to the expected text. No model-written code is
ever executed; the only computation tool is a restricted arithmetic evaluator.
"""
import ast
import json
import operator
import random

FAMILIES = [
    "csv_sum",
    "json_key_fix",
    "log_count",
    "sorted_unique",
    "date_diff",
    "replace_map",
    "transpose",
    "median",
]

_WORDS = ["Alpha", "beta", "GAMMA", "delta", "Epsilon", "zeta", "eta", "Theta", "iota", "kappa"]


def build(family, seed):
    """Return (files, output_name, expected_text, instruction) for one job."""
    rng = random.Random(f"{family}:{seed}")
    if family == "csv_sum":
        rows = [(i + 1, rng.randint(10, 999)) for i in range(12)]
        files = {"data.csv": "id,amount\n" + "".join(f"{i},{a}\n" for i, a in rows)}
        expected = str(sum(a for _, a in rows))
        instr = "Read data.csv and write the integer sum of the amount column to answer.txt."
        return files, "answer.txt", expected, instr
    if family == "json_key_fix":
        obj = {
            "service": f"svc-{seed % 97}",
            "retry_count": rng.randint(1, 9),
            "timeout_ms": rng.randint(1, 60) * 1000,
            "tags": sorted(rng.sample(_WORDS, 3)),
        }
        files = {"config.json": json.dumps(obj, indent=2) + "\n"}
        fixed = {
            "service": obj["service"],
            "retries": obj["retry_count"],
            "timeout_s": obj["timeout_ms"] // 1000,
            "tags": obj["tags"],
        }
        expected = json.dumps(fixed, sort_keys=True)
        instr = (
            "Read config.json. Write fixed.json with the same content but rename retry_count to "
            "retries and convert timeout_ms to timeout_s (seconds, integer). Keep service and tags."
        )
        return files, "fixed.json", expected, instr
    if family == "log_count":
        lines, n_err = [], 0
        for i in range(30):
            level = rng.choice(["INFO", "WARN", "ERROR"])
            code = rng.choice([200, 404, 500, 503, 502, 201])
            if level == "ERROR" and code >= 500:
                n_err += 1
            lines.append(f"2026-12-01T10:{i:02d}:00 level={level} code={code} msg=m{i}")
        files = {"log.txt": "\n".join(lines) + "\n"}
        instr = "Count lines where level=ERROR and code is 500 or greater. Write the integer to count.txt."
        return files, "count.txt", str(n_err), instr
    if family == "sorted_unique":
        words = [rng.choice(_WORDS) for _ in range(40)]
        files = {"words.txt": "\n".join(words) + "\n"}
        expected = "\n".join(sorted({w.lower() for w in words}))
        instr = "Lowercase every word in words.txt, remove duplicates, sort ascending, one per line in unique.txt."
        return files, "unique.txt", expected, instr
    if family == "date_diff":
        y, m1, d1 = 2026, rng.randint(1, 6), rng.randint(1, 27)
        m2, d2 = m1 + rng.randint(0, 5), rng.randint(1, 28)
        import datetime as _dt
        a = _dt.date(y, m1, d1)
        b = _dt.date(y, m2, d2) if m2 <= 12 else _dt.date(y, 12, 28)
        files = {"dates.txt": f"start={a.isoformat()}\nend={b.isoformat()}\n"}
        instr = "Read dates.txt and write the number of days from start to end (integer) to days.txt."
        return files, "days.txt", str((b - a).days), instr
    if family == "replace_map":
        keys = ["cat", "dog", "fox", "owl", "bee"]
        vals = ["ant", "bat", "cow", "doe", "elk"]
        mapping = dict(zip(keys, vals))
        tokens = [rng.choice(keys + ["tree", "rock"]) for _ in range(18)]
        text = "\n".join(" ".join(tokens[i:i + 6]) for i in range(0, 18, 6)) + "\n"
        files = {"map.json": json.dumps(mapping, sort_keys=True) + "\n", "text.txt": text}
        out_lines = [" ".join(mapping.get(t, t) for t in line.split()) for line in text.splitlines()]
        instr = "Replace each whole word in text.txt using map.json (keys not in map stay). Write result to out.txt."
        return files, "out.txt", "\n".join(out_lines), instr
    if family == "transpose":
        m = [[rng.randint(0, 99) for _ in range(4)] for _ in range(3)]
        files = {"matrix.csv": "\n".join(",".join(map(str, r)) for r in m) + "\n"}
        t = [[m[r][c] for r in range(3)] for c in range(4)]
        expected = "\n".join(",".join(map(str, r)) for r in t)
        instr = "matrix.csv is 3 rows by 4 columns. Write its transpose (4 rows by 3 columns, comma separated) to t.csv."
        return files, "t.csv", expected, instr
    if family == "median":
        vals = [rng.randint(1, 500) for _ in range(9)]
        files = {"values.txt": "\n".join(map(str, vals)) + "\n"}
        expected = str(sorted(vals)[4])
        instr = "values.txt has 9 integers, one per line. Write their median (integer, the middle value) to median.txt."
        return files, "median.txt", expected, instr
    raise ValueError(f"unknown family {family!r}")


def job_prompt(family, seed, job_id):
    _, out, _, instr = build(family, seed)
    return (
        f"TASK_ID: {family}:{seed}\nJOB: {job_id}\n{instr}\n"
        f"Work only inside your working directory. Use the tools. When the output file is written, "
        f"call finish with a one-line summary."
    )


def _normalise(text):
    return "\n".join(line.rstrip() for line in text.strip().splitlines())


def verify(workdir, family, seed):
    """Return (ok, fail_class). fail_class is None when ok."""
    _, out, expected, _ = build(family, seed)
    import os
    path = os.path.join(workdir, out)
    if not os.path.isfile(path):
        return False, "missing_output"
    with open(path, encoding="utf-8", errors="replace") as fh:
        got = fh.read()
    if family == "json_key_fix":
        try:
            ok = json.loads(got) == json.loads(expected)
        except ValueError:
            return False, "wrong_output"
        return (True, None) if ok else (False, "wrong_output")
    if _normalise(got) == _normalise(expected):
        return True, None
    return False, "wrong_output"


# ---- restricted calculator: numbers and + - * / // % ** (exponent <= 8), parentheses ----
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def calc(expr):
    """Evaluate arithmetic only. Raises ValueError on anything else."""
    if not isinstance(expr, str) or len(expr) > 200:
        raise ValueError("expression must be a string of at most 200 characters")
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        value = evaluate(node)
        if isinstance(value, int) and value.bit_length() > 512:
            raise ValueError('intermediate result too large')
        if isinstance(value, float) and not __import__('math').isfinite(value):
            raise ValueError('non-finite result')
        return value

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                base, exp = ev(node.left), ev(node.right)
                if not isinstance(exp, int) or exp < 0 or exp > 8:
                    raise ValueError("exponent out of range")
                return base ** exp
            fn = _BIN.get(type(node.op))
            if fn is None:
                raise ValueError("operator not allowed")
            return fn(ev(node.left), ev(node.right))
        raise ValueError("node not allowed")

    value = ev(tree)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value
