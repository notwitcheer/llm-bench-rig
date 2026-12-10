#!/usr/bin/env python3
"""gguf_hdr.py: header-only GGUF parse (no tensor data read). CPU, stdlib.
usage: gguf_hdr.py <file.gguf> [<file2> ...] -> one JSON line per file:
  n_tensors, n_kv, split.no/count, tensor-name prefixes, blk indices, has_mtp (blk.40.*), per_layer_token_embd presence.
"""
import json, struct, sys

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def rd(f, fmt):
    n = struct.calcsize(fmt)
    b = f.read(n)
    if len(b) != n:
        raise EOFError("short header read")
    return struct.unpack(fmt, b)[0]


def rstr(f):
    n = rd(f, "<Q")
    return f.read(n).decode("utf-8", "replace")


def rval(f, t):
    if t in SCALAR:
        return rd(f, SCALAR[t])
    if t == 8:
        return rstr(f)
    if t == 9:
        et = rd(f, "<I")
        n = rd(f, "<Q")
        if et in SCALAR and et != 8:
            f.seek(struct.calcsize(SCALAR[et]) * n, 1)  # skip big numeric arrays
            return {"array_of": et, "n": n}
        keep = []
        for i in range(n):  # must consume every element (strings are variable-length)
            v = rval(f, et)
            if i < 64:
                keep.append(v)
        return {"array_of": et, "n": n, "items": keep if n <= 64 else "truncated"}
    raise ValueError(f"unknown gguf value type {t}")


def parse(path):
    out = {"file": path.rsplit("/", 1)[-1]}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        ver = rd(f, "<I")
        n_t = rd(f, "<Q")
        n_kv = rd(f, "<Q")
        kv = {}
        for _ in range(n_kv):
            k = rstr(f)
            t = rd(f, "<I")
            v = rval(f, t)
            if isinstance(v, (int, float, str, bool)):
                kv[k] = v
        names = []
        for _ in range(n_t):
            names.append(rstr(f))
            nd = rd(f, "<I")
            f.seek(8 * nd + 4 + 8, 1)  # dims + type + offset (header only)
    blk = sorted({int(n.split(".")[1]) for n in names if n.startswith("blk.") and n.split(".")[1].isdigit()})
    out.update({
        "gguf_version": ver,
        "n_tensors": n_t,
        "n_kv": n_kv,
        "architecture": kv.get("general.architecture"),
        "split_no": kv.get("split.no"),
        "split_count": kv.get("split.count"),
        "split_tensors_count": kv.get("split.tensors.count"),
        "blk_min": blk[0] if blk else None,
        "blk_max": blk[-1] if blk else None,
        "n_blk_indices": len(blk),
        "has_mtp_blk40": any(n.startswith("blk.40.") for n in names),
        "n_blk40_tensors": sum(1 for n in names if n.startswith("blk.40.")),
        "has_per_layer_token_embd": "per_layer_token_embd.weight" in names,
        "tensor_names_sample": names[:3],
        "only_ple_tensor": names == ["per_layer_token_embd.weight"],
    })
    return out


def arch_tmpl(path):
    """'<arch> <sha256 of tokenizer.chat_template>' (the embedded template, UTF-8, no trailing newline added)."""
    import hashlib
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        rd(f, "<I"); n_t = rd(f, "<Q"); n_kv = rd(f, "<Q")
        arch = tmpl = None
        for _ in range(n_kv):
            k = rstr(f); t = rd(f, "<I"); v = rval(f, t)
            if k == "general.architecture":
                arch = v
            if k == "tokenizer.chat_template":
                tmpl = v
    assert isinstance(tmpl, str), "no tokenizer.chat_template"
    return f"{arch} {hashlib.sha256(tmpl.encode('utf-8')).hexdigest()}"


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--arch-tmpl":
        print(arch_tmpl(sys.argv[2]))
    else:
        for p in sys.argv[1:]:
            print(json.dumps(parse(p)))
