#!/usr/bin/env python3
"""9d7: direct ExLlamaV3 runner for Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB (replication item, rev 4).

Predecessors: 9d4 (rev 2) stopped at startup with HARNESS on exllamav3 master 1a572759; 9d6 (rev 3)
passed startup on exllamav3 dev 7664d484 (78.55 s, 17850 MiB) then failed short_text with HARNESS
(ModuleNotFoundError: transformers in venv-exl3-dev, lazily imported by hf_chat_template). 9d7 pins
transformers==5.27.0 alongside dev 7664d484 and adds an unmocked CPU chat-template preflight
(--chat-template) over SHORT_PROMPT, TOOL_PROMPT + TOOLS and ctx_8192 on the real checkpoint.

Not a server: no listening socket is opened. Uses the pinned ExLlamaV3 package
through its own model_init / Generator / Job / ArgmaxSampler API. test_runner_api.py checks the call
shapes against that pin on CPU (static signatures plus mocks). No Qwen4 parity test is run.

Modes
  --admit        CPU only: Config.from_directory + Model.from_config on the local dir. No tensors, no GPU.
  --tensor-keys  CPU only: walks the modules the runner instantiates (text component and MTP draft
                 component, same calls as init()) and checks every expected tensor key against the
                 checkpoint index and the shard headers. Reads no tensor data. Exit 0 PASS, 2 FAIL.
  --chat-template CPU only: unmocked Tokenizer.from_config + hf_chat_template check on the real
                 checkpoint (SHORT_PROMPT, TOOL_PROMPT + TOOLS, long_prompt 8192) and pinned
                 transformers version. Reads no tensor data. Exit 0 PASS, 2 FAIL.
  --plan         CPU only: write the leg plan and budgets. No model load.
  --run          GPU: load with the --gpu_split 16 load budget and run the legs. Only ever launched by the
                 queue item, after its NOT_BEFORE gate, the night-lib drain and a free-card check.

Legs are resumable: a leg with a finished out/legs/<leg>.json is skipped. Before any model load the
runner runs the earliest-deadline guard (startup plus the smallest pending leg must fit before the
deadline); if not, it exits 3 without loading. Before each leg it checks the leg budget against the
deadline and exits 3 without starting that leg. A failed startup is terminal.
Failures are written with their phase and a failure_class (model | harness | oom).

Cap semantics: --gpu_split 16 is a load-time budget that is REQUESTED here
(cap_requested_by_budget). Whether the process actually stays under 16 GiB is a measured outcome
(nvidia-smi peak, classified by analysis.py), never assumed here.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import threading
import time
import traceback

PINNED_EXL3 = "7664d484e0f44d15c65bf1b89259649b185ebd4c"  # turboderp-org/exllamav3 dev (9d6/9d7)
PINNED_TRANSFORMERS = "5.27.0"  # pinned for hf_chat_template in venv-exl3-dev (9d7)
PREDECESSOR_EXL3_9D4 = "1a572759cac402190a9a2b4e0d2cd0bed08c0896"  # master, 9d4 HARNESS (not used)
MODEL_REPO = "Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB"
MODEL_REV = "7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5"
CAP_GB = 16  # requested --gpu_split budget per device, in GB
CACHE_TOKENS = 266240  # 256K context plus generation headroom
CACHE_QUANT_BITS = 4  # INT4 KV request
CTX_TARGETS = [8192, 32768, 65536, 131072, 262144]
LEG_BUDGET_MIN = {
    "startup": 12, "short_text": 4, "tool_call": 6,
    "ctx_8192": 10, "ctx_32768": 15, "ctx_65536": 20, "ctx_131072": 30, "ctx_262144": 40,
}
EXPECTED_CARD_MIN = sum(LEG_BUDGET_MIN.values())  # 137 planned leg budgets
WORST_CASE_CARD_MIN = 179  # first-block worst case

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}]
SHORT_PROMPT = "Reply with exactly this text and nothing else: ALPHA-9D4"
TOOL_PROMPT = "What is the weather in Lyon right now? Use the tool."
NEEDLE = "4471"
FILLER = ("The quick reference table lists unit prices, shipping zones and warranty terms "
          "for every catalogue entry in the appendix. ")
MAX_NEW_TOKENS = 256
# exception types that mean our code or API drift, not the model
HARNESS_EXC = (ImportError, AttributeError, NotImplementedError, KeyError, TypeError, ValueError, AssertionError)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def all_legs():
    return ["startup", "short_text", "tool_call"] + [f"ctx_{n}" for n in CTX_TARGETS]


def leg_budget_s(leg):
    return LEG_BUDGET_MIN[leg] * 60


def earliest_needed_s(pending):
    """Time that must remain before a model load is worth starting: the startup budget when startup
    is still pending, plus the smallest budget among the other pending legs. Conservative by design."""
    need = leg_budget_s("startup") if "startup" in pending else 0
    rest = [leg_budget_s(l) for l in pending if l != "startup"]
    if rest:
        need += min(rest)
    return need


def build_args(model_dir, cache_size=CACHE_TOKENS, cache_quant=CACHE_QUANT_BITS, mtp=True, gpu_split=CAP_GB):
    """Argument namespace for exllamav3.model_init.init, built from ExLlamaV3's own add_args."""
    from argparse import ArgumentParser
    from exllamav3 import model_init
    p = ArgumentParser()
    model_init.add_args(p, cache=True, default_cache_size=cache_size, add_draft_model_args=True,
                        add_sampling_args=True)
    argv = ["-m", model_dir, "-gs", str(gpu_split), "-cs", str(cache_size), "-cq", str(cache_quant)]
    if mtp:
        argv += ["-mtp"]
    return p.parse_args(argv)


def admit(model_dir):
    """CPU-only config admission against the actual local dir."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from exllamav3 import Config, Model
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    c = Config.from_directory(model_dir)
    m = Model.from_config(c)
    from exllamav3.modules.hyperconnections import GatedResidual
    q = cfg.get("quantization_config", {})
    return {
        "exllamav3_commit": PINNED_EXL3,
        "exllamav3_predecessor_9d4_not_used": PREDECESSOR_EXL3_9D4,
        "dev_feature_gated_residual_load_proj": hasattr(GatedResidual, "_load_proj_weight"),
        "model_architectures": cfg.get("architectures"),
        "config_class": type(c).__name__,
        "model_class": type(m).__name__,
        "quant_method": q.get("quant_method"),
        "bits": q.get("bits"), "head_bits": q.get("head_bits"), "expert_bpw": q.get("expert_bpw"),
        "config_json_sha256": sha256_file(os.path.join(model_dir, "config.json")),
        "admitted": True,
    }


class GpuSampler(threading.Thread):
    """nvidia-smi memory sampler (1 Hz) for the peak VRAM readout (whole-card used memory)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak_mib = 0
        self.samples = 0
        self.stop_flag = threading.Event()

    def run(self):
        import subprocess
        while not self.stop_flag.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout.strip().splitlines()
                if out:
                    self.peak_mib = max(self.peak_mib, int(out[0]))
                    self.samples += 1
            except Exception:
                pass
            self.stop_flag.wait(1.0)


def rss_hwm_kib():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except Exception:
        return None
    return None


def prompt_ids(prompt, tokenizer):
    """Token ids as a [1, seq_len] tensor. Accepts text (encoded here) or ids from hf_chat_template."""
    if isinstance(prompt, str):
        ids = tokenizer.encode(prompt, add_bos=False, encode_special_tokens=True)
    else:
        ids = prompt
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)  # exllamav3 Job expects [1, seq_len]
    return ids


def make_job(ids, tokenizer):
    """Greedy job with the tokenizer's EOS as the stop condition."""
    from exllamav3 import Job
    from exllamav3.generator.sampler import ArgmaxSampler
    eos = getattr(tokenizer, "eos_token_id", None)
    return Job(input_ids=ids, max_new_tokens=MAX_NEW_TOKENS, sampler=ArgmaxSampler(),
               stop_conditions=[eos] if eos is not None else None)


def stream(generator, prompt, tokenizer):
    """Run one job; return text, token count, TTFT (s), total (s), eos reason, accepted drafts."""
    ids = prompt_ids(prompt, tokenizer)
    prompt_tokens = int(ids.shape[-1])
    job = make_job(ids, tokenizer)
    t0 = time.time()
    generator.enqueue(job)
    result = {"text": None, "prompt_tokens_requested": prompt_tokens, "new_tokens": None,
              "ttft_s": None, "total_s": None, "eos_reason": None, "accepted_draft_tokens": None}
    while generator.num_remaining_jobs():
        for r in generator.iterate():
            if r.get("job") is not job:
                continue
            if r.get("stage") == "error":
                raise RuntimeError(f"generator error: {r}")
            if r.get("stage") == "streaming" and result["ttft_s"] is None:
                result["ttft_s"] = round(time.time() - t0, 3)
            if r.get("eos"):
                result["text"] = r.get("full_completion")
                result["new_tokens"] = r.get("new_tokens")
                result["total_s"] = round(time.time() - t0, 3)
                result["eos_reason"] = r.get("eos_reason")
                result["time_prefill_s"] = r.get("time_prefill")
                result["time_generate_s"] = r.get("time_generate")
                # SD counters sit at the top level of the eos result (not nested)
                result["accepted_draft_tokens"] = r.get("accepted_draft_tokens")
                result["rejected_draft_tokens"] = r.get("rejected_draft_tokens")
    return result


def long_prompt(tokenizer, target_tokens):
    """Chat prompt whose rendered length is >= target; return (text, rendered_tokens)."""
    t1 = int(tokenizer.encode(FILLER, add_bos=False).shape[-1])
    t2 = int(tokenizer.encode(FILLER * 2, add_bos=False).shape[-1])
    tpf = max(1, t2 - t1) if t2 > t1 else max(1, t1)  # marginal tokens per repetition (handles BPE boundary merge)
    filler_n = max(1, (target_tokens - 64) // tpf + 2)
    for _ in range(5):
        text = f"Remember this code: {NEEDLE}. " + FILLER * filler_n + \
            "\nWhat was the code I asked you to remember? Answer with the number only."
        rendered = tokenizer.hf_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
        n = int(rendered.shape[-1])
        if n >= target_tokens:
            return text, n
        # adjust filler_n from observed average if growing, else fail fast
        if n <= 64:
            break
        add = max(1, (target_tokens - n) // max(1, tpf) + 2)
        filler_n += add
    raise ValueError(f"long prompt short of target: {n} < {target_tokens}")


def classify(e):
    """oom: CUDA out-of-memory text. harness: our code or API drift (import, signature, attribute,
    our own value checks). model: anything else raised while loading or generating."""
    msg = repr(e).lower()
    if "out of memory" in msg:
        return "oom"
    if isinstance(e, HARNESS_EXC):
        return "harness"
    return "model"


def write_leg(legdir, rec):
    path = os.path.join(legdir, f"{rec['leg']}.json")
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    os.replace(tmp, path)
    print(f"leg {rec['leg']}: {rec['status']} ({rec.get('failure_class')})", flush=True)


def read_leg(legdir, leg):
    path = os.path.join(legdir, f"{leg}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def default_load_model(largs):
    """ExLlamaV3's own loader: init (model, cache, tokenizer, draft) and a Generator on top."""
    from exllamav3 import Generator
    from exllamav3.model_init import init
    model, config, cache, tokenizer, draft_model, draft_config, draft_cache = init(largs)
    gen = Generator(model=model, cache=cache, tokenizer=tokenizer, draft_model=draft_model,
                    draft_cache=draft_cache)
    return gen, tokenizer


def run_legs(args, deadline_epoch, load_model=None):
    """Run pending legs. load_model is injectable for CPU tests; the default is ExLlamaV3's own init."""
    if load_model is None:
        load_model = default_load_model
    out = args.out
    legdir = os.path.join(out, "legs")
    os.makedirs(legdir, exist_ok=True)
    startup_rec = read_leg(legdir, "startup")
    if startup_rec is not None and startup_rec["status"] != "pass":
        print("startup already failed (terminal record); nothing to run", flush=True)
        return 0
    pending = [l for l in all_legs() if read_leg(legdir, l) is None]
    if not pending:
        print("all legs already complete", flush=True)
        return 0

    # earliest-deadline guard, BEFORE any model load: do not load just to exit 3
    remaining = deadline_epoch - time.time()
    need = earliest_needed_s(pending)
    if remaining < need:
        print(f"earliest-deadline guard: {int(remaining)} s left, {need} s needed before any model load; "
              f"exit 3 without loading", flush=True)
        return 3

    sampler = GpuSampler()
    sampler.start()
    t_load0 = time.time()
    cfg_record = {"cap_gb_requested_by_budget": CAP_GB, "cap_requested_by_budget": True,
                  "cache_size_tokens": CACHE_TOKENS, "cache_quant_bits": CACHE_QUANT_BITS, "mtp": True}
    try:
        largs = build_args(args.model_dir, cache_size=CACHE_TOKENS, cache_quant=CACHE_QUANT_BITS, mtp=True,
                           gpu_split=CAP_GB)
        generator, tokenizer = load_model(largs)
        load_s = round(time.time() - t_load0, 2)
    except Exception as e:  # startup failure (terminal)
        sampler.stop_flag.set()
        rec = {"leg": "startup", "status": "fail", "phase": "load", "failure_class": classify(e),
               "error": repr(e)[:500], "traceback_tail": traceback.format_exc()[-1200:]}
        write_leg(legdir, rec)
        return 0

    if startup_rec is None:
        write_leg(legdir, {"leg": "startup", "status": "pass", "phase": "load", "failure_class": "none",
                           "load_s": load_s, "cfg": cfg_record, "peak_vram_mib_nvidia_smi": sampler.peak_mib,
                           "rss_hwm_kib": rss_hwm_kib()})
    pending = [l for l in pending if l != "startup"]

    for leg in pending:
        if time.time() + leg_budget_s(leg) > deadline_epoch:
            print(f"deadline: stop before {leg} (budget {LEG_BUDGET_MIN[leg]} min), exit 3", flush=True)
            sampler.stop_flag.set()
            return 3
        t0 = time.time()
        try:
            if leg == "short_text":
                r = stream(generator, tokenizer.hf_chat_template([{"role": "user", "content": SHORT_PROMPT}],
                                                                 add_generation_prompt=True), tokenizer)
                ok = r["text"] is not None and "ALPHA-9D4" in r["text"]
                rec = {"leg": leg, "status": "pass" if ok else "fail", "phase": "generate",
                       "failure_class": "none" if ok else "model", "result": r}
            elif leg == "tool_call":
                rendered = tokenizer.hf_chat_template([{"role": "user", "content": TOOL_PROMPT}],
                                                      add_generation_prompt=True, tools=TOOLS)
                r = stream(generator, rendered, tokenizer)
                ok = r["text"] is not None and "get_weather" in r["text"] and "Lyon" in r["text"]
                rec = {"leg": leg, "status": "pass" if ok else "fail", "phase": "generate",
                       "failure_class": "none" if ok else "model", "result": r}
            elif leg.startswith("ctx_"):
                target = int(leg.split("_")[1])
                text, n = long_prompt(tokenizer, target)
                r = stream(generator, tokenizer.hf_chat_template([{"role": "user", "content": text}],
                                                                 add_generation_prompt=True), tokenizer)
                ok = r["text"] is not None and NEEDLE in r["text"]
                rec = {"leg": leg, "status": "pass" if ok else "fail", "phase": "generate",
                       "failure_class": "none" if ok else "model", "requested_context_tokens": target,
                       "completed_prompt_tokens": n, "result": r}
            else:
                continue
        except Exception as e:
            rec = {"leg": leg, "status": "fail", "phase": "generate", "failure_class": classify(e),
                   "error": repr(e)[:500], "traceback_tail": traceback.format_exc()[-1200:]}
        rec["wall_s"] = round(time.time() - t0, 2)
        rec["peak_vram_mib_nvidia_smi"] = sampler.peak_mib
        rec["rss_hwm_kib"] = rss_hwm_kib()
        write_leg(legdir, rec)
        if rec["status"] != "pass" and leg in ("short_text", "tool_call"):
            print(f"{leg} did not pass; stopping later legs", flush=True)
            break
    sampler.stop_flag.set()
    return 0


# ---------------------------------------------------------------------------------------------
# 9d6 CPU tensor-key preflight (--tensor-keys). Reads the index and the shard HEADERS only.
# Walks the modules that init() really builds (text component: Model.from_config(config);
# MTP draft: Model.from_config(config, component="mtp")), and checks each module's expected keys.
# Loader rules are taken from the pinned dev tree (file:line in the comments). A module class with
# no rule is UNCLASSIFIED and fails the check (fail closed).
# ---------------------------------------------------------------------------------------------
INDEX_NAME = "model.safetensors.index.json"
# loader/safetensors.py has_tensor_group + linear.py is_exl3_storage: [[sv,svh],[su,suh],trellis]
EXL3_GROUP = [["sv", "svh"], ["su", "suh"], "trellis"]
EXL3_SUFFIXES = (".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1", ".bias")
TENSOR_KEYS_JSON = "tensor_keys.json"
TEXT_SCOPE = ("model.language_model.", "lm_head.")
MTP_SCOPE = ("mtp.",)
VISION_SCOPE = ("model.visual.",)


def read_shard_headers(model_dir, shard_names):
    """key -> shape list and key -> shard file name, from the safetensors JSON headers only."""
    shapes, shard_of = {}, {}
    for name in shard_names:
        with open(os.path.join(model_dir, name), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
        hdr.pop("__metadata__", None)
        for k, v in hdr.items():
            shapes[k] = list(v["shape"])
            shard_of[k] = name
    return shapes, shard_of


class KeyIndex:
    """Resolves checkpoint keys the way SafetensorsCollection does (has_tensor, has_tensor_group)."""

    def __init__(self, weight_map, shapes=None):
        self.weight_map = dict(weight_map)
        self.keys = set(self.weight_map)
        self.shapes = shapes or {}

    def has(self, key):
        return key in self.keys

    def has_group(self, prefix, subkeys):
        p = prefix + "."
        for sub in subkeys:
            alts = [sub] if isinstance(sub, str) else sub
            if not any(p + a in self.keys for a in alts):
                return False
        return True

    def exl3(self, prefix):
        return self.has_group(prefix, EXL3_GROUP)

    def shape(self, key):
        return self.shapes.get(key)


def proj_source(idx, prefix):
    """GatedResidual._load_proj_weight branch selection (gated_residual, hyperconnections.py:495-535):
    dense {prefix}.weight unless only the EXL3 group exists. Returns 'dense', 'exl3' or None (missing)."""
    if idx.has(prefix + ".weight"):
        return "dense"
    if idx.exl3(prefix):
        return "exl3"
    return None


def exl3_dims(idx, prefix):
    """(in, out) from the trellis shape, as the EXL3 fallback computes them: shape[0]*16, shape[1]*16."""
    s = idx.shape(prefix + ".trellis")
    if s is None or len(s) < 2:
        return None
    return (s[0] * 16, s[1] * 16)


class TensorCheck:
    def __init__(self, idx):
        self.idx = idx
        self.claimed = set()
        self.required = 0
        self.missing = []        # (module_key, class, tensor_key)
        self.shape_bad = []      # (module_key, class, why)
        self.unclassified = []   # (module_key, class)
        self.by_class = {}       # class -> {modules, required}
        self.gr_sites = {}       # site -> count resolved (text_attn, text_mlp, text_mixer, mtp_attn, ...)
        self.proj = {"dense": 0, "exl3": 0}
        self.modules = 0

    def _cls(self, cls):
        return self.by_class.setdefault(cls, {"modules": 0, "required": 0, "missing": 0})

    def need(self, owner, cls, tkey):
        self.required += 1
        self._cls(cls)["required"] += 1
        if self.idx.has(tkey):
            self.claimed.add(tkey)
            return True
        self.missing.append((owner, cls, tkey))
        self._cls(cls)["missing"] += 1
        return False

    def want(self, tkey):
        if self.idx.has(tkey):
            self.claimed.add(tkey)

    def claim_exl3(self, prefix):
        for suf in EXL3_SUFFIXES:
            self.want(prefix + suf)

    def bad_shape(self, owner, cls, why):
        self.shape_bad.append((owner, cls, why))


def _rule_linear(mod, tc, cls):
    key = mod.key
    src = proj_source(tc.idx, key)  # Linear.load: fp16 .weight, else exl3 storage (linear.py:212-540)
    if src == "dense":
        tc.need(key, cls, key + ".weight")
        tc.want(key + ".bias")
        s = tc.idx.shape(key + ".weight")
        if s is not None and mod.in_features * mod.out_features != _numel(s):
            tc.bad_shape(key, cls, f"dense numel {_numel(s)} != {mod.in_features}x{mod.out_features}")
    elif src == "exl3":
        tc.claim_exl3(key)
        tc.need(key, cls, key + ".trellis")
        tc.need(key, cls, key + ".mcg")  # every exl3 linear in the index carries a codebook marker
        d = exl3_dims(tc.idx, key)
        if d is not None and d != (mod.in_features, mod.out_features):
            tc.bad_shape(key, cls, f"trellis dims {d} != ({mod.in_features}, {mod.out_features})")
    else:
        tc.need(key, cls, key + ".weight")


def _numel(shape):
    n = 1
    for x in shape:
        n *= x
    return n


def _rule_gated_residual(mod, tc, cls, site):
    key = mod.key
    tc.need(key, cls, key + ".hc_norm.weight")
    dims = {}
    for sub in ("input_mix_weight_down", "input_mix_weight_up"):
        prefix = f"{key}.{sub}"
        src = proj_source(tc.idx, prefix)  # gated_residual._load_proj_weight, hyperconnections.py:495-535
        if src is None:
            tc.need(key, cls, prefix + ".weight")  # the 9d4 failure: dense get_tensor, absent
            continue
        tc.proj[src] += 1
        if src == "dense":
            tc.need(key, cls, prefix + ".weight")
            s = tc.idx.shape(prefix + ".weight")
            dims[sub] = tuple(s) if s is not None and len(s) == 2 else None
        else:
            tc.claim_exl3(prefix)
            tc.need(key, cls, prefix + ".trellis")
            tc.need(key, cls, prefix + ".mcg")
            dims[sub] = exl3_dims(tc.idx, prefix)
    if mod.use_combine:
        tc.need(key, cls, key + ".block_inject_weight.weight")
    if len(dims) == 2 and all(dims.values()):
        hc_h = mod.hc_mult * mod.hidden_size
        d, u = dims["input_mix_weight_down"], dims["input_mix_weight_up"]
        if set(d) != set(u) or hc_h not in d:
            tc.bad_shape(key, cls, f"down {d} / up {u} do not share (rank, hc*hidden={hc_h})")
    tc.gr_sites[site] = tc.gr_sites.get(site, 0) + 1


def _rule_rmsnorm(mod, tc, cls):
    if getattr(mod, "unweighted", False):
        return
    tk = getattr(mod, "tensor_key", None) or (mod.key + ".weight")
    alt = getattr(mod, "alt_keys", None)
    if alt and not tc.idx.has(tk):  # rmsnorm.py:60-70: stacked alt keys when the single key is absent
        for k in alt:
            tc.need(mod.key, cls, k)
    else:
        tc.need(mod.key, cls, tk)


def _rule_embedding(mod, tc, cls):
    if tc.idx.has(mod.key + ".weight"):
        tc.need(mod.key, cls, mod.key + ".weight")
    elif tc.idx.has(mod.key + ".trellis"):
        tc.need(mod.key, cls, mod.key + ".trellis")
    else:
        tc.need(mod.key, cls, mod.key + ".weight")


def _rule_gdn(mod, tc, cls):  # gated_delta_net.py:1031-1046
    a = getattr(mod, "key_a_log", None)
    if a:
        tc.need(mod.key, cls, a)
        tc.need(mod.key, cls, mod.key_dt_bias)
    c = getattr(mod, "key_conv1d_weight", None)
    if c:
        tc.want(c)  # optional in the loader


def _rule_block(mod, tc, cls):  # transformer.py:83-110
    for attr in ("key_layer_scalar", "key_attn_resid_scalar", "key_mlp_resid_scalar"):
        v = getattr(mod, attr, None)
        if v:
            tc.need(mod.key, cls, f"{mod.key}.{v}")


def _rule_bsmlp(mod, tc, cls):  # block_sparse_mlp.py:842-900 (router/expert Linears are walked as Linear)
    t = getattr(mod, "tid2eid_key", None)
    if t:
        tc.need(mod.key, cls, f"{mod.key}.{t}")
    for k in (getattr(mod, "e_score_correction_bias_key", None), "gate.e_score_correction_bias",
              getattr(mod, "e_score_bias_vl_key", None), getattr(mod, "per_expert_scale_key", None)):
        if k:
            tc.want(f"{mod.key}.{k}")


def _rule_gated_mlp(mod, tc, cls):
    if getattr(mod, "key_alpha_p", None) is not None:
        # alpha_p branch (mlp.py:314-323) is not used by this checkpoint: fail closed
        tc.unclassified.append((mod.key, cls + ":alpha_p"))


def _rule_attn(mod, tc, cls):  # attn.py:480 (sinks, non-optional when key_sinks is set)
    if getattr(mod, "key_sinks", None):
        tc.need(mod.key, cls, f"{mod.key}.{mod.key_sinks}")


def _rule_ple(mod, tc, cls):  # ple.py:334-362
    if getattr(mod, "conv_kernel_size", 0):
        tc.need(mod.key, cls, f"{mod.key}.conv1d.weight")
    if getattr(mod, "branch_scale_keys", None):
        tc.want(f"{mod.key}.branch_scales")
    tc.want(f"{mod.key}.ple_embedding.layer_multipliers")  # also read by the NGram rule (parent) when needed


def _rule_ngram(mod, tc, cls):  # ngram_embedding.py:154-190 (load) + row_table.py RowTable.find
    base = mod.key
    parent = base.rsplit(".", 1)[0]

    def table(suffix):
        """RowTable.find: <base>.shard_N.<suffix> contiguous from 0, else <base>.<suffix>. 0 when absent."""
        n = 0
        while tc.idx.has(f"{base}.shard_{n}.{suffix}"):
            tc.claimed.add(f"{base}.shard_{n}.{suffix}")
            n += 1
        if n:
            tc.required += n
            tc._cls(cls)["required"] += n
            return n
        if tc.idx.has(f"{base}.{suffix}"):
            tc.need(base, cls, f"{base}.{suffix}")
            return 1
        return 0

    if table("trellis"):  # quantized table: _load_aux, every aux tensor required (get() non-optional)
        for s in ("head_offsets", "head_vocab_sizes", "layer_multipliers", "head_bias"):
            tc.need(base, cls, f"{base}.{s}")
    elif table("weight"):  # unquantized source table
        hp = getattr(mod, "hash_params", None) or (None, None)
        if hp[0] is None:  # no hash params from config: the head tables come from the parent PLE block
            for name in ("ngram_heads_offsets", "ngram_heads_vocab_sizes", "layer_multipliers"):
                tc.need(base, cls, f"{parent}.{name}")
        tc.want(f"{base}.scale")
    else:
        tc.need(base, cls, base + ".weight")  # ValueError "No .trellis, .weight or .shard_N.weight"


def _rule_none(mod, tc, cls):
    return


RULES = {
    "Linear": _rule_linear,
    "GatedResidual": _rule_gated_residual,
    "RMSNorm": _rule_rmsnorm,
    "GatedRMSNorm": lambda m, t, c: t.need(m.key, c, m.key + ".weight"),
    "Embedding": _rule_embedding,
    "GatedDeltaNet": _rule_gdn,
    "TransformerBlock": _rule_block,
    "BlockSparseMLP": _rule_bsmlp,
    "GatedMLP": _rule_gated_mlp,
    "Attention": _rule_attn,
    "PLELayer": _rule_ple,
    "NGramEmbedding": _rule_ngram,
    "QSAIndexer": _rule_none,
    "ExpandStreams": _rule_none,
    "Qwen4ExpMTPInputLayer": lambda m, t, c: t.need(m.key, c, m.key + ".pre_fc_norm_hidden.weight"),
    "Qwen4ExpMTPStackOut": _rule_none,
}


def site_of(key):
    """Name a GatedResidual site: text_attn / text_mlp / text_mixer / mtp_attn / mtp_mlp / mtp_mixer."""
    if key.startswith("mtp."):
        comp = "mtp"
    else:
        comp = "text"
    if key.endswith("attn_hyper_connection"):
        return f"{comp}_attn"
    if key.endswith("mlp_hyper_connection"):
        return f"{comp}_mlp"
    return f"{comp}_mixer"


def check_modules(modules, idx, tc=None):
    """Apply the rule for every module. modules: objects with .key and class-named types (tests pass fakes)."""
    tc = tc or TensorCheck(idx)
    for mod in modules:
        cls = type(mod).__name__
        tc.modules += 1
        tc._cls(cls)["modules"] += 1
        rule = RULES.get(cls)
        if rule is None:
            tc.unclassified.append((getattr(mod, "key", None), cls))
            continue
        if cls == "GatedResidual":
            rule(mod, tc, cls, site_of(mod.key))
        else:
            rule(mod, tc, cls)
    return tc


def walk_modules(model):
    """Every Module reachable from model.modules (children found through instance attributes)."""
    from exllamav3.modules.module import Module
    seen = {}

    def walk(obj):
        if id(obj) in seen:
            return
        seen[id(obj)] = obj
        for v in list(vars(obj).values()):
            if isinstance(v, Module):
                walk(v)
            elif isinstance(v, (list, tuple)):
                for x in v:
                    if isinstance(x, Module):
                        walk(x)

    for m in model.modules:
        walk(m)
    return [x for x in seen.values() if isinstance(x, Module)]


def _scope_count(keys, prefixes):
    return sum(1 for k in keys if k.startswith(prefixes))


def tensor_key_preflight(model_dir, out_dir):
    """CPU only. Returns (passed, report). Writes out_dir/tensor_keys.json."""
    from exllamav3 import Config, Model
    from exllamav3.modules.hyperconnections import GatedResidual
    wm = json.load(open(os.path.join(model_dir, INDEX_NAME)))["weight_map"]
    shard_names = sorted(set(wm.values()))
    shapes, shard_of = read_shard_headers(model_dir, shard_names)
    header_mismatch = sorted(k for k, s in wm.items() if shard_of.get(k) != s)
    idx = KeyIndex(wm, shapes)
    c = Config.from_directory(model_dir)
    tc = TensorCheck(idx)
    comp_report = {}
    for comp_name, comp in (("text", None), ("mtp", "mtp")):
        model = Model.from_config(c) if comp is None else Model.from_config(c, component=comp)
        mods = walk_modules(model)
        before = (tc.required, len(tc.missing))
        check_modules(mods, idx, tc)
        comp_report[comp_name] = {
            "top_level_modules": len(model.modules), "walked_modules": len(mods),
            "required_keys": tc.required - before[0], "missing": len(tc.missing) - before[1],
            "class_name": type(model).__name__,
        }
    # coverage: index keys no instantiated module claims (informational unless in a scope that loads)
    unclaimed = sorted(k for k in wm if k not in tc.claimed)
    scoped_unclaimed = [k for k in unclaimed if k.startswith(TEXT_SCOPE + MTP_SCOPE)]
    unclaimed_by_prefix = {}
    for k in unclaimed:
        p = ".".join(k.split(".")[:3])
        unclaimed_by_prefix[p] = unclaimed_by_prefix.get(p, 0) + 1
    vision = _scope_count(wm, VISION_SCOPE)
    passed = (not tc.missing and not tc.shape_bad and not tc.unclassified and not header_mismatch
              and tc.gr_sites.get("text_attn") == 40 and tc.gr_sites.get("text_mlp") == 40
              and tc.gr_sites.get("mtp_attn") == 1 and tc.gr_sites.get("mtp_mlp") == 1)
    report = {
        "exllamav3_commit": PINNED_EXL3, "dev_feature_gated_residual_load_proj":
            hasattr(GatedResidual, "_load_proj_weight"),
        "index_keys": len(wm), "shards": len(shard_names), "header_mismatch": len(header_mismatch),
        "components": comp_report,
        "gated_residual_sites_resolved": dict(sorted(tc.gr_sites.items())),
        "gated_residual_proj_resolved": dict(tc.proj),
        "required_keys_checked": tc.required,
        "missing": [list(x) for x in tc.missing[:50]], "missing_count": len(tc.missing),
        "shape_bad": [list(x) for x in tc.shape_bad[:50]], "shape_bad_count": len(tc.shape_bad),
        "unclassified": [list(x) for x in tc.unclassified[:50]], "unclassified_count": len(tc.unclassified),
        "by_class": dict(sorted(tc.by_class.items())),
        "claimed_keys": len(tc.claimed),
        "unclaimed_keys": len(unclaimed),
        "unclaimed_in_text_or_mtp_scope": len(scoped_unclaimed),
        "unclaimed_in_text_or_mtp_scope_sample": scoped_unclaimed[:30],
        "unclaimed_by_prefix": dict(sorted(unclaimed_by_prefix.items())),
        "vision_keys_not_instantiated_by_text_component": vision,
        "passed": bool(passed),
        "verdict": "PASS" if passed else "FAIL",
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, TENSOR_KEYS_JSON), "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    return passed, report



def chat_template_preflight(model_dir, out_dir):
    """CPU-only unmocked hf_chat_template preflight on the real checkpoint (no GPU, no tensor bytes)."""
    import transformers
    from exllamav3 import Config, Tokenizer
    tv = getattr(transformers, "__version__", "missing")
    cfg = Config.from_directory(model_dir)
    tok = Tokenizer.from_config(cfg)
    r_short = tok.hf_chat_template([{"role": "user", "content": SHORT_PROMPT}], add_generation_prompt=True)
    r_tool = tok.hf_chat_template([{"role": "user", "content": TOOL_PROMPT}], add_generation_prompt=True, tools=TOOLS)
    decoded_tool = tok.decode(r_tool)[0]
    ctx_counts = {}
    ctx_ok = True
    max_allowed = CACHE_TOKENS - MAX_NEW_TOKENS
    for target in CTX_TARGETS:
        long_text, long_n = long_prompt(tok, target)
        ctx_counts[f"ctx_{target}"] = int(long_n)
        if long_n < target or long_n > max_allowed:
            ctx_ok = False
    passed = (
        tv == PINNED_TRANSFORMERS
        and int(r_short.shape[-1]) > 0
        and int(r_tool.shape[-1]) > int(r_short.shape[-1])
        and "get_weather" in decoded_tool
        and ctx_ok
    )
    report = {
        "transformers_version": tv,
        "pinned_transformers": PINNED_TRANSFORMERS,
        "short_tokens": int(r_short.shape[-1]),
        "tool_tokens": int(r_tool.shape[-1]),
        "tool_name_in_rendered": "get_weather" in decoded_tool,
        "ctx_tokens": ctx_counts,
        "max_allowed_prompt_tokens": max_allowed,
        "passed": bool(passed),
        "verdict": "PASS" if passed else "FAIL",
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "chat_template.json"), "w") as f:
        json.dump(report, f, indent=1, sort_keys=True)
    return passed, report

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--admit", action="store_true")
    mode.add_argument("--tensor-keys", action="store_true")
    mode.add_argument("--chat-template", action="store_true")
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--run", action="store_true")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--deadline-epoch", type=int, default=0)
    args = ap.parse_args(argv)

    if args.tensor_keys:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        passed, rep = tensor_key_preflight(args.model_dir, args.out)
        print(f"tensor-keys {rep['verdict']}: required {rep['required_keys_checked']} checked, "
              f"missing {rep['missing_count']}, shape_bad {rep['shape_bad_count']}, "
              f"unclassified {rep['unclassified_count']}, header_mismatch {rep['header_mismatch']}, "
              f"gated_residual_proj {rep['gated_residual_proj_resolved']}", flush=True)
        return 0 if passed else 2

    if args.chat_template:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        passed, rep = chat_template_preflight(args.model_dir, args.out)
        print(f"chat-template {rep['verdict']}: transformers {rep['transformers_version']} "
              f"(pin {rep['pinned_transformers']}), short {rep['short_tokens']} tok, "
              f"tool {rep['tool_tokens']} tok (tool_name={rep['tool_name_in_rendered']}), "
              f"ctx {rep['ctx_tokens']}", flush=True)
        return 0 if passed else 2

    if args.admit:
        rec = admit(args.model_dir)
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "admit.json"), "w") as f:  # lib prints to stdout; keep json in a file
            json.dump(rec, f, indent=1, sort_keys=True)
        print("admit ok:", rec["config_class"], rec["model_class"], flush=True)
        return 0
    if args.plan:
        plan = {
            "exllamav3_commit": PINNED_EXL3, "model_repo": MODEL_REPO, "model_revision": MODEL_REV,
            "predecessor": "9d4 HARNESS (master " + PREDECESSOR_EXL3_9D4 + "); 9d6 HARNESS (dev, missing transformers)",
            "cap_gb_requested": CAP_GB, "cap_requested_by_budget": True,
            "cache_size_tokens": CACHE_TOKENS, "cache_quant_bits": CACHE_QUANT_BITS, "mtp": True, "server": None,
            "legs": [{"leg": l, "budget_min": LEG_BUDGET_MIN[l]} for l in all_legs()],
            "expected_card_min": EXPECTED_CARD_MIN, "worst_case_card_min": WORST_CASE_CARD_MIN,
            "note": "budgets are pre-registered estimates, UNVERIFIED until the run",
        }
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "plan.json"), "w") as f:
            json.dump(plan, f, indent=1, sort_keys=True)
        print("plan ok:", EXPECTED_CARD_MIN, "expected card min,", WORST_CASE_CARD_MIN, "worst case", flush=True)
        return 0
    # --run: the deadline is mandatory; the queue item always passes nl_deadline_epoch
    if not args.deadline_epoch:
        ap.error("--run requires --deadline-epoch")
    return run_legs(args, args.deadline_epoch)


if __name__ == "__main__":
    sys.exit(main())
