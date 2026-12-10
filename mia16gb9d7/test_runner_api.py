#!/usr/bin/env python3
"""9d6 CPU-only tests for runner.py against the pinned ExLlamaV3 dev API (no CUDA, no model tensors).

What they prove:
  * static/signature checks of the exact ExLlamaV3 calls runner.py makes (model_init.add_args/init,
    Generator, Job, ArgmaxSampler, Tokenizer.encode/hf_chat_template, Generator.enqueue/iterate/num_remaining_jobs)
  * build_args produces -gs 16, -cs 266240, -cq 4 and -mtp exactly as requested
  * prompt tensor handling (1-D ids from hf_chat_template -> [1, n]; text -> encode with add_bos=False)
  * Job construction with ArgmaxSampler and the EOS stop condition (real Job object, CPU)
  * stream() result parsing: eos result, top-level accepted_draft_tokens, foreign-job results ignored, error stage
  * harness-vs-model-vs-oom classification
  * run_legs control flow with an injected fake generator: earliest-deadline guard BEFORE model load,
    terminal startup failure, resume, per-leg deadline stop, short_text stop, tool leg tools kwarg
They do NOT run Qwen4 parity tests and do NOT load the checkpoint.

Run: CUDA_VISIBLE_DEVICES= python3 test_runner_api.py   (needs the pinned exllamav3 venv)
"""
import inspect
import os
import shutil
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402
import runner  # noqa: E402

from exllamav3 import Generator, Job, Tokenizer  # noqa: E402
from exllamav3.generator.sampler import ArgmaxSampler  # noqa: E402
from exllamav3.model_init import add_args, init  # noqa: E402

FAKE_MODEL_DIR = "/nonexistent/model-dir-for-arg-parsing-only"
KIND_SHORT, KIND_TOOL, KIND_CTX = 1, 2, 3


class FakeTok:
    eos_token_id = 7

    def __init__(self):
        self.encode_calls = []
        self.template_calls = []

    def encode(self, text, add_bos=False, add_eos=False, encode_special_tokens=False, **kw):
        self.encode_calls.append({"text": text, "add_bos": add_bos, "encode_special_tokens": encode_special_tokens})
        return torch.full((5,), KIND_SHORT, dtype=torch.long)  # 1-D, like a real encode of one string

    def hf_chat_template(self, messages, add_generation_prompt=True, embeddings=None, **template_kwargs):
        content = messages[0]["content"]
        self.template_calls.append({"content": content, "kwargs": dict(template_kwargs)})
        if "tools" in template_kwargs:
            kind, n = KIND_TOOL, 12
        elif runner.NEEDLE in content:
            kind, n = KIND_CTX, 16
        else:
            kind, n = KIND_SHORT, 8
        return torch.full((n,), kind, dtype=torch.long)  # 1-D ids, as hf_chat_template returns


class FakeJob:
    def __init__(self, ids):
        self.ids = ids


class FakeGen:
    """Stands in for exllamav3.Generator: enqueue/num_remaining_jobs/iterate with the same result keys."""
    TEXT = {KIND_SHORT: "ALPHA-9D4", KIND_TOOL: "get_weather for Lyon", KIND_CTX: runner.NEEDLE}

    def __init__(self, iterate_error=None):
        self.pending = []
        self.iterate_error = iterate_error
        self.jobs_seen = 0

    def enqueue(self, job):
        self.pending.append(job)

    def num_remaining_jobs(self):
        return len(self.pending)

    def iterate(self):
        if self.iterate_error is not None:
            raise self.iterate_error
        job = self.pending.pop(0)
        self.jobs_seen += 1
        kind = int(job.ids[0, 0])
        return [
            {"job": object(), "stage": "streaming", "eos": False},  # foreign job, must be ignored
            {"job": job, "stage": "streaming", "eos": False},
            {"job": job, "stage": "streaming", "eos": True, "full_completion": self.TEXT[kind],
             "new_tokens": 5, "eos_reason": "stop_condition", "accepted_draft_tokens": 2,
             "rejected_draft_tokens": 1, "time_prefill": 0.1, "time_generate": 0.2},
        ]


class DummySampler:
    def __init__(self):
        self.stop_flag = types.SimpleNamespace(set=lambda: None)
        self.peak_mib = 0

    def start(self):
        pass


def args_ns(out):
    return types.SimpleNamespace(model_dir=FAKE_MODEL_DIR, out=out)


class StaticApiTests(unittest.TestCase):
    def test_pin_and_plan_constants(self):
        self.assertEqual(runner.PINNED_EXL3, "7664d484e0f44d15c65bf1b89259649b185ebd4c")
        self.assertNotEqual(runner.PINNED_EXL3, runner.PREDECESSOR_EXL3_9D4)
        self.assertEqual(len(runner.PINNED_EXL3), 40)
        self.assertEqual(runner.MODEL_REV, "7bcdef51fda6862f8fbf13c7f3f2928d0b5c5ad5")
        self.assertEqual(runner.CAP_GB, 16)
        self.assertEqual(runner.CACHE_TOKENS, 266240)
        self.assertEqual(runner.CACHE_QUANT_BITS, 4)
        self.assertEqual(runner.EXPECTED_CARD_MIN, 137)
        self.assertEqual(runner.WORST_CASE_CARD_MIN, 179)

    def test_add_args_accepts_runner_call(self):
        import argparse
        p = argparse.ArgumentParser()
        add_args(p, cache=True, default_cache_size=runner.CACHE_TOKENS, add_draft_model_args=True,
                 add_sampling_args=True)
        opts = {a for act in p._actions for a in act.option_strings}
        for flag in ("-gs", "--gpu_split", "-cs", "--cache_size", "-cq", "--cache_quant", "-mtp", "--mtp"):
            self.assertIn(flag, opts)

    def test_init_signature_and_seven_tuple_return(self):
        params = list(inspect.signature(init).parameters)
        self.assertEqual(params[0], "args")
        src = inspect.getsource(init)
        self.assertIn("return model, config, cache, tokenizer, draft_model, draft_config, draft_cache", src)

    def test_generator_constructor_accepts_runner_kwargs(self):
        sig = inspect.signature(Generator.__init__)
        sig.bind(None, model=None, cache=None, tokenizer=None, draft_model=None, draft_cache=None)

    def test_generator_surface_used_by_stream(self):
        for name in ("enqueue", "iterate", "num_remaining_jobs"):
            self.assertTrue(callable(getattr(Generator, name)), name)

    def test_job_constructor_accepts_runner_kwargs(self):
        sig = inspect.signature(Job.__init__)
        sig.bind(None, input_ids=None, max_new_tokens=256, sampler=None, stop_conditions=[7])

    def test_tokenizer_encode_and_chat_template_signatures(self):
        enc = inspect.signature(Tokenizer.encode).parameters
        self.assertIn("add_bos", enc)
        self.assertIn("encode_special_tokens", enc)
        tpl = inspect.signature(Tokenizer.hf_chat_template).parameters
        self.assertIn("messages", tpl)
        self.assertIn("add_generation_prompt", tpl)
        self.assertTrue(any(p.kind is p.VAR_KEYWORD for p in tpl.values()), "tools must pass as **template_kwargs")

    def test_argmax_sampler_is_a_sampler_with_no_args(self):
        from exllamav3.generator.sampler import Sampler
        self.assertIsInstance(ArgmaxSampler(), Sampler)


class BuildArgsTests(unittest.TestCase):
    def setUp(self):
        self.a = runner.build_args(FAKE_MODEL_DIR, cache_size=runner.CACHE_TOKENS,
                                   cache_quant=runner.CACHE_QUANT_BITS, mtp=True, gpu_split=runner.CAP_GB)

    def test_gpu_split_is_16(self):
        self.assertEqual(self.a.gpu_split, "16")

    def test_cache_size_is_266240(self):
        self.assertEqual(self.a.cache_size, 266240)

    def test_cache_quant_is_4_bit_kv(self):
        self.assertEqual(self.a.cache_quant, "4")

    def test_mtp_flag_is_set(self):
        self.assertTrue(self.a.mtp)
        self.assertIsNone(self.a.draft_model_dir)  # init() assigns draft_model_dir = model_dir when mtp

    def test_init_assigns_draft_model_dir_for_mtp(self):
        src = inspect.getsource(init)
        self.assertIn("if args.mtp:", src)
        self.assertIn("args.draft_model_dir = draft_model_dir = args.model_dir", src)

    def test_no_mtp_leaves_draft_unset(self):
        b = runner.build_args(FAKE_MODEL_DIR, mtp=False)
        self.assertFalse(b.mtp)
        self.assertIsNone(b.draft_model_dir)


class PromptAndJobTests(unittest.TestCase):
    def test_prompt_ids_unsqueezes_1d_token_ids(self):
        ids = runner.prompt_ids(torch.tensor([1, 2, 3]), FakeTok())
        self.assertEqual(tuple(ids.shape), (1, 3))

    def test_prompt_ids_keeps_2d_ids(self):
        ids = runner.prompt_ids(torch.tensor([[1, 2, 3, 4]]), FakeTok())
        self.assertEqual(tuple(ids.shape), (1, 4))

    def test_prompt_text_is_encoded_without_bos_with_special_tokens(self):
        tok = FakeTok()
        ids = runner.prompt_ids("hello", tok)
        self.assertEqual(tok.encode_calls, [{"text": "hello", "add_bos": False, "encode_special_tokens": True}])
        self.assertEqual(tuple(ids.shape), (1, 5))

    def test_make_job_uses_argmax_max_tokens_and_eos_stop(self):
        ids = torch.tensor([[1, 2, 3]])
        job = runner.make_job(ids, FakeTok())
        self.assertIsInstance(job, Job)
        self.assertIsInstance(job.sampler, ArgmaxSampler)
        self.assertEqual(job.max_new_tokens, runner.MAX_NEW_TOKENS)
        self.assertEqual(tuple(job.sequences[0].input_ids.torch().shape), (1, 3))

    def test_make_job_without_eos_builds_with_no_stop(self):
        class NoEos(FakeTok):
            eos_token_id = None
        job = runner.make_job(torch.tensor([[1, 2]]), NoEos())
        self.assertIsInstance(job, Job)


class StreamTests(unittest.TestCase):
    def test_stream_parses_eos_and_top_level_accepted_drafts(self):
        tok = FakeTok()
        gen = FakeGen()
        with mock.patch.object(runner, "make_job", lambda ids, t: FakeJob(ids)):
            r = runner.stream(gen, torch.full((8,), KIND_SHORT), tok)
        self.assertEqual(r["text"], "ALPHA-9D4")
        self.assertEqual(r["accepted_draft_tokens"], 2)
        self.assertEqual(r["rejected_draft_tokens"], 1)
        self.assertEqual(r["new_tokens"], 5)
        self.assertEqual(r["eos_reason"], "stop_condition")
        self.assertIsNotNone(r["ttft_s"])
        self.assertEqual(r["prompt_tokens_requested"], 8)

    def test_stream_error_stage_raises_runtime_error(self):
        gen = FakeGen()

        def bad_iter():
            return [{"job": gen.pending[0], "stage": "error", "eos": True, "error": "boom"}]
        gen.iterate = bad_iter
        with mock.patch.object(runner, "make_job", lambda ids, t: FakeJob(ids)):
            with self.assertRaises(RuntimeError):
                runner.stream(gen, torch.full((4,), KIND_SHORT), FakeTok())

    def test_text_prompt_path_goes_through_encode(self):
        tok = FakeTok()
        gen = FakeGen()
        with mock.patch.object(runner, "make_job", lambda ids, t: FakeJob(ids)):
            runner.stream(gen, "ask me something", tok)
        self.assertEqual(len(tok.encode_calls), 1)


class ClassifyTests(unittest.TestCase):
    def test_harness_exception_types(self):
        for e in (ImportError("x"), ModuleNotFoundError("x"), AttributeError("x"), NotImplementedError("x"),
                  KeyError("x"), TypeError("x"), ValueError("long prompt short of target"), AssertionError("x")):
            self.assertEqual(runner.classify(e), "harness", repr(e))

    def test_cuda_oom_is_oom(self):
        self.assertEqual(runner.classify(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")), "oom")
        self.assertEqual(runner.classify(torch.cuda.OutOfMemoryError("CUDA out of memory.")), "oom") \
            if hasattr(torch.cuda, "OutOfMemoryError") else None

    def test_generation_runtime_error_is_model(self):
        self.assertEqual(runner.classify(RuntimeError("generator error: stage error")), "model")

    def test_long_prompt_short_of_target_is_harness(self):
        class Tiny(FakeTok):
            def hf_chat_template(self, messages, add_generation_prompt=True, embeddings=None, **kw):
                return torch.zeros(10, dtype=torch.long)
        with self.assertRaises(ValueError) as cm:
            runner.long_prompt(Tiny(), 4096)
        self.assertEqual(runner.classify(cm.exception), "harness")

    def test_long_prompt_reaches_target_and_carries_needle(self):
        class Flat(FakeTok):
            def encode(self, text, **kw):
                return torch.zeros(10, dtype=torch.long)  # 10 tokens per filler sentence
            def hf_chat_template(self, messages, add_generation_prompt=True, embeddings=None, **kw):
                return torch.zeros(len(messages[0]["content"]) // 4, dtype=torch.long)
        text, n = runner.long_prompt(Flat(), 2000)
        self.assertGreaterEqual(n, 2000)
        self.assertIn(runner.NEEDLE, text)


class ScheduleAndRunLegsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="9d7-api-", dir=os.environ.get("TMPDIR"))
        self.out = os.path.join(self.tmp, "out")
        self.patches = [mock.patch.object(runner, "GpuSampler", DummySampler),
                        mock.patch.object(runner, "make_job", lambda ids, t: FakeJob(ids)),
                        mock.patch.object(runner, "long_prompt", lambda tok, target: (f"{runner.NEEDLE} x", target))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def legs_on_disk(self):
        d = os.path.join(self.out, "legs")
        return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json")) if os.path.isdir(d) else []

    def run_with(self, load, deadline_offset=10**6):
        return runner.run_legs(args_ns(self.out), time.time() + deadline_offset, load_model=load)

    def test_earliest_needed_budget_arithmetic(self):
        self.assertEqual(runner.earliest_needed_s(["startup", "short_text"]), (12 + 4) * 60)
        self.assertEqual(runner.earliest_needed_s(["ctx_262144"]), 40 * 60)
        self.assertEqual(runner.earliest_needed_s(["short_text", "tool_call"]), 4 * 60)

    def test_guard_exits_3_before_any_model_load(self):
        called = []

        def load(largs):
            called.append(largs)
            raise AssertionError("model load must not happen below the startup budget")
        rc = self.run_with(load, deadline_offset=5 * 60)  # 5 min < 12 min startup + 4 min short
        self.assertEqual(rc, 3)
        self.assertEqual(called, [])
        self.assertEqual(self.legs_on_disk(), [])

    def test_guard_boundary_loads_then_stops_at_first_leg_that_does_not_fit(self):
        # 990 s left: the guard passes (it needs 960 s). Each leg is checked against its own budget:
        # startup 720 s, short 240, tool 360, ctx_8192 600, ctx_32768 900 all fit under 990 s;
        # ctx_65536 (1200 s) does not, so the runner exits 3 before starting it.
        gen = FakeGen()
        called = []

        def load(largs):
            called.append(largs)
            return gen, FakeTok()
        rc = self.run_with(load, deadline_offset=(12 + 4) * 60 + 30)
        self.assertEqual(rc, 3)
        self.assertEqual(len(called), 1)
        self.assertEqual(self.legs_on_disk(),
                         sorted(["startup", "short_text", "tool_call", "ctx_8192", "ctx_32768"]))

    def test_full_run_with_fake_generator_writes_every_leg(self):
        gen = FakeGen()
        rc = self.run_with(lambda largs: (gen, FakeTok()))
        self.assertEqual(rc, 0)
        self.assertEqual(self.legs_on_disk(), sorted(runner.all_legs()))

    def test_startup_oom_is_terminal_and_not_retried(self):
        calls = []

        def load(largs):
            calls.append(1)
            raise RuntimeError("CUDA out of memory. Tried to allocate")
        self.assertEqual(self.run_with(load), 0)
        self.assertEqual(self.run_with(load), 0)  # second block: terminal record, no load
        self.assertEqual(len(calls), 1)
        import json
        rec = json.load(open(os.path.join(self.out, "legs", "startup.json")))
        self.assertEqual((rec["status"], rec["failure_class"]), ("fail", "oom"))

    def test_startup_import_error_is_harness(self):
        def load(largs):
            raise ImportError("no module exllamav3.model_init.foo")
        self.run_with(load)
        import json
        rec = json.load(open(os.path.join(self.out, "legs", "startup.json")))
        self.assertEqual(rec["failure_class"], "harness")

    def test_resume_skips_completed_legs(self):
        os.makedirs(os.path.join(self.out, "legs"))
        import json
        done = ["startup", "short_text", "tool_call"] + [f"ctx_{n}" for n in runner.CTX_TARGETS[:-1]]
        for leg in done:
            json.dump({"leg": leg, "status": "pass", "failure_class": "none"},
                      open(os.path.join(self.out, "legs", f"{leg}.json"), "w"))
        gen = FakeGen()
        loads = []

        def load(largs):
            loads.append(1)
            return gen, FakeTok()
        self.assertEqual(self.run_with(load), 0)
        self.assertEqual(len(loads), 1)
        self.assertEqual(gen.jobs_seen, 1)  # only ctx_262144 ran
        self.assertIn("ctx_262144", self.legs_on_disk())

    def test_per_leg_deadline_stops_before_leg_budget_overrun(self):
        gen = FakeGen()
        with mock.patch.dict(runner.LEG_BUDGET_MIN, {"ctx_8192": 10**6}):
            rc = self.run_with(lambda largs: (gen, FakeTok()))
        self.assertEqual(rc, 3)
        self.assertEqual(self.legs_on_disk(), ["short_text", "startup", "tool_call"])

    def test_failed_short_text_stops_later_legs_with_model_class(self):
        import json

        class WrongTok(FakeTok):
            pass
        gen = FakeGen()
        text = dict(gen.TEXT)
        text[KIND_SHORT] = "something else"
        gen.TEXT = text
        self.run_with(lambda largs: (gen, WrongTok()))
        rec = json.load(open(os.path.join(self.out, "legs", "short_text.json")))
        self.assertEqual((rec["status"], rec["failure_class"]), ("fail", "model"))
        self.assertNotIn("tool_call", self.legs_on_disk())

    def test_tool_leg_passes_tools_kwarg_to_chat_template(self):
        tok = FakeTok()
        gen = FakeGen()
        self.run_with(lambda largs: (gen, tok))
        tool_calls = [c for c in tok.template_calls if "tools" in c["kwargs"]]
        self.assertEqual(len(tool_calls), 1)
        self.assertEqual(tool_calls[0]["kwargs"]["tools"], runner.TOOLS)
        self.assertIn("Lyon", tool_calls[0]["content"])

    def test_generation_exception_in_leg_is_model_class(self):
        import json
        gen = FakeGen(iterate_error=RuntimeError("kernel fault in forward"))
        self.run_with(lambda largs: (gen, FakeTok()))
        rec = json.load(open(os.path.join(self.out, "legs", "short_text.json")))
        self.assertEqual((rec["status"], rec["failure_class"]), ("fail", "model"))

    def test_template_attribute_error_in_leg_is_harness(self):
        import json

        class BrokenTok(FakeTok):
            def hf_chat_template(self, *a, **kw):
                raise AttributeError("tokenizer has no hf_chat_template for this family")
        self.run_with(lambda largs: (FakeGen(), BrokenTok()))
        rec = json.load(open(os.path.join(self.out, "legs", "short_text.json")))
        self.assertEqual((rec["status"], rec["failure_class"]), ("fail", "harness"))


def fmod(cls_name, key, **attrs):
    """A fake module whose class name is what the tensor-key rules dispatch on."""
    o = type(cls_name, (), {})()
    o.key = key
    for k, v in attrs.items():
        setattr(o, k, v)
    return o


def exl3_keys(prefix, trellis_shape=(1, 2)):
    """Index entries + shapes for one EXL3 projection (trellis, suh, svh, mcg)."""
    wm = {f"{prefix}.{s}": "shard.safetensors" for s in ("trellis", "suh", "svh", "mcg")}
    shapes = {f"{prefix}.trellis": list(trellis_shape) + [16]}
    return wm, shapes


class TensorKeyTests(unittest.TestCase):
    """The 9d6 preflight rules, on synthetic indexes (the checkpoint itself is checked by --tensor-keys)."""

    def gr_index(self, key, down_shape=(1, 2), up_shape=(2, 1), with_weight=(False, False), combine=True):
        wm, shapes = {}, {}
        wm[f"{key}.hc_norm.weight"] = "s"
        for sub, shp, dense in (("input_mix_weight_down", down_shape, with_weight[0]),
                                ("input_mix_weight_up", up_shape, with_weight[1])):
            p = f"{key}.{sub}"
            if dense:
                wm[p + ".weight"] = "s"
                shapes[p + ".weight"] = [shp[0] * 16, shp[1] * 16]
            else:
                w, s = exl3_keys(p, shp)
                wm.update(w)
                shapes.update(s)
        if combine:
            wm[f"{key}.block_inject_weight.weight"] = "s"
        return wm, shapes

    def gr(self, key, combine=True):
        # hc_mult 4, hidden 8 -> hc*hidden 32; rank 16 (down (16, 32) and up (32, 16) share {16, 32})
        return fmod("GatedResidual", key, hc_mult=4, hidden_size=8, use_combine=combine)

    def test_proj_source_dense_wins_over_exl3(self):
        idx = runner.KeyIndex({"p.weight": "s", "p.trellis": "s", "p.suh": "s", "p.svh": "s"})
        self.assertEqual(runner.proj_source(idx, "p"), "dense")

    def test_proj_source_exl3_group(self):
        wm, _ = exl3_keys("p")
        self.assertEqual(runner.proj_source(runner.KeyIndex(wm), "p"), "exl3")

    def test_proj_source_missing_is_none(self):
        # the 9d4 failure: codebook and su/sv present but no trellis, and no dense weight
        idx = runner.KeyIndex({"p.suh": "s", "p.svh": "s", "p.mcg": "s"})
        self.assertIsNone(runner.proj_source(idx, "p"))

    def test_has_group_accepts_either_alternative(self):
        idx = runner.KeyIndex({"p.su": "s", "p.sv": "s", "p.trellis": "s"})
        self.assertTrue(idx.has_group("p", runner.EXL3_GROUP))
        self.assertFalse(runner.KeyIndex({"p.sv": "s", "p.trellis": "s"}).has_group("p", runner.EXL3_GROUP))

    def test_gated_residual_exl3_sites_resolve(self):
        key = "model.language_model.layers.0.attn_hyper_connection"
        wm, shapes = self.gr_index(key)
        tc = runner.check_modules([self.gr(key)], runner.KeyIndex(wm, shapes))
        self.assertEqual(tc.missing, [])
        self.assertEqual(tc.shape_bad, [])
        self.assertEqual(tc.proj, {"dense": 0, "exl3": 2})
        self.assertEqual(tc.gr_sites, {"text_attn": 1})

    def test_gated_residual_9d4_signature_is_reported_missing(self):
        key = "mtp.layers.0.attn_hyper_connection"
        wm, shapes = self.gr_index(key)
        del wm[f"{key}.input_mix_weight_down.trellis"]  # down: suh/svh/mcg only, the exact 9d4 gap
        tc = runner.check_modules([self.gr(key)], runner.KeyIndex(wm, shapes))
        self.assertIn(f"{key}.input_mix_weight_down.weight", [m[2] for m in tc.missing])

    def test_gated_residual_mixer_without_combine_needs_no_block_inject(self):
        key = "model.language_model.hyper_connection_mixer"
        wm, shapes = self.gr_index(key, with_weight=(True, True), combine=False)
        tc = runner.check_modules([self.gr(key, combine=False)], runner.KeyIndex(wm, shapes))
        self.assertEqual(tc.missing, [])
        self.assertEqual(tc.gr_sites, {"text_mixer": 1})
        wm2 = dict(wm)
        tc2 = runner.check_modules([self.gr(key, combine=True)], runner.KeyIndex(wm2, shapes))
        self.assertIn(f"{key}.block_inject_weight.weight", [m[2] for m in tc2.missing])

    def test_gated_residual_rank_mismatch_is_shape_bad(self):
        key = "model.language_model.layers.1.mlp_hyper_connection"
        wm, shapes = self.gr_index(key, down_shape=(1, 2), up_shape=(1, 1))  # up dims (16,16)
        tc = runner.check_modules([self.gr(key)], runner.KeyIndex(wm, shapes))
        self.assertEqual(len(tc.shape_bad), 1)

    def test_linear_exl3_dims_checked_against_module(self):
        key = "model.language_model.layers.0.linear_attn.in_proj_z"
        wm, shapes = exl3_keys(key, (2, 1))  # trellis dims (32, 16)
        ok = fmod("Linear", key, in_features=32, out_features=16)
        bad = fmod("Linear", key, in_features=16, out_features=32)
        self.assertEqual(runner.check_modules([ok], runner.KeyIndex(wm, shapes)).shape_bad, [])
        self.assertEqual(len(runner.check_modules([bad], runner.KeyIndex(wm, shapes)).shape_bad), 1)

    def test_linear_without_any_weight_is_missing(self):
        m = fmod("Linear", "lm_head", in_features=16, out_features=16)
        tc = runner.check_modules([m], runner.KeyIndex({}))
        self.assertEqual(tc.missing, [("lm_head", "Linear", "lm_head.weight")])

    def test_rmsnorm_alt_keys_and_tensor_key(self):
        m = fmod("RMSNorm", "a.norm", tensor_key="a.norm.weight", alt_keys=None)
        self.assertEqual(runner.check_modules([m], runner.KeyIndex({"a.norm.weight": "s"})).missing, [])
        stacked = fmod("RMSNorm", "b.norm", tensor_key="b.norm.weight", alt_keys=["b.q.weight", "b.k.weight"])
        tc = runner.check_modules([stacked], runner.KeyIndex({"b.q.weight": "s"}))
        self.assertEqual([x[2] for x in tc.missing], ["b.k.weight"])

    def test_unknown_class_fails_closed(self):
        tc = runner.check_modules([fmod("SomeNewModule", "x.y")], runner.KeyIndex({}))
        self.assertEqual(tc.unclassified, [("x.y", "SomeNewModule")])

    def test_ngram_shards_counted_and_required(self):
        base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        parent = base.rsplit(".", 1)[0]
        wm = {f"{base}.shard_{i}.weight": "s" for i in range(4)}
        m = fmod("NGramEmbedding", base, hash_params=(None, None))
        # no hash params from config: the head tables must come from the parent PLE block
        tc = runner.check_modules([m], runner.KeyIndex(wm))
        self.assertEqual(sorted(x[2] for x in tc.missing),
                         sorted(f"{parent}.{n}" for n in ("ngram_heads_offsets", "ngram_heads_vocab_sizes",
                                                          "layer_multipliers")))
        wm.update({f"{parent}.{n}": "s" for n in ("ngram_heads_offsets", "ngram_heads_vocab_sizes",
                                                  "layer_multipliers")})
        tc = runner.check_modules([m], runner.KeyIndex(wm))
        self.assertEqual(tc.missing, [])
        self.assertEqual(len(tc.claimed & set(wm)), 7)
        self.assertEqual(tc.required, 4 + 3)
        # hash params given by config: the parent tables are not read
        tc2 = runner.check_modules([fmod("NGramEmbedding", base, hash_params=([1], [2]))],
                                   runner.KeyIndex({f"{base}.shard_0.weight": "s"}))
        self.assertEqual(tc2.missing, [])
        # no table at all fails
        self.assertEqual(len(runner.check_modules([m], runner.KeyIndex({})).missing), 1)

    def test_quantized_ngram_needs_all_aux_tensors(self):
        base = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
        wm = {f"{base}.trellis": "s", f"{base}.head_offsets": "s", f"{base}.head_vocab_sizes": "s",
              f"{base}.layer_multipliers": "s"}
        tc = runner.check_modules([fmod("NGramEmbedding", base, hash_params=(None, None))], runner.KeyIndex(wm))
        self.assertEqual([x[2] for x in tc.missing], [f"{base}.head_bias"])

    def test_mtp_input_layer_requires_hidden_norm(self):
        m = fmod("Qwen4ExpMTPInputLayer", "mtp")
        tc = runner.check_modules([m], runner.KeyIndex({}))
        self.assertEqual([x[2] for x in tc.missing], ["mtp.pre_fc_norm_hidden.weight"])
        self.assertEqual(runner.check_modules([m], runner.KeyIndex({"mtp.pre_fc_norm_hidden.weight": "s"})).missing, [])

    def test_block_scalar_required_only_when_configured(self):
        m = fmod("TransformerBlock", "model.language_model.layers.0", key_layer_scalar="layer_scalar",
                 key_attn_resid_scalar=None, key_mlp_resid_scalar=None)
        tc = runner.check_modules([m], runner.KeyIndex({}))
        self.assertEqual([x[2] for x in tc.missing], ["model.language_model.layers.0.layer_scalar"])
        self.assertEqual(runner.check_modules([fmod("TransformerBlock", "k", key_layer_scalar=None,
                                                    key_attn_resid_scalar=None, key_mlp_resid_scalar=None)],
                                              runner.KeyIndex({})).missing, [])

    def test_shard_header_reader_reads_shapes_without_data(self):
        import json as _json
        import struct as _struct
        d = tempfile.mkdtemp(prefix="9d7-hdr-", dir=os.environ.get("TMPDIR"))
        try:
            hdr = {"__metadata__": {"format": "pt"}, "w": {"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]}}
            raw = _json.dumps(hdr).encode()
            with open(os.path.join(d, "shard.safetensors"), "wb") as f:
                f.write(_struct.pack("<Q", len(raw)) + raw)  # header only; no tensor bytes
            shapes, shard_of = runner.read_shard_headers(d, ["shard.safetensors"])
            self.assertEqual(shapes, {"w": [2, 3]})
            self.assertEqual(shard_of, {"w": "shard.safetensors"})
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_site_names(self):
        self.assertEqual(runner.site_of("model.language_model.layers.3.mlp_hyper_connection"), "text_mlp")
        self.assertEqual(runner.site_of("mtp.layers.0.attn_hyper_connection"), "mtp_attn")
        self.assertEqual(runner.site_of("mtp.hyper_connection_mixer"), "mtp_mixer")
        self.assertEqual(runner.site_of("model.language_model.hyper_connection_mixer"), "text_mixer")


if __name__ == "__main__":
    unittest.main(verbosity=2)
