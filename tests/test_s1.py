"""S1 tooling: the stage-A rule (s1_lists.py), the run_parallel.sh config (s1_config.py) through the
real planner, and s_study.sh end to end on a fake 4-GPU box (fake nvidia-smi / sudo / /sys, the stub
benchmark from tests/fixtures, the real run_parallel.sh + parallel_plan.py). No GPU, no torch needed
except s_study.sh's thread check, which runs the venv's CPU torch.

    .venv/bin/python -m unittest tests/test_s1.py -v
"""
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import memory_limits as ml  # noqa: E402
import s1_lists  # noqa: E402

STUB = ROOT / "tests" / "fixtures" / "stub_benchmark.py"
DIRS = {"vicuna_13b": ("vicuna-13b-v1.5", "llama"), "llama_13b": ("llama-2-13b-hf", "llama"),
        "qwen_14b": ("Qwen2.5-14B", "qwen2"), "mistral_24b": ("Mistral-Small-24B-Base-2501", "mistral")}
ALL_PAIRS = [p for pairs in s1_lists.GROUPS.values() for p in pairs]


class Rule(unittest.TestCase):
    def test_centres(self):
        self.assertEqual([s1_lists.centre(n, 40) for n in (2, 4, 8, 16, 32)],
                         [[29, 8, 2, 1], [25, 11, 3, 1], [21, 11, 5, 3], [20, 11, 5, 4], [20, 11, 5, 4]])
        self.assertEqual([s1_lists.centre(n, 48) for n in (2, 4, 8, 16, 32)],
                         [[35, 9, 3, 1], [30, 14, 3, 1], [26, 13, 6, 3], [24, 14, 6, 4], [24, 14, 6, 4]])

    def test_shapes(self):
        c = s1_lists.centre(2, 40)
        ridge = s1_lists.candidates(2, 40, 4)
        self.assertEqual(sorted({s[0] for s in ridge}), [25, 27, 29, 31, 33])  # step 2
        self.assertEqual({s[3] for s in ridge}, {c[3]})
        self.assertEqual({s[2] for s in ridge}, {c[2] - 1, c[2], c[2] + 1})
        c = s1_lists.centre(8, 40)
        box = s1_lists.candidates(8, 40, 2)
        self.assertEqual(sorted({s[0] for s in box}), list(range(c[0] - 2, c[0] + 3)))  # step 1
        self.assertEqual(sorted({s[1] for s in box}), [c[1] - 1, c[1], c[1] + 1])
        self.assertEqual({s[3] for s in box}, {c[3]})
        self.assertEqual(len(box), 15)

    def test_lists(self):
        counts = {}
        for model in s1_lists.LANES:
            lists = s1_lists.stage_a(model)
            L = ml.REFERENCE_SHAPES[model]["L"]
            mm = ml.MemoryModel(ml.REFERENCE_SHAPES[model])
            self.assertEqual(list(lists), ALL_PAIRS)  # every pair, 2-4 microbatches first
            for pair, splits in lists.items():
                self.assertTrue(splits, (model, pair))
                self.assertEqual(len({tuple(s) for s in splits}), len(splits))
                for s in splits:
                    self.assertEqual(sum(s), L)
                    self.assertTrue(min(s) >= 1, s)
                    self.assertEqual(mm.oom_ranks(s, *pair, s1_lists.SLICE_GB), [], (model, pair, s))
            counts[model] = sum(len(v) for v in lists.values())
        # The same rule and width for every model; counts differ only by memory and Qwen's 48 layers.
        self.assertEqual(counts, {"vicuna_13b": 188, "llama_13b": 188, "qwen_14b": 206, "mistral_24b": 200})
        self.assertEqual(s1_lists.stage_a("vicuna_13b"), s1_lists.stage_a("llama_13b"))
        cands = {tuple(s) for s in s1_lists.candidates(4, 40, s1_lists.WIDTH[4])}
        for model in ("vicuna_13b", "mistral_24b"):
            self.assertLessEqual({tuple(s) for s in s1_lists.stage_a(model)[(8, 2)]}, cands)

    def test_balance(self):
        lists = {m: {p: [[1, 1, 1, 1]] for p in ALL_PAIRS} for m in s1_lists.LANES}
        hours = {(m, p): {"vicuna_13b": 1, "llama_13b": 1, "qwen_14b": 1.5, "mistral_24b": 2}[m]
                 for m in s1_lists.LANES for p in ALL_PAIRS}
        lanes = s1_lists.balance(lists, hours)
        self.assertEqual(sorted(j for lane in lanes for j in lane), sorted(hours))  # each job once
        for gpu, lane in enumerate(lanes):
            home = [j for j in lane if j[0] == s1_lists.LANES[gpu]]
            self.assertEqual(lane[:len(home)], home)  # home pairs first, in run order
            self.assertTrue(all(m in ("qwen_14b", "mistral_24b") for m, _ in lane[len(home):]), lane)
        loads = [sum(hours[j] for j in lane) for lane in lanes]
        self.assertLess(max(loads), 14 * 2)
        self.assertLessEqual(max(loads) - min(loads), 2)

    def test_committed_module_is_current(self):
        import s1_stageA_split_order as mod
        self.assertEqual(mod.LANES, s1_lists.LANES)
        self.assertEqual(mod.ALL, {m: s1_lists.stage_a(m) for m in s1_lists.LANES})
        jobs = [j for lane in mod.LANE_JOBS for j in lane]
        self.assertEqual(sorted(jobs), sorted((m, p) for m in mod.LANES for p in mod.ALL[m]))
        for gpu, lane in enumerate(mod.LANE_JOBS):
            self.assertEqual(lane[0][0], mod.LANES[gpu])


def fake_box(root: Path, profiles=("3g.40gb", "2g.20gb", "1g.10gb", "1g.10gb"), card="A100-SXM4-80GB"):
    """Model dirs for the 4 S models + an nvidia-smi -L fixture with 4 GPUs."""
    for key, (name, mt) in DIRS.items():
        a = ml.REFERENCE_SHAPES[key]
        d = root / "models" / name
        d.mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({
            "model_type": mt, "num_hidden_layers": a["L"], "hidden_size": a["H"], "intermediate_size": a["I"],
            "num_attention_heads": a["heads"], "num_key_value_heads": a["kv"], "vocab_size": a["V"]}))
        names = ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"]
        names += [f"model.layers.{i}.mlp.up_proj.weight" for i in range(a["L"])]
        hdr = json.dumps({n: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for n in names}).encode()
        (d / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0\0")
    lines = []
    for g in range(4):
        lines.append(f"GPU {g}: NVIDIA {card} (UUID: GPU-{uuid.UUID(int=g)})")
        for dev, prof in enumerate(profiles):
            lines.append(f"  MIG {prof:<11s} Device  {dev}: (UUID: MIG-{uuid.UUID(int=1000 + g * 10 + dev)})")
    (root / "smi_l.txt").write_text("\n".join(lines) + "\n")
    (root / "smi_query.txt").write_text("\n".join(f"{g}, 00000000:{0x10 + g:02X}:00.0" for g in range(4)) + "\n")


def plan_env(root: Path, **extra):
    e = dict(os.environ, MIG_PARALLEL_SMI_L=str(root / "smi_l.txt"), MIG_PARALLEL_SMI_QUERY=str(root / "smi_query.txt"),
             S1_MODEL_ROOT=str(root / "models"), MIG_PARALLEL_RUNS_DIR=str(root / "runs"), PYTHONPATH=str(ROOT))
    e.update(extra)
    return e


class Config(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        fake_box(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def planner(self, *args, **env):
        return subprocess.run([sys.executable, str(ROOT / "parallel_plan.py"), *args, "-c", str(ROOT / "s1_config.py")],
                              env=plan_env(self.tmp, **env), capture_output=True, text=True, timeout=120)

    def jobs(self, run_dir):
        return [json.loads(p.read_text()) for p in sorted(Path(run_dir).glob("gpu*/*/job.json"))]

    def test_stage_a_plan(self):
        p = self.planner("plan")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        jobs = self.jobs(p.stdout.strip().splitlines()[-1])
        self.assertEqual(len(jobs), 56)
        self.assertEqual(sum(len(j["splits"]) for j in jobs), 782)
        import s1_stageA_split_order as mod
        lane_of = {(m, tuple(p)): g for g, lane in enumerate(mod.LANE_JOBS) for m, p in lane}
        for j in jobs:
            gpu = j["gpu_index"]
            self.assertEqual(lane_of[(j["model_key"], tuple(j["batch_mb_pairs"][0]))], gpu)
            self.assertEqual(len(j["batch_mb_pairs"]), 1)
            self.assertEqual(j["splits"], mod.ALL[j["model_key"]][tuple(j["batch_mb_pairs"][0])])
            self.assertEqual(j["min_last_rank_layers"], 1)  # every rank >= 1 decoder layer
            self.assertEqual(j["slice_gb"], [40, 20, 10, 10])
        env = (Path(p.stdout.strip().splitlines()[-1]) / "gpu0" / "01_vicuna_13b" / "job.env").read_text()
        self.assertIn("OMP_NUM_THREADS=1", env)

    def test_smoke_plan(self):
        p = self.planner("plan", "--smoke", S_SMOKE="1")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        jobs = {j["model_key"]: j for j in self.jobs(p.stdout.strip().splitlines()[-1])}
        self.assertEqual(set(jobs), set(DIRS))
        for key, j in jobs.items():  # the front-loaded split: >= 1 layer everywhere, fits at (8, 4)
            self.assertTrue(min(j["splits"][0]) >= 1, j["splits"])
            self.assertEqual(ml.MemoryModel(ml.REFERENCE_SHAPES[key]).oom_ranks(j["splits"][0], 8, 4, [40, 20, 10, 10]), [])
        self.assertEqual(jobs["qwen_14b"]["splits"], [[28, 10, 9, 1]])
        for j in jobs.values():
            self.assertEqual((j["batch_mb_pairs"], j["max_new_tokens"], len(j["splits"])), ([[8, 4]], 8, 1))

    def test_wrong_mig_layout_fails(self):
        shutil.rmtree(self.tmp)
        self.tmp.mkdir()
        fake_box(self.tmp, profiles=("3g.20gb", "2g.10gb", "1g.5gb", "1g.5gb"))
        p = self.planner("check")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("GPU 0: MIG slices", p.stdout + p.stderr)

    def test_wrong_card_fails(self):  # same slice sizes, not the paper's card
        shutil.rmtree(self.tmp)
        self.tmp.mkdir()
        fake_box(self.tmp, card="A100 80GB PCIe")
        p = self.planner("check")
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("want an A100-SXM4-80GB", p.stdout + p.stderr)


def fake_stage_a_run(run_dir: Path, sec=120, drop=None, status=None, relabel=None):
    """A stage-A run directory as run_parallel.sh leaves it, from the committed module: one job dir per
    LANE_JOBS entry, every split ok, latency = a made-up bowl around the centre (not real data)."""
    import s1_stageA_split_order as mod
    for gpu, lane in enumerate(mod.LANE_JOBS):
        for n, (model, pair) in enumerate(lane, 1):
            d = run_dir / f"gpu{gpu}" / f"{n:02d}_{model}"
            d.mkdir(parents=True)
            splits = mod.ALL[model][pair]
            (d / "job.json").write_text(json.dumps({"model_key": model, "batch_mb_pairs": [list(pair)], "splits": splits}))
            (d / "state").write_text("ok\n")
            (d / "started_at").write_text("1000\n")
            (d / "finished_at").write_text(f"{1000 + sec * len(splits)}\n")
            c = s1_lists.centre(pair[0] // pair[1], ml.REFERENCE_SHAPES[model]["L"])
            with open(d / "mig_benchmark_results.csv", "w") as f:
                f.write("split,batch_size,microbatch_size,total_latency_ms,status\n")
                for sp in splits:
                    if drop == (model, pair, tuple(sp)):
                        continue
                    lat = 1000 + 10 * sum(abs(a - b) for a, b in zip(sp, c))
                    st = status if status and status[:3] == (model, pair, tuple(sp)) else None
                    b, m_ = relabel[1] if relabel and relabel[0] == (model, pair) else pair
                    f.write(f'"{sp}",{b},{m_},{lat},{st[3] if st else "ok"}\n')


class FinishCheck(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def check(self, **kw):
        import io, contextlib, s1_finish_check
        fake_stage_a_run(self.tmp / "run", **kw)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            n = s1_finish_check.check(str(self.tmp / "run"), "s1_stageA_split_order")
        return n, out.getvalue()

    def test_all_ok(self):
        n, out = self.check()
        self.assertEqual(n, 0, out)
        self.assertIn("ALL OK", out)
        self.assertNotIn("1000", out.replace("1000\n", ""))  # no latency printed

    def test_missing_and_not_ok(self):
        n, out = self.check(drop=("qwen_14b", (8, 4), (31, 13, 3, 1)))
        self.assertEqual(n, 1, out)
        self.assertIn("missing 1", out)
        shutil.rmtree(self.tmp / "run")
        n, out = self.check(status=("vicuna_13b", (8, 4), (25, 12, 2, 1), "oom"))
        self.assertEqual(n, 1, out)
        self.assertIn("not ok {'oom': 1}", out)


class RowPair(unittest.TestCase):
    """CSV rows that name another pair than their job are caught (several pairs share a split list)."""

    def test_finish_check_and_reader(self):
        import io, contextlib, s1_finish_check
        with tempfile.TemporaryDirectory() as d:
            fake_stage_a_run(Path(d) / "run", relabel=(("vicuna_13b", (8, 4)), (16, 8)))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                n = s1_finish_check.check(str(Path(d) / "run"), "s1_stageA_split_order")
            self.assertGreaterEqual(n, 1)
            self.assertIn("rows say another pair", out.getvalue())
            with self.assertRaises(SystemExit) as e:
                s1_lists.read_run(str(Path(d) / "run"))
            self.assertIn("not its job's pair (8, 4)", str(e.exception))


class StageB(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        fake_stage_a_run(self.tmp / "run")
        import s1_stageA_split_order as mod
        graph = {m: {p: mod.ALL[m][p][0] for p in mod.ALL[m]} for m in mod.LANES}
        gpipe = {m: {p: s1_lists.baselines(ml.REFERENCE_SHAPES[m]["L"])[2] for p in mod.ALL[m]} for m in mod.LANES}
        (self.tmp / "picks_t.py").write_text(f"GRAPH = {graph!r}\nGPIPE = {gpipe!r}\n")
        sys.path.insert(0, str(self.tmp))

    def tearDown(self):
        sys.path.remove(str(self.tmp))
        sys.modules.pop("picks_t", None)
        sys.modules.pop("s1_stageB_split_order", None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def build(self, hours, picks="picks_t"):
        import io, contextlib
        cfg = dict(stage="B", out_dir=str(self.tmp), stage_a_run=str(self.tmp / "run"), stage_a_module="s1_stageA_split_order",
                   picks_module=picks, deadline="2099-01-02 00:00", b_start=f"2099-01-01 {24 - hours:02d}:00",
                   start_in_min=0, margin_b=1.0, group_pct=3.0, oracle_v2_logs="", margin=1.1)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            s1_lists.main(cfg)
        sys.modules.pop("s1_stageB_split_order", None)
        import s1_stageB_split_order as b
        return b, out.getvalue()

    def test_cap_fills_the_time_and_no_more(self):
        import s1_stageA_split_order as a
        b, out = self.build(18)
        b2, _ = self.build(6)
        self.assertGreater(b.CAP, b2.CAP)
        for mod_, hours in ((b, 18), (b2, 6)):
            lane_h = []
            for lane in mod_.LANE_JOBS:
                lane_h.append(sum(len(mod_.PARTS[part][m][p]) for m, p, part in lane) * 120 / 3600)
            self.assertLessEqual(max(lane_h), hours, out)
            for m in mod_.LANES:  # the same cap for every pair (fewer only where a pair has fewer candidates)
                for p, v in mod_.PARTS["refine"][m].items():
                    self.assertLessEqual(len(v), mod_.CAP)
        # pairs stay on their stage-A card; picks / baselines first in every lane
        lane_a = {(m, p): g for g, lane in enumerate(a.LANE_JOBS) for m, p in lane}
        for g, lane in enumerate(b.LANE_JOBS):
            self.assertTrue(all(lane_a[(m, p)] == g for m, p, _ in lane))
            parts = [part for _, _, part in lane]
            self.assertEqual(parts, sorted(parts))  # "fixed" < "refine"

    def test_lists_are_new_and_fit(self):
        import s1_stageA_split_order as a
        b, _ = self.build(18)
        for m in b.LANES:
            mm = ml.MemoryModel(ml.REFERENCE_SHAPES[m])
            for p in b.ALL[m]:
                measured = {tuple(s) for s in a.ALL[m][p]}
                for s in b.ALL[m][p]:
                    self.assertNotIn(tuple(s), measured)
                    self.assertEqual(mm.oom_ranks(s, *p, s1_lists.SLICE_GB), [])
                    self.assertGreaterEqual(min(s), 1)  # every rank >= 1 decoder layer
                for base in s1_lists.baselines(ml.REFERENCE_SHAPES[m]["L"]):  # every baseline that fits is measured
                    if not mm.oom_ranks(base, *p, s1_lists.SLICE_GB):
                        self.assertIn(base, b.PARTS["fixed"][m][p] + a.ALL[m][p], (m, p))

    def test_pick_outside_the_space_stops(self):
        import s1_stageA_split_order as mod
        graph = {m: {p: mod.ALL[m][p][0] for p in mod.ALL[m]} for m in mod.LANES}
        graph["qwen_14b"][(8, 4)] = [30, 10, 8, 0]  # head-only
        gpipe = {m: {p: mod.ALL[m][p][0] for p in mod.ALL[m]} for m in mod.LANES}
        (self.tmp / "picks_bad.py").write_text(f"GRAPH = {graph!r}\nGPIPE = {gpipe!r}\n")
        with self.assertRaises(SystemExit) as e:
            self.build(18, picks="picks_bad")
        self.assertIn("GRAPH pick [30, 10, 8, 0] breaks the search space", str(e.exception))
        self.assertFalse((self.tmp / "s1_stageB_split_order.py").exists())
        sys.modules.pop("picks_bad", None)

    def test_refinement_never_repeats_a_fixed_split(self):
        b, _ = self.build(18)
        for m in b.LANES:
            for p in b.PARTS["fixed"][m]:
                self.assertFalse({tuple(s) for s in b.PARTS["fixed"][m][p]} & {tuple(s) for s in b.PARTS["refine"][m][p]}, (m, p))

    def test_fixed_jobs_that_do_not_fit_stop(self):
        with self.assertRaises(SystemExit) as e:
            self.build(1)  # 1 h left: the picks and baselines alone need more on some lane
        self.assertIn("the fixed jobs alone do not fit", str(e.exception))
        self.assertFalse((self.tmp / "s1_stageB_split_order.py").exists())

    def test_both_versions_picks_are_fixed(self):
        import s1_stageA_split_order as mod
        graph = {m: {p: mod.ALL[m][p][0] for p in mod.ALL[m]} for m in mod.LANES}
        gpipe = {m: {p: s1_lists.baselines(ml.REFERENCE_SHAPES[m]["L"])[2] for p in mod.ALL[m]} for m in mod.LANES}
        v2 = {}  # a split stage A did not measure, that fits: only stage B can measure it
        for m in mod.LANES:
            mm = ml.MemoryModel(ml.REFERENCE_SHAPES[m])
            for p in mod.ALL[m]:
                seen = {tuple(x) for x in mod.ALL[m][p]}
                for base in mod.ALL[m][p]:
                    for i in range(4):
                        for j in range(4):
                            c = list(base)
                            c[i] -= 1
                            c[j] += 1
                            if min(c) >= 1 and tuple(c) not in seen and not mm.oom_ranks(c, *p, s1_lists.SLICE_GB):
                                v2.setdefault(m, {})[p] = c
                    if p in v2.get(m, {}):
                        break
        (self.tmp / "picks_v.py").write_text(f"GRAPH = {graph!r}\nGPIPE = {gpipe!r}\nGRAPH_V1 = {graph!r}\n"
                                             f"GPIPE_V1 = {gpipe!r}\nGRAPH_V2 = {v2!r}\nGPIPE_V2 = {gpipe!r}\n")
        b, _ = self.build(12, "picks_v")
        sys.modules.pop("picks_v", None)
        for m in v2:
            for pair, s in v2[m].items():
                self.assertIn(s, b.PARTS["fixed"][m][pair], (m, pair))

    def test_empty_or_partial_freeze_stops(self):
        for name, body in (("picks_empty", ""), ("picks_nogpipe", "GRAPH = {'x': {}}\n"),
                           ("picks_halfv2", "GRAPH = {'x': {}}\nGPIPE = {'x': {}}\nGRAPH_V2 = {}\n")):
            (self.tmp / f"{name}.py").write_text(body)
            with self.assertRaises(SystemExit) as e:
                self.build(12, name)
            self.assertIn("NO LIST WRITTEN", str(e.exception))
            self.assertNotIn("stage A", str(e.exception))  # stopped before stage A's data was read
            self.assertFalse((self.tmp / "s1_stageB_split_order.py").exists())
            sys.modules.pop(name, None)

    def test_no_picks_no_list(self):
        with self.assertRaises(SystemExit) as e:
            self.build(18, picks="no_such_picks")
        self.assertIn("NO LIST WRITTEN", str(e.exception))
        self.assertFalse((self.tmp / "s1_stageB_split_order.py").exists())

    def test_planner_loads_stage_b(self):
        self.build(18)
        root = self.tmp / "box"
        root.mkdir()
        fake_box(root)
        p = subprocess.run([sys.executable, str(ROOT / "parallel_plan.py"), "check", "-c", str(ROOT / "s1_config.py")],
                           env=plan_env(root, S_SPLIT_MODULE="s1_stageB_split_order", PYTHONPATH=f"{self.tmp}:{ROOT}"),
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("check: OK", p.stdout)



MIG5_PROBES = os.path.expanduser("~/Desktop/AP/logs/mig5_probes_v71/probes_v71_mig5")
MIG1_PROBES = os.path.expanduser("~/Desktop/AP/logs/mig1_probes_v6")
try:
    import pulp  # noqa: F401
    HAVE_PULP = True
except ImportError:
    HAVE_PULP = False


@unittest.skipUnless(HAVE_PULP and os.path.isdir(MIG5_PROBES) and os.path.isdir(MIG1_PROBES),
                     "needs PuLP < 3 and the mig5 / mig1 probe exports on this Mac")
class Freeze(unittest.TestCase):
    """s1_freeze.py on a stand-in export: mig5's probe files with the slices relabelled 40/20/10 GB."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for gpu in range(4):
            d = self.tmp / f"probes_s1_gpu{gpu}"
            d.mkdir()
            shutil.copy(os.path.join(MIG5_PROBES, "constants_cpu.json"), d)
            mig = json.load(open(os.path.join(MIG5_PROBES, "constants_mig.json")))
            for sl in mig:
                sl["gb"] = {20: 40, 10: 20, 5: 10}[sl["gb"]]
            (d / "constants_mig.json").write_text(json.dumps(mig))
        (self.tmp / "probes_s1_launch").mkdir()
        self.launch(1.0)
        (self.tmp / "probes_s1_cpu").mkdir()
        shutil.copy(os.path.join(MIG1_PROBES, "probe_cpu_interactions.json"), self.tmp / "probes_s1_cpu")

    def launch(self, deep_ok):
        res = {f"m_ctx{c}": {"methods": {"shallow": {"us_per_layer": 760.0},
                                         "deep_real": {"us_per_layer": 646.0, "deep_ok": deep_ok}}}
               for c in (64, 320)}
        (self.tmp / "probes_s1_launch" / "constants_launch_v72.json").write_text(json.dumps({"results": res}))

    def tearDown(self):
        sys.modules.pop("picks_freeze_t", None)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def freeze(self, primary):
        import io, contextlib, importlib.util, s1_freeze
        out = self.tmp / f"picks_{primary}.py"
        with contextlib.redirect_stdout(io.StringIO()):
            s1_freeze.main(dict(probes=str(self.tmp), stage_a_module="s1_stageA_split_order", primary=primary,
                                launch_method="deep_real", write_sets=False, sets_dir=str(self.tmp), out=str(out),
                                only_pairs=[(8, 4)]))
        spec = importlib.util.spec_from_file_location("picks_freeze_t", out)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_v1_and_v2_picks(self):
        p1 = self.freeze("v1")
        self.assertEqual((p1.PRIMARY, p1.LAUNCH_RATIO), ("v1", 0.85))
        self.assertEqual(p1.GRAPH, p1.GRAPH_V1)
        self.assertEqual(set(p1.GRAPH), set(s1_lists.LANES))
        for model, d in p1.GRAPH.items():
            L = ml.REFERENCE_SHAPES[model]["L"]
            for pair, s in list(d.items()) + list(p1.GPIPE[model].items()) + list(p1.GRAPH_V2[model].items()):
                self.assertEqual((len(s), sum(s)), (4, L))
                self.assertGreaterEqual(min(s), 1)
        p2 = self.freeze("v2")
        self.assertEqual(p2.GRAPH, p2.GRAPH_V2)
        self.assertEqual(p2.GRAPH_V1, p1.GRAPH_V1)

    def test_primary_typo_stops(self):
        with self.assertRaises(SystemExit) as e:
            self.freeze("V2")
        self.assertIn("primary must be 'v1' or 'v2'", str(e.exception))
        self.assertFalse((self.tmp / "picks_V2.py").exists())

    def test_inconclusive_probe_builds_no_v2(self):
        self.launch(0.5)  # queue deep in half the stacks: below the pre-registered 0.9
        p1 = self.freeze("v1")
        self.assertIsNone(p1.LAUNCH_RATIO)
        self.assertFalse(hasattr(p1, "GRAPH_V2"))
        with self.assertRaises(SystemExit):
            self.freeze("v2")


FAKE_SMI = r"""#!/bin/bash
# Fake 4 x A100-SXM4-80GB. State per GPU in $FAKE_DIR/gpu<i>: pm=, locked=. FAKE_LOCK=refuse.
D="$FAKE_DIR"; echo "$*" >> "$D/smi_calls.txt"
g=""; args=("$@"); for ((k=0; k<${#args[@]}; k++)); do [ "${args[$k]}" = -i ] && g="${args[$((k+1))]}"; done
st="$D/gpu${g:-0}"; [ -f "$st" ] || printf 'pm=Disabled\nlocked=0\n' > "$st"; . "$st"
save() { printf 'pm=%s\nlocked=%s\n' "$pm" "$locked" > "$st"; }
case "$*" in
  "-L") cat "$D/smi_l.txt" ;;
  *"-pm 1"*) pm=Enabled; save ;;
  *"-pm 0"*) pm=Disabled; save ;;
  *"-lgc "*) [ "${FAKE_LOCK:-}" = refuse ] && { echo "Setting locked GPU clocks is not supported"; exit 3; }; locked=1; save ;;
  *"-rgc"*) locked=0; save ;;
  *query-compute-apps*) ;;
  *name,driver_version*) echo "NVIDIA A100-SXM4-80GB, 560.35.05, Enabled, 1410, 400.00 W, $pm" ;;
  *"query-gpu=persistence_mode"*) echo "$pm" ;;
  *"query-gpu=clocks.max.sm "*|*"query-gpu=clocks.max.sm --"*) echo 1410 ;;
  *"query-gpu=clocks.sm --"*) [ "$locked" = 1 ] && echo 1410 || echo 210 ;;
  *"-l 1"*) echo "index, timestamp, clocks.sm"; while :; do for i in 0 1 2 3; do echo "$i, $(date '+%Y/%m/%d %H:%M:%S').000, 1410, 1593, 60.0, 35, 0x0"; done; sleep 1; done ;;
  *"query-gpu=index,timestamp"*) echo "0, $(date '+%Y/%m/%d %H:%M:%S').000, 1410, 1593, 60.0, 35, 0x0" ;;
  *clocks.sm,clocks.max.sm*) echo "1410 MHz, 1410 MHz, 35, 60.00 W" ;;
esac
exit 0
"""


class Study(unittest.TestCase):
    """s_study.sh in a copy of the repo's scripts, on the fake box."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        fake_box(self.tmp)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        for f in ("s_study.sh", "run_parallel.sh", "parallel_plan.py", "s1_config.py", "s1_stageA_split_order.py"):
            shutil.copy(ROOT / f, self.repo)
        bin_ = self.tmp / "bin"
        bin_.mkdir()
        for name, text in (("nvidia-smi", FAKE_SMI), ("sudo", '#!/bin/bash\n[ "$1" = -n ] && shift\nexec "$@"\n')):
            (bin_ / name).write_text(text)
            (bin_ / name).chmod(0o755)
        for c in (0, 1):
            d = self.tmp / "sys" / "devices" / "system" / "cpu" / f"cpu{c}" / "cpufreq"
            d.mkdir(parents=True)
            (d / "scaling_governor").write_text("schedutil\n")
            (d / "scaling_cur_freq").write_text("2450000\n")
            (d / "scaling_driver").write_text("acpi-cpufreq\n")

    def tearDown(self):
        subprocess.run(["pkill", "-f", str(self.tmp)], capture_output=True)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_study(self, *args, timeout=240, **env):
        e = plan_env(self.tmp, PATH=f"{self.tmp / 'bin'}:{os.environ['PATH']}", FAKE_DIR=str(self.tmp),
                     S_SYS=str(self.tmp / "sys"), S_NOTIFY_TOPIC="", PYTHON=sys.executable,
                     MIG_PARALLEL_BENCH=str(STUB), MIG_SHM_DIR=str(self.tmp), MIG_PARALLEL_POLL="1",
                     MIG_PARALLEL_LOCK=str(self.tmp / "lock"), S_STUDY_LOCK=str(self.tmp / "s_lock"), MIG_PARALLEL_STOP_GRACE="3", TMPDIR=str(self.tmp), **env)
        p = subprocess.run(["bash", str(self.repo / "s_study.sh"), *args], env=e, capture_output=True, text=True,
                           timeout=timeout)
        return p.returncode, p.stdout + p.stderr

    def governors(self):
        return {(self.tmp / "sys/devices/system/cpu" / f"cpu{c}/cpufreq/scaling_governor").read_text().strip() for c in (0, 1)}

    def gpu_state(self):
        return {g: (self.tmp / f"gpu{g}").read_text().split() for g in range(4) if (self.tmp / f"gpu{g}").exists()}

    def test_arguments(self):
        self.assertEqual(self.run_study()[0], 2)
        self.assertEqual(self.run_study("stageZ")[0], 2)  # was "stageC", a real stage since 2026-12-14
        self.assertEqual(self.run_study("stageA", "smoke")[0], 2)

    def test_every_stage_the_usage_lists_is_accepted(self):
        """The argument parser and the stage->module case are two separate lists in s_study.sh. A stage
        added to one and not the other dies with "unknown argument" at run time -- which is what
        happened to freshpair/stageC on 2026-12-14, caught by a dry run. Keep them in step."""
        usage = (ROOT / "s_study.sh").read_text()
        listed = [x.strip() for x in re.search(r"name a stage: ([^\"]+)", usage).group(1).split("|")]
        self.assertIn("freshpair", listed)
        for stage in listed:
            code, out = self.run_study(stage, "--dry-run")
            self.assertNotIn("unknown argument", out, f"{stage} is not in the argument parser's list")
            self.assertNotEqual(code, 2, f"{stage} rejected as an argument: {out}")

    def test_dry_run_touches_nothing(self):
        code, out = self.run_study("stageA", "--dry-run")
        self.assertEqual(code, 0, out)
        self.assertIn("4 lanes, 782 splits", out)
        self.assertIn("check: OK", out)
        self.assertEqual(self.governors(), {"schedutil"})
        self.assertFalse((self.tmp / "smi_calls.txt").exists() and "-lgc" in (self.tmp / "smi_calls.txt").read_text())
        self.assertFalse((self.repo / "investigation_runs.txt").exists())

    def test_stage_b_without_its_module_stops(self):
        """stage B must refuse to start when its split list is not importable, instead of running the
        wrong splits on leased GPU time (s_study.sh's "split module ... does not load" check).

        PYTHONPATH must point at the fake repo ALONE: with the real repo on it the real
        s1_stageB_split_order.py is found, the guard never fires and this test passes vacuously --
        which is how it came to fail once that module was added to the repo (fixed 2026-12-13)."""
        self.assertFalse((self.repo / "s1_stageB_split_order.py").exists(),
                         "the fake repo must not have the module, or there is nothing to guard")
        code, out = self.run_study("stageB", "--dry-run", PYTHONPATH=str(self.repo))
        self.assertEqual(code, 1, out)
        self.assertIn("s1_stageB_split_order does not load", out)

    def test_stage_b_with_its_module_passes_the_check(self):
        """The other side of the guard: with the module importable the check does not stop the run.
        The fake repo comes first on PYTHONPATH, the real one behind it for the planner's own imports
        (experiment_config and friends), so this exercises the check without a half-built repo."""
        shutil.copy(ROOT / "s1_stageB_split_order.py", self.repo)
        code, out = self.run_study("stageB", "--dry-run", PYTHONPATH=f"{self.repo}:{ROOT}")
        self.assertNotIn("does not load", out)
        self.assertEqual(code, 0, out)

    def test_stop_at_in_the_past_stops_first(self):
        code, out = self.run_study("stageA", "--stop-at", "2020-01-01 00:00")
        self.assertEqual(code, 1, out)
        self.assertIn("in the past", out)
        self.assertEqual(self.governors(), {"schedutil"})

    def test_stage_a_end_to_end(self):
        code, out = self.run_study("stageA")
        self.assertEqual(code, 0, out)
        self.assertIn("condition: governors 2 performance", out)
        for g in range(4):
            self.assertIn(f"condition: GPU {g} locked", out)
        self.assertEqual(self.governors(), {"schedutil"})  # restored
        self.assertEqual(self.gpu_state(), {g: ["pm=Disabled", "locked=0"] for g in range(4)})
        manifest = (self.repo / "investigation_runs.txt").read_text().splitlines()
        self.assertTrue(manifest[0].startswith("# run ") and "s_study.sh stageA" in manifest[0], manifest)
        step, run_dir = manifest[1].split()
        self.assertEqual(step, "s1_stageA")
        states = [p.read_text().strip() for p in (self.repo / run_dir).glob("gpu*/*/state")]
        self.assertEqual((len(states), set(states)), (56, {"ok"}))
        self.assertIn("1410", (self.repo / "s_gpu.csv").read_text())
        self.assertIn("2450000", (self.repo / "s_cpu.txt").read_text())

    def test_smoke(self):
        code, out = self.run_study("smoke")
        self.assertEqual(code, 0, out)
        self.assertIn("smoke: one tiny config per lane", out)
        self.assertIn("s1_smoke", (self.repo / "investigation_runs.txt").read_text())

    def test_second_wrapper_stops_before_touching(self):
        (self.tmp / "s_lock").mkdir()
        sleeper = subprocess.Popen(["sleep", "60"])
        try:
            (self.tmp / "s_lock" / "pid").write_text(str(sleeper.pid))
            code, out = self.run_study("stageA")
        finally:
            sleeper.kill()
            sleeper.wait()
        self.assertEqual(code, 1, out)
        self.assertIn("another s_study.sh is running", out)
        self.assertEqual(self.governors(), {"schedutil"})
        self.assertFalse((self.tmp / "smi_calls.txt").exists() and "-lgc" in (self.tmp / "smi_calls.txt").read_text())
        self.assertTrue((self.tmp / "s_lock").exists())  # the other run's lock is left alone

    def test_lock_without_pid_is_occupied(self):
        (self.tmp / "s_lock").mkdir()  # another wrapper between its mkdir and its pid write
        code, out = self.run_study("stageA")
        self.assertEqual(code, 1, out)
        self.assertIn("another s_study.sh is starting", out)
        self.assertTrue((self.tmp / "s_lock").exists())
        self.assertEqual(self.governors(), {"schedutil"})

    def test_refused_launch_records_nothing(self):
        code, out = self.run_study("smoke")
        self.assertEqual(code, 0, out)
        (self.tmp / "lock").mkdir()  # run_parallel.sh's own lock, held by a live process
        sleeper = subprocess.Popen(["sleep", "60"])
        try:
            (self.tmp / "lock" / "pid").write_text(str(sleeper.pid))
            code, out = self.run_study("stageA")
        finally:
            sleeper.kill()
            sleeper.wait()
        self.assertEqual(code, 1, out)
        self.assertIn("nothing recorded in the manifest", out)
        manifest = (self.repo / "investigation_runs.txt").read_text()
        self.assertNotIn("s1_stageA ", manifest)
        self.assertEqual(self.governors(), {"schedutil"})

    def test_lock_released_after_a_run(self):
        code, out = self.run_study("smoke")
        self.assertEqual(code, 0, out)
        self.assertFalse((self.tmp / "s_lock").exists())

    def probe_stubs(self):
        d = self.repo / "mig_pp" / "milp"
        d.mkdir(parents=True)
        for name in ("measure_constants_cpu.py", "measure_constants_mig.py", "measure_launch_busy.py",
                     "probe_cpu_interactions.py"):
            (d / name).write_text("import json, os\nprint(json.dumps({k: os.environ.get(k) for k in "
                                  "('CUDA_VISIBLE_DEVICES', 'MEASURE_MIG_GPU', 'OMP_NUM_THREADS', 'LAUNCH_MODELS')}))\nprint('wrote stub')\n")

    def test_probes_one_gpu_after_the_other(self):
        self.probe_stubs()
        code, out = self.run_study("probes")
        self.assertEqual(code, 0, out)
        for g in range(4):
            cpu = json.loads((self.repo / f"probes_s1_gpu{g}" / "constants_cpu_v71.log").read_text().splitlines()[0])
            mig = json.loads((self.repo / f"probes_s1_gpu{g}" / "constants_mig_v71.log").read_text().splitlines()[0])
            self.assertEqual(cpu["CUDA_VISIBLE_DEVICES"], f"MIG-{uuid.UUID(int=1000 + g * 10)}")  # that GPU's 3g slice
            self.assertEqual((mig["MEASURE_MIG_GPU"], cpu["OMP_NUM_THREADS"]), (str(g), "1"))
        self.assertEqual(self.governors(), {"schedutil"})
        self.assertIn("probes done on 4 GPUs", out)
        launch = json.loads((self.repo / "probes_s1_launch" / "constants_launch_v72.log").read_text().splitlines()[0])
        self.assertEqual(launch["CUDA_VISIBLE_DEVICES"], f"MIG-{uuid.UUID(int=1000)}")  # GPU 0's 3g slice
        self.assertTrue((self.repo / "probes_s1_cpu" / "probe_cpu_interactions.log").exists())
        manifest = (self.repo / "investigation_runs.txt").read_text()
        self.assertIn("s1_probes_launch probes_s1_launch", manifest)
        self.assertIn("s1_probes_cpu probes_s1_cpu", manifest)
        code, out = self.run_study("probes")  # never over earlier probe data
        self.assertEqual(code, 1, out)
        self.assertIn("probes_s1_gpu0 exists", out)

    def no_cpufreq(self):
        # mig-s-1: no cpufreq folders at all; the clock only in /proc/cpuinfo
        for c in (0, 1):
            shutil.rmtree(self.tmp / "sys" / "devices" / "system" / "cpu" / f"cpu{c}" / "cpufreq")
            (self.tmp / "sys" / "devices" / "system" / "cpu" / f"cpu{c}").mkdir(exist_ok=True)
        (self.tmp / "cpuinfo").write_text("".join(f"processor\t: {c}\ncpu MHz\t\t: 2445.000\n\n" for c in (0, 1)))
        return {"S_CPUINFO": str(self.tmp / "cpuinfo")}

    def test_no_cpufreq_stops_without_the_ok(self):
        code, out = self.run_study("stageA", **self.no_cpufreq())
        self.assertEqual(code, 1, out)
        self.assertIn("start with S_NO_CPUFREQ_OK=1", out)
        self.assertFalse((self.tmp / "smi_calls.txt").exists() and "-lgc" in (self.tmp / "smi_calls.txt").read_text())

    def test_no_cpufreq_runs_with_the_ok(self):
        code, out = self.run_study("stageA", S_NO_CPUFREQ_OK="1", **self.no_cpufreq())
        self.assertEqual(code, 0, out)
        self.assertIn("CPU clock firmware-managed", out)
        for g in range(4):
            self.assertIn(f"condition: GPU {g} locked", out)  # the GPU lock is unchanged
        self.assertEqual(self.gpu_state(), {g: ["pm=Disabled", "locked=0"] for g in range(4)})
        self.assertIn("2445000", (self.repo / "s_cpu.txt").read_text())
        job_env = next((self.tmp / "runs").glob("2*/gpu0/01_*/job.env")).read_text()
        self.assertIn("OMP_NUM_THREADS=1", job_env)  # 1 thread is unchanged
        self.assertNotIn("RESTORE FAILED", out)

    def test_no_cpufreq_log_matches_processor_ids(self):
        # 12 CPUs, a distinct clock each, cpuinfo in numeric order while the header is in name order
        # (cpu0 cpu1 cpu10 cpu11 cpu2 ...); CPU 7 is missing from cpuinfo -> NA
        env = self.no_cpufreq()
        cpu = self.tmp / "sys" / "devices" / "system" / "cpu"
        for c in range(12):
            (cpu / f"cpu{c}").mkdir(exist_ok=True)
        (self.tmp / "cpuinfo").write_text("".join(f"processor\t: {c}\ncpu MHz\t\t: {2000 + c}.000\n\n"
                                                  for c in range(12) if c != 7))
        code, out = self.run_study("smoke", S_NO_CPUFREQ_OK="1", **env)
        self.assertEqual(code, 0, out)
        lines = (self.repo / "s_cpu.txt").read_text().splitlines()
        head, row = lines[0].split(), lines[1].split()
        self.assertEqual(len(head), len(row))
        for name, val in zip(head[1:], row[1:]):
            c = int(name[3:])
            self.assertEqual(val, "NA" if c == 7 else str((2000 + c) * 1000), (name, val))

    def test_lock_refused_stops_and_restores(self):
        code, out = self.run_study("stageA", FAKE_LOCK="refuse")
        self.assertEqual(code, 1, out)
        self.assertIn("GPU 0: clock lock refused", out)
        self.assertEqual(self.governors(), {"schedutil"})
        self.assertEqual(self.gpu_state()[0], ["pm=Disabled", "locked=0"])
        self.assertFalse((self.repo / "investigation_runs.txt").exists())


if __name__ == "__main__":
    unittest.main()
