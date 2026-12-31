"""Tests for mig_pp/milp/graph_placement.py and probe_constants.py. Torch-free; the MILP
tests need PuLP and skip without it. Run locally:
    python3 -m unittest discover -s tests -p 'test_pulp_layer_placement.py' -v
With PuLP from a scratch dir (not the venv):
    PYTHONPATH=<scratch>/pylib .venv/bin/python -m unittest discover -s tests \
        -p 'test_pulp_layer_placement.py' -v
"""

import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MILP = ROOT / "mig_pp" / "milp"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MILP))

try:
    import pulp  # noqa: F401  (only to know whether the MILP tests can run)

    HAVE_PULP = True
except ImportError:
    HAVE_PULP = False

import memory_limits as ml  # noqa: E402
import graph_placement as plp  # noqa: E402
import hardware_constants as hc  # noqa: E402

SHARED = ("HS", "TOK", "BARRIER", "STEP")


def fake_primitives(scale):
    """A made-up slice holding every primitive the composition reads for the test models (probe key names);
    GPU rates x scale (the copies to and from the host are not scaled)."""
    p = dict(gemm_decode_fixed_us=8.0, gemm_decode_rate=6e11, gemm_prefill_fixed_us=12.0, gemm_prefill_rate=6e13,
             attention_mha_h32_kv32_d128_fixed_us=10.0, attention_mha_h32_kv32_d128_rate=3e11,
             attention_gqa_h28_kv4_d128_fixed_us=10.0, attention_gqa_h28_kv4_d128_rate=3e11,
             attention_gqa_h32_kv8_d128_fixed_us=10.0, attention_gqa_h32_kv8_d128_rate=3e11,
             attention_mha_h40_kv40_d128_fixed_us=10.0, attention_mha_h40_kv40_d128_rate=3e11,
             kv_append_kv32_fixed_us=6.0, kv_append_kv32_rate=4e11, kv_append_kv4_fixed_us=6.0, kv_append_kv4_rate=4e11,
             kv_append_kv8_fixed_us=6.0, kv_append_kv8_rate=4e11, kv_append_kv40_fixed_us=6.0, kv_append_kv40_rate=4e11,
             elementwise_fixed_us=3.0, elementwise_rate=5e11, device_copy_fixed_us=3.0, device_copy_rate=5e11,
             d2h_fixed_us=15.0, d2h_rate=1.3e9, h2d_fixed_us=12.0, h2d_rate=2.0e9)
    return {k: v * scale if k.endswith("_rate") and not k.startswith(("d2h", "h2d")) else v for k, v in p.items()}


# CPU numbers from a measured set (mig5); slices hold made-up primitives, one per slice size of both cards
PROBED = dict(hc.CONSTANTS["mig5"], slices={40: fake_primitives(2.0), 20: fake_primitives(1.0),
                                            10: fake_primitives(0.5), 5: fake_primitives(0.25)})


def weight_bytes(s):
    """fp16 bytes of one decoder layer's GEMM weights (memory_limits also counts the norms and
    Qwen's bias)."""
    extra = 2 * s["H"] + ((s["heads"] + 2 * s["kv"]) * s["hd"] if s["bias"] else 0)
    return ml.MemoryModel(s).w * ml.MIB - 2 * extra


def slices_of(gb):
    return [PROBED["slices"][g] for g in gb]


def cfg(model="vicuna_7b", gb=(20, 10, 5, 5), card="A100-40GB", T=16, **kw):
    return dict(dict(model=model, slice_gb=list(gb), card=card, seq_len=64, max_new_tokens=T,
                     samples=8, min_last_rank_layers=1, constants=PROBED), **kw)


def zero_values(R):
    """Every DAG term at 0 for R ranks."""
    v = dict.fromkeys(SHARED, 0.0)
    for s in range(R):
        v[f"Cg{s}"] = v[f"Lc{s}"] = 0.0
        if s < R - 1:
            v[f"D{s}"] = v[f"M{s}"] = 0.0
        if s > 0:
            v[f"RECV{s}"] = 0.0
    return v


def end(R, N, values, sink="token"):
    edges, order = plp.step_graph(R, N, sink)
    return plp.longest_path(edges, order, values)


def simulate_step(R, N, v, sink="token"):
    """One step written the way run_pipeline executes it (each rank's CPU program in
    order, a clock per CUDA stream) instead of as the edge list: an independent oracle."""
    upstream = None  # handshake delivery times of rank s-1
    for s in range(R):
        last = s == R - 1
        cpu = v["STEP"] if s == 0 else 0.0
        gpu = copy = 0.0  # default stream, copy_stream
        landed, published = [0.0] * N, [0.0] * N
        for k in range(N):
            if s > 0:  # RECV(k): wait for the handshake, memcpy, H2D, ACK
                cpu = max(cpu, upstream[k]) + v[f"RECV{s}"]
            start = cpu
            gpu = max(max(start, gpu) + v[f"Cg{s}"], start + v[f"Lc{s}"])
            cpu = start + v[f"Lc{s}"]  # LAUNCH(k) done; isend queued D2H(k)
            if not last:
                copy = max(gpu, copy) + v[f"D{s}"]
                landed[k] = copy
                if k >= 1:  # FLUSH(k-1): event wait, memcpy, handshake
                    cpu = max(cpu, landed[k - 1]) + v[f"M{s}"] + v["HS"]
                    published[k - 1] = cpu
        if not last:
            cpu = max(cpu, landed[N - 1]) + v[f"M{s}"] + v["HS"]  # FLUSH(N-1)
            published[N - 1] = cpu
            upstream = published
        elif sink == "token":  # the token D2H waits for the GPU
            return max(cpu, gpu) + v["TOK"]
        else:  # final step: straight to the barrier
            return cpu + v["BARRIER"]


class StepGraph(unittest.TestCase):
    def test_two_microbatches_closed_form(self):
        # One-behind publish with free transport: C0 + SUM max(C_s, C_s+1) + C_last.
        rng = random.Random(1)
        for R in (2, 3, 4, 5):
            for _ in range(20):
                C = [rng.uniform(0.5, 5) for _ in range(R)]
                v = zero_values(R)
                for s in range(R):
                    v[f"Cg{s}"] = C[s]
                want = C[0] + sum(max(C[s], C[s + 1]) for s in range(R - 1)) + C[-1]
                self.assertAlmostEqual(end(R, 2, v), want, places=9)
        v = zero_values(4)
        for s, c in enumerate([3.0, 1.0, 3.0, 1.0]):
            v[f"Cg{s}"] = c
        self.assertEqual(end(4, 2, v), 13.0)  # GPipe would say 8 + 3 = 11

    def test_one_microbatch_is_a_serial_chain(self):
        rng = random.Random(2)
        for R in (2, 3, 4):
            v = {t: rng.uniform(0.01, 0.1) for t in SHARED}
            chain = v["STEP"] + v["TOK"]
            for s in range(R):
                v[f"Cg{s}"] = cg = rng.uniform(1, 5)
                v[f"Lc{s}"] = 0.1 * cg  # GPU-bound
                chain += cg
                if s < R - 1:
                    v[f"D{s}"], v[f"M{s}"] = rng.uniform(0, .1), rng.uniform(0, .1)
                    chain += v[f"D{s}"] + v[f"M{s}"] + v["HS"]
                if s > 0:
                    v[f"RECV{s}"] = rng.uniform(0, .1)
                    chain += v[f"RECV{s}"]
            self.assertAlmostEqual(end(R, 1, v), chain, places=9)

    def test_graph_equals_the_harness_program(self):
        # Large CPU, copy and memcpy costs too, so every edge gets to bind somewhere.
        rng = random.Random(4)
        for _ in range(400):
            R, N = rng.randint(2, 5), rng.randint(1, 9)
            v = {k: rng.choice([0.0, rng.uniform(0, 3)]) for k in zero_values(R)}
            for s in range(R):
                v[f"Cg{s}"], v[f"Lc{s}"] = rng.uniform(0.1, 5), rng.uniform(0, 6)
            for sink in ("token", "last"):
                self.assertAlmostEqual(end(R, N, v, sink), simulate_step(R, N, v, sink), places=9)

    def test_last_step_ends_at_the_barrier(self):
        # The last rank's own queued GPU work is outside rank 0's window.
        v = zero_values(4)
        for s, c in enumerate([2.0, 2.0, 2.0, 1.0]):
            v[f"Cg{s}"] = c
        a = end(4, 4, v, "last")
        v["Cg3"] = 50.0
        self.assertEqual(end(4, 4, v, "last"), a)
        self.assertGreater(end(4, 4, v, "token"), 200.0)


class Latency(unittest.TestCase):
    def test_step_groups_cover_every_decode_step(self):
        for T in (1, 2, 3, 512):
            for samples in (None, 1, 8, 1000):
                g = plp.step_groups(64, T, samples)
                with self.subTest(T=T, samples=samples):
                    self.assertTrue(g[0][2] and g[-1][3] == "last")
                    self.assertEqual(sum(w for w, _, _, _ in g[1:]), T)
                    self.assertEqual(g[-1][1], 64 + T - 1)  # step t sees seq + t - 1 cached tokens

    def test_sampled_decode_close_to_every_step(self):
        for model, gb, card, split, b, mb in [
            ("vicuna_7b", (20, 10, 5, 5), "A100-40GB", [14, 10, 5, 3], 32, 8),
            ("mistral_24b", (40, 20, 10, 10), "A100-80GB", [19, 10, 6, 5], 64, 2),
        ]:
            c = cfg(model, gb, card, T=512)
            exact = plp.predict_ms(c, split, b, mb)
            sampled = plp.evaluate(split, plp.prepare(c, b, mb, 8), c)
            self.assertLess(abs(sampled - exact) / exact, 1e-4)

    def test_layers_scale_gpu_and_cpu_terms_only(self):
        shape = ml.REFERENCE_SHAPES["vicuna_7b"]
        tm = plp.terms(shape, PROBED, 4, 64.0, False, 64, slices_of((20, 10, 5, 5)))
        for name, (per_layer, _) in tm.items():
            self.assertEqual(per_layer != 0, name[:2] in ("Cg", "Lc"), name)

    def test_prefill_moves_the_whole_prompt(self):
        shape = ml.REFERENCE_SHAPES["vicuna_7b"]
        pre = plp.terms(shape, PROBED, 4, 64, True, 64, slices_of((20, 10, 5, 5)))
        dec = plp.terms(shape, PROBED, 4, 64, False, 64, slices_of((20, 10, 5, 5)))
        self.assertAlmostEqual(pre["M0"][1], 64 * dec["M0"][1])  # host memcpy: bytes / bandwidth
        self.assertEqual(pre["STEP"][1], 0.0)
        self.assertGreater(dec["STEP"][1], 0.0)


class Space(unittest.TestCase):
    def test_validate_layout(self):
        plp.check_slices([40, 20, 10, 10], "A100-80GB")
        with self.assertRaises(KeyError):
            plp.check_slices([20, 10, 5, 5], "A100-80GB")  # no 5GB slice on the 80GB card
        with self.assertRaises(ValueError):
            plp.prepare(cfg(constants=dict(PROBED, gap_mode="queued")), 16, 8, 8)
        with self.assertRaises(ValueError):  # the CPU clock model is gone: refuse, do not ignore
            plp.prepare(cfg(clock="schedutil"), 16, 8, 8)
        with self.assertRaises(KeyError):  # a slice without probe primitives
            plp.prepare(cfg(constants=dict(PROBED, slices={**PROBED["slices"], 5: {}})), 16, 8, 8)

    def test_bounds_are_memory_limits(self):
        for gb, card in (((20, 10, 5, 5), "A100-40GB"), ((40, 20, 10, 10), "A100-80GB")):
            for model in ("vicuna_7b", "qwen_7b", "mistral_24b"):
                s = ml.REFERENCE_SHAPES[model]
                for b, mb in ((8, 4), (64, 2), (64, 32)):
                    try:
                        lower, upper = plp.layer_bounds(cfg(model, gb, card, T=512), b, mb)
                    except ValueError:
                        continue
                    mm = ml.MemoryModel(s, 64, 512)
                    want = [min(s["L"], mm.max_layers_that_can_fit(r, 4, b, mb, cap))
                            for r, cap in enumerate(ml.slice_mibs(list(gb)))]
                    self.assertEqual(upper, want)
                    self.assertEqual(lower, [1, 1, 1, 1])

    def test_nothing_fits(self):
        with self.assertRaises(ValueError):
            plp.layer_bounds(cfg("mistral_24b", (20, 10, 5, 5), T=512), 64, 2)

    def test_all_splits(self):
        got = plp.all_splits(14, [1, 1, 1, 0], [10, 6, 5, 3])
        want = [[a, b, c, d] for a in range(1, 11) for b in range(1, 7)
                for c in range(1, 6) for d in range(0, 4) if a + b + c + d == 14]
        self.assertEqual(got, want)


@unittest.skipUnless(HAVE_PULP, "PuLP not installed")
class Milp(unittest.TestCase):
    CASES = [
        ("vicuna_7b", (20, 10, 5, 5), "A100-40GB", 32, 8),
        ("vicuna_7b", (20, 10, 5, 5), "A100-40GB", 64, 2),
        ("qwen_7b", (20, 10, 5, 5), "A100-40GB", 16, 8),
        ("mistral_24b", (40, 20, 10, 10), "A100-80GB", 64, 2),
        ("vicuna_13b", (40, 20, 10, 10), "A100-80GB", 16, 2),
        ("vicuna_7b", (20, 10, 10), "A100-40GB", 32, 16),  # three ranks
        ("mistral_7b", (40, 20, 10, 10), "A100-80GB", 8, 2),
    ]

    def test_matches_brute_force(self):
        for model, gb, card, b, mb in self.CASES:
            c = cfg(model, gb, card)
            split, obj = plp.optimize_placement(c, b, mb)
            best, best_ms, tried = plp.brute_force(c, b, mb)
            with self.subTest(model=model, gb=gb, b=b, mb=mb):
                self.assertGreater(tried, 1)
                self.assertLess(abs(obj - best_ms) / best_ms, 1e-7)  # objective, not split: ties
                self.assertAlmostEqual(plp.evaluate(split, plp.prepare(c, b, mb, 8), c), obj,
                                       delta=1e-6 * obj)

    def test_probe_sets_with_live_gap(self):
        for model, gb, card, setname, b, mb in (("vicuna_7b", (20, 10, 5, 5), "A100-40GB", "mig5", 32, 8),
                                                ("qwen_14b", (40, 20, 10, 10), "A100-80GB", "mig-s-1-gpu0", 16, 4)):
            c = cfg(model, gb, card, constants=dict(hc.CONSTANTS[setname], gap_mode="live"))
            split, obj = plp.optimize_placement(c, b, mb)
            best, best_ms, _ = plp.brute_force(c, b, mb)
            with self.subTest(model=model):
                self.assertLess(abs(obj - best_ms) / best_ms, 1e-7)

    def test_head_only_last_rank(self):
        c = cfg("qwen_7b", min_last_rank_layers=0)
        split, obj = plp.optimize_placement(c, 8, 4)
        best, best_ms, _ = plp.brute_force(c, 8, 4)
        self.assertLess(abs(obj - best_ms) / best_ms, 1e-7)
        self.assertEqual(sum(split), 28)


class ComposedFromPrimitives(unittest.TestCase):
    """Slices holding probe primitives: every GPU time is composed from them (layer_ops), and the
    launches are counted from the same kernel lists."""

    def test_terms_per_rank(self):
        shape = ml.REFERENCE_SHAPES["vicuna_7b"]
        steps = plp.prepare(cfg(constants=PROBED), 16, 8, 8)
        launch_ms = PROBED["launch_us"] * 1e-3
        for (_, t, _), seq, ctx in ((steps[0], 64, 64), (steps[1], None, 64 + (1 + 15 // 8) / 2 - 1)):
            for rank, gb in enumerate((20, 10, 5, 5)):
                p = PROBED["slices"][gb]
                layer = plp.layer_ops.layer_us(plp.layer_ops.layer_ops_from_shape(shape, 8, ctx, seq), p)
                extras = plp.layer_ops.extras_from_shape(shape, 8, ctx, seq)
                roles = ["rotary"] + ["embed"] * (rank == 0) + (["clone"] if rank < 3 else ["head"])
                fixed = [plp.layer_ops.layer_us(extras[role], p) for role in roles]
                with self.subTest(prefill=seq, rank=rank):
                    self.assertAlmostEqual(t[f"Cg{rank}"][0], layer[0] * 1e-3, places=12)
                    self.assertAlmostEqual(t[f"Cg{rank}"][1], sum(f[0] for f in fixed) * 1e-3, places=12)
                    self.assertEqual(round(t[f"Lc{rank}"][0] / launch_ms), 42 if seq else 40)
                    calls = sum(f[2] for f in fixed) + 2 + 2 * (rank < 3)  # + timing events, send queue calls
                    self.assertAlmostEqual(t[f"Lc{rank}"][1], calls * launch_ms, places=12)
        decode, act = steps[1][1], 8 * 4096 * 2
        p20, p10 = PROBED["slices"][20], PROBED["slices"][10]
        self.assertAlmostEqual(decode["D0"][1], (p20["d2h_fixed_us"] + act / p20["d2h_rate"] * 1e6) * 1e-3)
        recv_s = (act / PROBED["shm_to_pinned_bw"] + (p10["h2d_fixed_us"] + act / p10["h2d_rate"] * 1e6) * 1e-6
                  + PROBED["launch_us"] * 1e-6 + PROBED["handshake_ack_us"] * 0.5e-6)
        self.assertAlmostEqual(decode["RECV1"][1], recv_s * 1e3)

    def test_loaded_slowdown_in_the_ilp_only(self):
        """A slice's concurrency factors (probe v6) scale the ILP's composed GPU time per op kind;
        layer_us composes alone unless asked (step 3)."""
        conc = dict(factors=dict(gemm=1.10, attention=1.20, small=1.30))
        loaded = dict(PROBED, slices={gb: dict(p, concurrency=conc) for gb, p in PROBED["slices"].items()})
        shape, p = ml.REFERENCE_SHAPES["vicuna_7b"], PROBED["slices"][20]
        ops = plp.layer_ops.layer_ops_from_shape(shape, 8, 64)
        alone = plp.layer_ops.layer_us(ops, p)[1]
        want = sum(us * {"gemm": 1.10, "kv_append": 1.10, "attention": 1.20}.get(kind, 1.30) for kind, us in alone.items())
        self.assertAlmostEqual(plp.layer_ops.layer_us(ops, dict(p, concurrency=conc))[0], sum(alone.values()))
        self.assertAlmostEqual(plp.layer_ops.layer_us(ops, dict(p, concurrency=conc), loaded=True)[0], want)
        t_alone = plp.prepare(cfg(constants=PROBED), 16, 8, 8)[1][1]
        t_loaded = plp.prepare(cfg(constants=loaded), 16, 8, 8)[1][1]
        self.assertGreater(t_loaded["Cg0"][0], 1.09 * t_alone["Cg0"][0])
        self.assertEqual(t_loaded["Lc0"], t_alone["Lc0"])  # launches are CPU work: unchanged

    def test_missing_kv_head_count_names_it(self):
        """A KV-head count the probe set has no kv_append fit for stops with a message naming it
        (it used to end in a bare KeyError: 'kv_append_fixed_us')."""
        p = fake_primitives(1.0)
        op = [("kv_append", dict(mb=4, kv=16, L=100, d=128, bytes=4 * 4 * 16 * 101 * 128))]
        with self.assertRaises(KeyError) as e:
            plp.layer_ops.layer_us(op, p)
        self.assertIn("16 KV heads", str(e.exception))
        self.assertIn("[4, 8, 32, 40]", str(e.exception))
        self.assertGreater(plp.layer_ops.layer_us([("kv_append", dict(op[0][1], kv=32))], p)[0], 0)
        # measured points without a fitted rate are still used, not rejected
        pts = [dict(mb=mb, L=L, us=3.0) for mb in (1, 8) for L in (64, 512)]
        p_pts = dict(p, gemm_decode_points=[], kv_append_points=pts)
        self.assertAlmostEqual(plp.layer_ops.layer_us(op, p_pts)[0], 3.0)

    def test_gemms_are_weight_streaming(self):
        """With every primitive but the decode GEMM free, a decode layer is its weights over the GEMM
        rate: the same bytes as memory_limits counts."""
        prims = {k: 0.0 if k.endswith("_fixed_us") else 1e30 for k in fake_primitives(1.0)}
        prims["gemm_decode_rate"] = 6e11
        for model in ("vicuna_7b", "qwen_7b"):
            shape = ml.REFERENCE_SHAPES[model]
            us = plp.layer_ops.layer_us(plp.layer_ops.layer_ops_from_shape(shape, 4, 300), prims)[0]
            self.assertAlmostEqual(us * 1e-6, weight_bytes(shape) / 6e11, delta=1e-12)

class ProbeConstants(unittest.TestCase):
    """probe_constants.py: a box's probe folder -> probe_sets/<box>.json."""

    def test_folder_to_probe_set(self):
        """A box's probe folder -> a set with every fit and the first pass's points (time + shape),
        written as JSON and read back with int keys, as hardware_constants.py loads it."""
        import json
        import probe_constants as pc
        cpu = {k: dict(median=float(PROBED[k]), spread=0.01, windows=[float(PROBED[k])])
               for k in pc.CPU_KEYS if k not in ("kernels_per_layer", "rotary_kernels")}
        cpu.update(kernels_per_layer=40, rotary_kernels=9, host=dict(cpu="test", governor="performance"))
        point = dict(units=33554432, us=59.4, method="kernel", residual=0.01, N=4096, K=4096, M=1, replays_us=[59.4])
        mig = [dict(fake_primitives(scale), gb=gb, profile=f"{g}g.{gb}gb", gemm_decode_points=[point],
                    repeat=fake_primitives(scale), validation={})
               for gb, g, scale in ((20, 3, 1.0), (10, 2, 0.5), (5, 1, 0.25))]
        with tempfile.TemporaryDirectory() as d:
            for name, obj in (("constants_cpu", cpu), ("constants_mig", mig)):
                with open(f"{d}/{name}.json", "w") as f:
                    json.dump(obj, f)
            consts = pc.from_probes(d)
            pc.save(consts, f"{d}/box.json")
            back = pc.load(f"{d}/box.json")
        trimmed = dict(units=33554432, us=59.4, N=4096, K=4096, M=1)  # raw extras dropped
        self.assertEqual(consts["slices"][10], dict(fake_primitives(0.5), gemm_decode_points=[trimmed]))
        self.assertEqual((consts["kernels_per_layer"], consts["launch_us"]), (40, PROBED["launch_us"]))
        self.assertEqual(back, consts)  # the JSON round trip, keys and all


if __name__ == "__main__":
    unittest.main()
