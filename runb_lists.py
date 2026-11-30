"""
P3 Run B (Mistral-7B, then Qwen2.5-7B, on mig5): the split lists for step 2 (refinement) and step 3 (confirmation),
built from measured data by the rules fixed in TO-DO.md on 2026-11-27, before any Run B data was
opened. Writes a split-list module (ALL = {pair: [splits]}) for clock_study.sh (SPLIT_MODULE,
VALIDATE_KIND="all") and prints, per pair, counts and the split lists only: never a latency.

Step 2, per pair, candidates not measured yet that fit in memory (each unique split once):
  (a) every one-layer move and the rank 2 <-> rank 3 swap of each split within 3% of the pair's best
      in step 1;
  (b) every one-layer move of the frozen graph ILP pick (k = 1; for Qwen each frozen version's pick);
  (a) + (b) capped at 25, sorted by (fastest step-1 latency among the candidate's parents, then the
  split as a tuple); then (c) the frozen picks and baselines not measured yet, always.
Step 3, per pair: every split within 3% of the best after steps 1-2 (median over its runs), plus the
frozen graph pick, the GPipe pick and the rule baselines that were measured. The same set is the
3rd-run set when runb_noise_check.py flags a pair.

Models (MODELS): mistral_7b (picks frozen 2026-11-26, below) and qwen_7b (picks from qwen7b_picks.py,
written by qwen7b_freeze.py before Qwen's step-1 data is opened). The rules are the same for both.

Edit CONFIG in main(), then:  .venv/bin/python runb_lists.py
"""

import csv
import glob
import json
import os
import statistics

import importlib

import memory_limits

PAIRS = [(8, 4), (16, 8), (32, 16), (8, 2), (16, 4), (32, 8), (16, 2), (32, 4), (32, 2)]
SLICE_GB = [20, 10, 5, 5]
LAYERS = 32

# Frozen 2026-11-26 (mig_pp/milp/SCORING.md, "Pre-registered: Mistral-7B"; tests/test_frozen_picks.py).
GRAPH_PICK = {(8, 4): (27, 3, 1, 1), (16, 8): (27, 3, 1, 1), (32, 16): (26, 4, 1, 1),
              (8, 2): (19, 9, 3, 1), (16, 4): (19, 9, 3, 1), (32, 8): (20, 8, 3, 1),
              (16, 2): (16, 9, 4, 3), (32, 4): (17, 9, 4, 2), (32, 2): (16, 9, 4, 3)}
GPIPE_PICK = {(8, 4): (20, 10, 1, 1), (16, 8): (20, 10, 1, 1), (32, 16): (20, 10, 1, 1),
              (8, 2): (16, 9, 3, 4), (16, 4): (18, 10, 1, 3), (32, 8): (18, 10, 3, 1),
              (16, 2): (16, 9, 3, 4), (32, 4): (16, 9, 3, 4), (32, 2): (16, 9, 3, 4)}
RULE_BASELINES = [(8, 8, 8, 8), (14, 9, 5, 4), (16, 8, 4, 4)]  # even, GPC 3:2:1:1, memory 4:2:1:1

# per model: layers, file-name stem, rule baselines, where its frozen picks come from, the step-name
# prefix of each step's export (clock_study.sh writes them; a wrong export is refused), the 3rd-run preset
MODELS = {
    "mistral_7b": dict(layers=32, stem="mistral7b", baselines=RULE_BASELINES, picks_module=None,
                       prefix={1: "mistral7b_clock_", 2: "mistral7b_s2_", 3: "mistral7b_s3_"},
                       rerun_preset="runB_step3_rerun"),
    # The same rule (s1_lists.baselines(28)). The memory model rejects even [7,7,7,7] and GPC [12,8,4,4]
    # at all 9 pairs (rank 3's 5GB slice beside the 152k-vocab head): they are never run; in the paper
    # they are "predicted infeasible", not measured OOMs. Memory [14,7,4,3] fits at all 9.
    "qwen_7b": dict(layers=28, stem="qwen7b", baselines=[(7, 7, 7, 7), (12, 8, 4, 4), (14, 7, 4, 3)],
                    picks_module="qwen7b_picks", prefix={1: "qwen7b_s1_", 2: "qwen7b_s2_", 3: "qwen7b_s3_"},
                    rerun_preset="qwen_step3_rerun"),
}


def layer_problems(data, layers, label):
    """Measured splits whose layer total is not the model's: the export is another model's."""
    bad = sorted({(pair, s) for pair, d in data.items() for s in d if sum(s) != layers})
    return [f"{label}: {len(bad)} measured splits do not sum to {layers} layers (another model's export?), "
            f"e.g. {bad[0][0]} {list(bad[0][1])}"] if bad else []


def frozen(model):
    """(graph picks, gpipe picks): [{pair: split}, ...] per frozen version (primary first), tuples.
    Mistral: its one frozen version. Qwen: qwen7b_picks.py's GRAPH / GPIPE, plus GRAPH_V1 / GPIPE_V1 /
    GRAPH_V2 / GPIPE_V2 when present (each version's picks get measured)."""
    if MODELS[model]["picks_module"] is None:
        return [GRAPH_PICK], [GPIPE_PICK]
    try:
        mod = importlib.import_module(MODELS[model]["picks_module"])
    except ImportError:
        raise SystemExit(f"NO LIST WRITTEN: {MODELS[model]['picks_module']}.py is missing (run the freeze first)")
    if not getattr(mod, "GRAPH", None) or not getattr(mod, "GPIPE", None):
        raise SystemExit(f"NO LIST WRITTEN: {MODELS[model]['picks_module']}.py lacks GRAPH or GPIPE")
    graph, gpipe = [mod.GRAPH], [mod.GPIPE]
    for v in ("V1", "V2"):
        if hasattr(mod, "GRAPH_" + v) != hasattr(mod, "GPIPE_" + v):
            raise SystemExit(f"NO LIST WRITTEN: {MODELS[model]['picks_module']}.py has only one of GRAPH_{v} / GPIPE_{v}")
        if hasattr(mod, "GRAPH_" + v):
            graph.append(getattr(mod, "GRAPH_" + v))
            gpipe.append(getattr(mod, "GPIPE_" + v))
    tup = lambda ts: [{tuple(p): tuple(x) for p, x in t.items()} for t in ts]
    return tup(graph), tup(gpipe)


def fixed_for(spec, pair):
    """Every frozen pick (graph, then GPipe, each version) and the rule baselines, once each, in order."""
    out = []
    for s in [t[pair] for t in spec["graph"]] + [t[pair] for t in spec["gpipe"]] + list(spec["baselines"]):
        if s not in out:
            out.append(s)
    return out


def spec_for(model):
    graph, gpipe = frozen(model)
    return dict(MODELS[model], model=model, graph=graph, gpipe=gpipe)


def last_run_block(export):
    """[(step, run dir)] of the last '# run' block in an export's investigation_runs.txt."""
    blocks = []
    with open(os.path.join(os.path.expanduser(export), "investigation_runs.txt")) as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith("# run"):
            blocks.append([])
        elif line.strip() and not line.startswith("#") and blocks:
            step, run_dir = line.split()[:2]
            blocks[-1].append((step, run_dir))
    if not blocks or not blocks[-1]:
        raise SystemExit(f"{export}: no steps after the last '# run' line")
    return blocks[-1]


def read_rows(export, run_dir):
    """All result rows of one oracle (any model folder under gpu0)."""
    files = glob.glob(os.path.join(os.path.expanduser(export), run_dir, "gpu*", "*", "mig_benchmark_results.csv"))
    if len(files) != 1:
        raise SystemExit(f"{export}/{run_dir}: expected one mig_benchmark_results.csv, found {len(files)}")
    with open(files[0]) as f:
        return list(csv.DictReader(f))


def prefix_problems(export, prefix):
    """Step names of the export's last run block that do not start with prefix (wrong phase)."""
    return [f"{export}: step {step} does not start with {prefix}"
            for step, _ in last_run_block(export) if not step.startswith(prefix)]


def manifest_problems(export, expected_pairs, prefix, passes=1):
    """Problems with an export's last run block: every step name starts with prefix (e.g.
    "mistral7b_s3_"), no run directory twice, exactly `passes` oracles per expected pair (1 for the
    Run B steps, 2 for the Vicuna top-up)."""
    problems, dirs, per_pair = [], [], {}
    for step, run_dir in last_run_block(export):
        if not step.startswith(prefix):
            problems.append(f"step {step} does not start with {prefix}")
        dirs.append(run_dir)
        pairs = {(int(r["batch_size"]), int(r["microbatch_size"])) for r in read_rows(export, run_dir)}
        for pair in pairs:
            per_pair[pair] = per_pair.get(pair, 0) + 1
    problems += [f"run directory {d} listed {dirs.count(d)} times" for d in sorted(set(dirs)) if dirs.count(d) > 1]
    problems += [f"pair {p}: {per_pair.get(p, 0)} oracles, want {passes}" for p in expected_pairs
                 if per_pair.get(p, 0) != passes]
    problems += [f"pair {p}: not expected" for p in per_pair if p not in expected_pairs]
    return problems


def load(export):
    """{pair: {split: [latency ms]}} from the 'ok' rows of the export's last run block."""
    out = {}
    for _, run_dir in last_run_block(export):
        for r in read_rows(export, run_dir):
            if r["status"] != "ok":
                continue
            pair = (int(r["batch_size"]), int(r["microbatch_size"]))
            out.setdefault(pair, {}).setdefault(tuple(json.loads(r["split"])), []).append(float(r["total_latency_ms"]))
    return out


def merge(*datasets):
    out = {}
    for d in datasets:
        for pair, splits in d.items():
            for s, lats in splits.items():
                out.setdefault(pair, {}).setdefault(s, []).extend(lats)
    return out


def one_layer_moves(split):
    """Every split one layer away (one layer from rank i to rank j), every rank >= 1 layer."""
    out = []
    for i in range(len(split)):
        for j in range(len(split)):
            if i != j and split[i] > 1:
                s = list(split)
                s[i] -= 1
                s[j] += 1
                out.append(tuple(s))
    return out


def swap_23(split):
    return (split[0], split[1], split[3], split[2])


def fits(mm, split, pair, layers=LAYERS):
    return all(x >= 1 for x in split) and sum(split) == layers and not mm.oom_ranks(list(split), *pair, SLICE_GB)


def group(med, pct):
    """Splits within pct% of the best median."""
    best = min(med.values())
    return [s for s, v in med.items() if v <= best * (1 + pct / 100)]


def step2_list(mm, measured, pair, pct, cap, spec=None):
    spec = spec or spec_for("mistral_7b")
    med = {s: statistics.median(v) for s, v in measured.items()}
    parents = {}  # candidate -> fastest parent latency
    for p in group(med, pct):
        for c in one_layer_moves(p) + [swap_23(p)]:
            parents[c] = min(parents.get(c, float("inf")), med[p])
    for pick in dict.fromkeys(t[pair] for t in spec["graph"]):
        for c in one_layer_moves(pick):
            parents[c] = min(parents.get(c, float("inf")), med.get(pick, float("inf")))
    cands = sorted((v, c) for c, v in parents.items() if c not in med and fits(mm, c, pair, spec["layers"]))
    chosen = [c for _, c in cands[:cap]]
    baselines = [s for s in list(spec["baselines"]) + [t[pair] for t in spec["gpipe"]] + [t[pair] for t in spec["graph"]]
                 if s not in med and s not in chosen and fits(mm, s, pair, spec["layers"])]
    baselines = list(dict.fromkeys(baselines))
    for s in baselines:
        if s not in chosen:
            chosen.append(s)
    return chosen, len(cands), baselines


def step3_list(mm, measured, pair, pct, spec=None):
    spec = spec or spec_for("mistral_7b")
    med = {s: statistics.median(v) for s, v in measured.items()}
    out = sorted(group(med, pct))
    for s in fixed_for(spec, pair):
        if s in med and s not in out:
            out.append(s)
    return out


def step2_pairs_of(spec):
    """The pairs the model's step-2 module lists (its step 2 ran exactly these), in PAIRS order."""
    mod = importlib.import_module(f"{spec['stem']}_step2_split_order")
    return [p for p in PAIRS if p in mod.ALL and mod.ALL[p]]


def write_module(path, lists, header):
    """ALL = {pair: splits}; a pair with no splits is left out (clock_study.sh rejects empty lists,
    and VALIDATE="module" runs exactly the pairs listed)."""
    with open(path, "w") as f:
        f.write(f'"""{header}"""\n\n')
        f.write("ALL = {\n")
        for pair in [p for p in PAIRS if lists[p]]:
            f.write(f"    {pair}: {[list(s) for s in lists[pair]]},\n")
        f.write("}\n")


def main(config=None):
    CONFIG = config or dict(
        model="mistral_7b",  # or "qwen_7b" (picks: qwen7b_picks.py); step-name prefixes follow from it (MODELS)
        step=2,  # 2: refinement list from step 1; 3: confirmation list from steps 1 + 2
        step1="~/Desktop/AP/logs/mig5_p3_runB_step1",  # export of step 1 (Qwen: its own export folder)
        step2="~/Desktop/AP/logs/mig5_p3_runB_step2",  # export of step 2 (step 3 only)
        group_pct=3.0,
        cap=25,
        out_dir=os.path.dirname(os.path.abspath(__file__)),
    )
    c = CONFIG
    model = c.get("model", "mistral_7b")
    spec = spec_for(model)
    mm = memory_limits.MemoryModel(memory_limits.REFERENCE_SHAPES[model])
    # No list from the wrong inputs: step 1 (and step 2) must be the model's own phase (prefix from the
    # model, never from CONFIG), one oracle per pair, different folders, every split the model's layer
    # count; for step 3 every frozen pick and every baseline that fits must be measured.
    pre = spec["prefix"]
    problems = [f"CONFIG {k}={c[k]!r} is not {model}'s {pre[i]!r}" for i, k in ((1, "step1_prefix"), (2, "step2_prefix"))
                if c.get(k) not in (None, pre[i])]
    problems += manifest_problems(c["step1"], PAIRS, pre[1])
    if c["step"] == 3:
        # step 2 ran only the pairs its module lists (a pair with no new split is left out)
        step2_pairs = step2_pairs_of(spec)
        problems += manifest_problems(c["step2"], step2_pairs, pre[2])
        if os.path.realpath(os.path.expanduser(c["step1"])) == os.path.realpath(os.path.expanduser(c["step2"])):
            problems.append("step 1 and step 2 are the same export folder")
    data = load(c["step1"]) if c["step"] == 2 else merge(load(c["step1"]), load(c["step2"]))
    problems += layer_problems(load(c["step1"]), spec["layers"], "step 1")
    if c["step"] == 3:
        problems += layer_problems(load(c["step2"]), spec["layers"], "step 2")
    problems += [f"pair {p}: no ok rows" for p in PAIRS if p not in data]
    if c["step"] == 3:
        for pair in PAIRS:
            need = [s for s in fixed_for(spec, pair) if fits(mm, s, pair, spec["layers"])]
            absent = [list(s) for s in need if s not in data.get(pair, {})]
            if absent:
                problems.append(f"pair {pair}: frozen picks / baselines never measured: {absent}")
    if problems:
        raise SystemExit("NO LIST WRITTEN, inputs are not right:\n  " + "\n  ".join(problems))
    lists = {}
    for pair in PAIRS:
        if c["step"] == 2:
            lists[pair], n_cands, baselines = step2_list(mm, data[pair], pair, c["group_pct"], c["cap"], spec)
            print(f"{pair}: {len(lists[pair])} splits ({min(n_cands, c['cap'])} of {n_cands} refinement "
                  f"candidates, {len(baselines)} baselines): {[list(s) for s in lists[pair]]}")
        else:
            lists[pair] = step3_list(mm, data[pair], pair, c["group_pct"], spec)
            print(f"{pair}: {len(lists[pair])} splits: {[list(s) for s in lists[pair]]}")
    name = f"{spec['stem']}_step{c['step']}_split_order"
    path = os.path.join(c["out_dir"], name + ".py")
    write_module(path, lists, f"Run B step {c['step']} split lists, written by runb_lists.py (rules: TO-DO.md).")
    total = sum(len(v) for v in lists.values())
    print(f"\nwrote {path}: {total} splits over {sum(1 for p in PAIRS if lists[p])} pairs. clock_study.sh: SPLIT_MODULE=\"{name}\", "
          f"VALIDATE_KIND=\"all\", EXPECT_SPLITS=\"\" (lists differ per pair), EXPECT_LAYERS={spec['layers']}")


if __name__ == "__main__":
    main()
