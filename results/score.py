"""
Score the frozen picks (results/picks/) against the measurements (oracle_v2/): for every model and
(batch, microbatch) pair, the regret of the graph ILP v1 pick, the GPipe ILP pick and the three rule
baselines, then the regret distributions the paper reports.

Definitions
  measured latency of a split  median of total_latency_ms over its rows with status "ok"
  best                         the fastest measured split at that pair
  regret                       pick's measured latency / best's - 1 (a lower bound: the true best can
                               only be faster); a pick that was never measured has no regret
  baselines                    even 1:1:1:1, GPC 3:2:1:1, memory 4:2:1:1, scaled to the model's layers
                               (largest remainder, ties to the lower rank)
  p90                          nearest rank
  local optimum                the best split is a verified local optimum when every distinct one-layer
                               move and the rank 2 <-> 3 swap of it that fits in memory was measured and
                               is slower

Reads no ILP: picks are data. Torch- and PuLP-free. Edit CONFIG in main(), then:
    .venv/bin/python results/score.py
"""

import csv
import importlib
import json
import math
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "picks"), os.path.join(HERE, "..")]
import memory_limits as ml  # noqa: E402

NAMES = {"vicuna_7b": "Vicuna-7B", "mistral_7b": "Mistral-7B", "qwen_7b": "Qwen2.5-7B", "llama_7b": "Llama-2-7B",
         "vicuna_13b": "Vicuna-13B", "llama_13b": "Llama-2-13B", "qwen_14b": "Qwen2.5-14B",
         "mistral_24b": "Mistral-Small-24B"}
FAMILY = {"vicuna_7b": "vicuna", "mistral_7b": "mistral", "qwen_7b": "qwen", "llama_7b": "llama",
          "vicuna_13b": "vicuna", "llama_13b": "llama", "qwen_14b": "qwen", "mistral_24b": "mistral"}
METHODS = ("graph", "gpipe", "memory", "gpc", "even")
LABEL = {"graph": "v1", "gpipe": "GPipe ILP", "memory": "Memory 4:2:1:1", "gpc": "GPC 3:2:1:1", "even": "Even"}
LEVELS = (0.0, 1.0, 2.0, 3.0, 5.0, 10.0)


def scale(weights, layers):
    """weights scaled to `layers` layers: largest remainder, ties to the lower rank."""
    raw = [w * layers / sum(weights) for w in weights]
    out = [int(x) for x in raw]
    order = sorted(range(len(raw)), key=lambda i: (raw[i] - int(raw[i]), -i), reverse=True)
    for i in order[: layers - sum(out)]:
        out[i] += 1
    return out


def measured(oracle_csv):
    """{(batch, microbatch): {split: median ms}} over the rows with status "ok"."""
    runs = {}
    with open(oracle_csv) as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok":
                pair = (int(r["batch_size"]), int(r["microbatch_size"]))
                runs.setdefault(pair, {}).setdefault(tuple(json.loads(r["split"])), []).append(
                    float(r["total_latency_ms"]))
    return {pair: {s: statistics.median(v) for s, v in d.items()} for pair, d in runs.items()}


def neighbours(split):
    """Every one-layer move between two ranks, plus the rank 2 <-> 3 swap; the split itself excluded."""
    out = set()
    for i in range(4):
        for j in range(4):
            if i != j:
                s = list(split)
                s[i] -= 1
                s[j] += 1
                out.add(tuple(s))
    s = list(split)
    s[2], s[3] = s[3], s[2]
    out.add(tuple(s))
    out.discard(tuple(split))
    return out


def score_model(oracle_root, setup, model, picks):
    """[{pair, best, best_ms, local_optimum, unmeasured_neighbours, <method>: (split, regret % or None)}]"""
    shape = ml.REFERENCE_SHAPES[model]
    layers = shape["L"]
    memory = ml.MemoryModel(shape, 64, 512)
    rules = {"even": scale((1, 1, 1, 1), layers), "gpc": scale((3, 2, 1, 1), layers),
             "memory": scale((4, 2, 1, 1), layers)}
    data = measured(os.path.join(oracle_root, setup["oracle"], FAMILY[model], model + ".csv"))
    rows = []
    for pair, p in picks.items():
        med = data.get(pair)
        if not med:
            rows.append(dict(pair=pair, best=None))
            continue
        best = min(med, key=med.get)
        row = dict(pair=pair, best=list(best), best_ms=med[best])
        for method in METHODS:
            split = tuple(p[method] if method in ("graph", "gpipe") else rules[method])
            row[method] = (list(split), 100 * (med[split] / med[best] - 1) if split in med else None)
        fit = [s for s in neighbours(best)
               if min(s) >= 1 and not memory.oom_ranks(list(s), *pair, setup["slice_gb"])]
        row["unmeasured_neighbours"] = sum(s not in med for s in fit)
        row["local_optimum"] = all(s in med and med[s] > med[best] for s in fit)
        rows.append(row)
    return rows


def score_group(oracle_root, modules):
    """{model: score_model rows} over every model of the picks modules."""
    scored = {}
    for name in modules:
        mod = importlib.import_module(name)
        for model, picks in mod.PICKS.items():
            scored[model] = score_model(oracle_root, mod.SETUP, model, picks)
    return scored


def distribution(regrets):
    """(count, {level: pairs at or below}, median, mean, p90, worst) of a list of regrets in %."""
    if not regrets:
        return None
    xs = sorted(regrets)
    at = {lv: sum(x <= lv + 1e-9 for x in xs) for lv in LEVELS}
    p90 = xs[math.ceil(0.9 * len(xs)) - 1]
    return len(xs), at, statistics.median(xs), statistics.mean(xs), p90, xs[-1]


def regrets(rows, method):
    return [r[method][1] for r in rows if r.get("best") and r[method][1] is not None]


def dist_line(label, rows, method):
    d = distribution(regrets(rows, method))
    total = len(rows)
    if d is None:
        return f"| {label} | 0 / {total} | not measured | | | | | | | | | |"
    n, at, med, mean, p90, worst = d
    return (f"| {label} | {n} / {total} | " + " | ".join(str(at[lv]) for lv in LEVELS)
            + f" | {med:.2f}% | {mean:.2f}% | {p90:.2f}% | {worst:.2f}% |")


HEAD = ("| Method | Pairs measured | = 0 | <= 1% | <= 2% | <= 3% | <= 5% | <= 10% | Median | Mean | p90 | Worst |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|")


def per_pair_table(model, rows):
    print(f"\n{NAMES[model]}: per pair (regret vs the best measured split)")
    print(f"{'pair':9} {'best':18} {'best s':>8} " + " ".join(f"{LABEL[m]:>15}" for m in METHODS) + "  local opt")
    for r in rows:
        if not r.get("best"):
            print(f"{str(r['pair']):9} not measured")
            continue
        cells = [f"{r[m][1]:+.2f}%" if r[m][1] is not None else "not measured" for m in METHODS]
        lo = "yes" if r["local_optimum"] else f"no ({r['unmeasured_neighbours']} unmeasured)"
        print(f"{str(r['pair']):9} {str(r['best']):18} {r['best_ms'] / 1000:8.2f} "
              + " ".join(f"{c:>15}" for c in cells) + f"  {lo}")


def main():
    CONFIG = dict(
        oracle=os.path.join(HERE, "..", "oracle_v2"),
        # (title, the picks modules scored together)
        groups=[
            ("Fresh pairs, A100-SXM4-80GB 40/20/10/10", ["sxm4_fresh"]),
            ("S1, A100-SXM4-80GB 40/20/10/10", ["sxm4_s1"]),
            ("PCIe blind (Mistral-7B) + held-out (Qwen2.5-7B), A100-PCIE-40GB 20/10/5/5",
             ["pcie_mistral_7b", "pcie_qwen_7b"]),
            ("PCIe development model (Vicuna-7B), A100-PCIE-40GB 20/10/5/5", ["pcie_vicuna_7b"]),
            ("PCIe Llama-2-7B, INCOMPLETE ((32,4) never measured; not a test), A100-PCIE-40GB 20/10/5/5",
             ["pcie_llama_7b"]),
        ],
        per_pair=True,  # print every model's per-pair table
    )
    c = CONFIG
    for title, modules in c["groups"]:
        scored = score_group(c["oracle"], modules)
        everything = [r for rows in scored.values() for r in rows]
        print(f"\n## {title}\n")
        if c["per_pair"]:
            for model, rows in scored.items():
                per_pair_table(model, rows)
            print()
        print(HEAD)
        print(dist_line("**v1, all**", everything, "graph"))
        if len(scored) > 1:
            for model, rows in scored.items():
                print(dist_line(f"v1, {NAMES[model]}", rows, "graph"))
        for method in METHODS[1:]:
            print(dist_line(LABEL[method], everything, method))
        measured_pairs = [r for r in everything if r.get("best")]
        lo = sum(r["local_optimum"] for r in measured_pairs)
        print(f"\nbest split a verified local optimum: {lo} / {len(measured_pairs)} pairs")
        for model, rows in scored.items():
            v1 = regrets(rows, "graph")
            if len(v1) >= 2:
                in2 = sum(x <= 2.0 for x in v1)
                print(f"{NAMES[model]}: v1 in the 2% group {in2} / {len(v1)}, median {statistics.median(v1):.2f}%, "
                      f"worst {max(v1):.2f}%")


if __name__ == "__main__":
    main()
