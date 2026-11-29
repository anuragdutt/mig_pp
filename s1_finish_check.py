"""
S1 finish check for one stage's run directory: is every split of every job there with status ok?
Counts only, never a latency (stage A stays sealed until the picks are frozen). Per job: the
runner's state, rows, distinct splits, ok, splits missing, unexpected, every non-ok row by status.
The job's splits must also be the module's list for its (model, pair[, part]), so a run of an
older list is caught. run_parallel.sh's "ok" counts processes; a config can still record OOM /
crash / timeout in the CSV.

Edit CONFIG in main(), then:  .venv/bin/python s1_finish_check.py   (exit 1 if anything is off)
"""

import collections
import csv
import glob
import importlib
import json
import os
import sys


def check(run_dir, module_name):
    mod = importlib.import_module(module_name)
    import s1_lists
    run_dir = s1_lists.resolve_run(run_dir)
    expected = {}  # (model, pair, part or None) -> splits
    for lane in mod.LANE_JOBS:
        for entry in lane:
            model, pair = entry[0], tuple(entry[1])
            part = entry[2] if len(entry) == 3 else None
            expected[(model, pair, part)] = mod.PARTS[part][model][pair] if part else mod.ALL[model][pair]
    seen, problems = collections.Counter(), 0
    for jpath in sorted(glob.glob(os.path.join(run_dir, "gpu*", "*", "job.json"))):
        d = os.path.dirname(jpath)
        with open(jpath) as f:
            job = json.load(f)
        model, pair = job["model_key"], tuple(job["batch_mb_pairs"][0])
        want = [list(s) for s in job["splits"]]
        match = [k for k, v in expected.items() if k[:2] == (model, pair) and [list(s) for s in v] == want]
        state = "?"
        if os.path.exists(os.path.join(d, "state")):
            with open(os.path.join(d, "state")) as f:
                state = f.read().strip()
        rows = []
        if os.path.exists(os.path.join(d, "mig_benchmark_results.csv")):
            with open(os.path.join(d, "mig_benchmark_results.csv")) as f:
                rows = list(csv.DictReader(f))
        splits = [tuple(json.loads(r["split"])) for r in rows]
        wrong_pair = sum((int(r["batch_size"]), int(r["microbatch_size"])) != pair for r in rows)
        ok = {s for s, r in zip(splits, rows) if r["status"] == "ok"}
        bad = collections.Counter(r["status"] for r in rows if r["status"] != "ok")
        wanted = {tuple(s) for s in want}
        missing, extra = wanted - set(splits), set(splits) - wanted
        good = (bool(match) and state == "ok" and not missing and not extra and not bad and not wrong_pair
                and len(rows) == len(wanted))
        for k in match:
            seen[k] += 1
        problems += not good
        print(f"{os.path.relpath(d, run_dir)} {model} {pair}: state {state}, rows {len(rows)}, distinct {len(set(splits))}, "
              f"ok {len(ok)} of {len(wanted)}" + ("" if match else ", NOT the module's list")
              + (f", missing {len(missing)}" if missing else "") + (f", unexpected {len(extra)}" if extra else "")
              + (f", not ok {dict(bad)}: {[list(s) for s in sorted(set(splits) - ok)]}" if bad else "")
              + (f", {wrong_pair} rows say another pair" if wrong_pair else "")
              + ("  OK" if good else "  CHECK"))
    for k in expected:
        if seen[k] != 1:
            print(f"module job {k[0]} {k[1]}{' ' + k[2] if k[2] else ''}: {seen[k]} job dirs, want 1  CHECK")
            problems += 1
    print("\nALL OK" if not problems else f"\n{problems} problem(s)")
    return problems


def main(config=None):
    CONFIG = config or dict(
        run_dir="~/Desktop/AP/logs/s1_stageA/runs/2*",  # the stage's run directory in its export (one)
        module="s1_stageA_split_order",  # s1_stageB_split_order for stage B
    )
    sys.exit(1 if check(CONFIG["run_dir"], CONFIG["module"]) else 0)


if __name__ == "__main__":
    main()
