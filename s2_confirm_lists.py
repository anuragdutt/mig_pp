"""S2 fresh-pair confirmation list: the second measurement the sealed pre-registration requires
(SCORING.md, "Then a second run of the 3% group and of every pick: v1, v1.1, the control and the
GPipe v1 pick, inside the 3% group or not (built on the box from the first run; no Mac step)").

Without this stage every fresh-pair split has one measurement, so there is no median over runs and
no regret that rests on two runs -- the Qwen numbers are not reportable as the protocol defines
them. Run it on the box right after `s_study.sh freshpair` finishes and its results are exported:

    python3 s2_confirm_lists.py --runs <export root> --picks picks.json
    ./s_study.sh confirm

Per pair the list is:
  - every version's pick: frozen v1 (and its other-GPU variant), control 1, control 2, v1.1, GPipe
    v1 -- whether or not the pick landed in the 3% group, because all four regrets must rest on two
    runs; a pick outside the group is exactly the case where the second run matters most
  - the 3% group: every split within 3% of the pair's best measured median

A split that the first run already measured twice is not run a third time. A pick the first run
never measured (it was dropped as infeasible, or --stop-at cut the pair short) cannot be confirmed
and is reported as missing rather than silently skipped.

Fresh-pair medians are read only to choose which splits to re-run. No ranking, score or constant
comes out of this file.
"""

import argparse
import collections
import csv
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import s2_lists  # noqa: E402

RUNS = os.path.expanduser("~/Desktop/AP/logs")
# Which export directory holds the first run. s_study.sh records every stage as "s1_<stage>"
# (s_study.sh:127) whatever the stage actually is, so the fresh pairs land in s1_run1/ under the
# current two-run schedule, and in s1_freshpair/ or s1_combined/ under the earlier ones. Hardcoding
# one of them meant the confirmation could not find the results it is built from -- twice: first
# with s2_freshpair, then again when the stage was renamed to run1 (review 2026-12-14). All
# candidates are read and merged; a stage that did not run contributes nothing.
STAGES = ("s1_run1", "s1_combined", "s1_freshpair", "s2_freshpair")
GROUP = 1.03  # "3% group": within 3% of the pair's best measured median
MODEL = s2_lists.MODEL
LANES = list(s2_lists.LANE_MODELS)  # 4 entries: s1_config builds one GPU lane per entry
GPU = 2  # every fresh pair ran on GPU 2 (s2_lists.LANE_JOBS); the confirmation stays on it


def read_fresh(runs, stages=STAGES, model=None):
    """{pair: {split: [latency s, ...]}} and the number of result files read.

    Only the fresh-pair model's rows are kept: in the combined stage the same export also holds
    GPUs 0/1/3's stage C results, which belong to other models and other pairs entirely."""
    model = model or MODEL
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    files = 0
    for stage in stages:
        for f in glob.glob(os.path.join(runs, stage, "runs", "*", "gpu*", "*", "mig_benchmark_results.csv")):
            if os.path.basename(os.path.dirname(f)).split("_", 1)[1] != model:
                continue
            files += 1
            with open(f) as fh:
                for r in csv.DictReader(fh):
                    if r["status"] != "ok":
                        continue
                    out[(int(r["batch_size"]), int(r["microbatch_size"]))][r["split"]].append(
                        float(r["total_latency_ms"]) / 1000)
    if not files:
        raise SystemExit(f"no {model} result CSVs under any of "
                         + ", ".join(os.path.join(runs, s) for s in stages)
                         + "; pass --runs (the confirmation is built from the first run, so it "
                           "cannot be built before it)")
    return out, files


def parse_split(s):
    return [int(x) for x in s.strip("[]() ").replace(",", " ").split()]


def every_pick(pair, extra):
    """[(split, tag)] -- the picks of all four versions plus GPipe v1, in scoring order."""
    out = [(s2_lists.V1[pair], "v1")]
    if pair in s2_lists.V1_GPU_VARIANT:
        out.append((s2_lists.V1_GPU_VARIANT[pair], "v1 (other GPUs)"))
    for name in s2_lists.VERSIONS + s2_lists.OPTIONAL:
        p = extra.get(name, {}).get(f"{pair[0]},{pair[1]}")
        if p:
            out.append((p, name))
    out.append((s2_lists.GPIPE[pair], "gpipe"))
    return out


def list_for_pair(pair, splits, extra):
    """(chosen [(split, tag)], thirds skipped, picks the first run never measured)."""
    med = {s: statistics.median(v) for s, v in splits.items()}
    best = min(med.values())
    key_of = {tuple(parse_split(s)): s for s in med}
    chosen, why, missing = [], {}, []

    def add(key, tag):
        if key is None or key in why:
            return
        why[key] = tag
        chosen.append(key)

    # the picks first: they carry the acceptance criteria, and --stop-at cuts from the end
    for pick, tag in every_pick(pair, extra):
        key = key_of.get(tuple(pick))
        if key is None:
            missing.append((pick, tag))  # never measured in the first run: no second run to give it
        else:
            add(key, tag)
    for s, v in sorted(med.items(), key=lambda kv: kv[1]):
        if v <= best * GROUP:
            add(s, "3% group")

    keep = [s for s in chosen if len(splits[s]) < 2]  # already twice measured: no third run
    out = [(parse_split(s), why[s]) for s in keep]
    # v1.2's one-layer moves that run 1 did not measure (s2_lists.py leaves them to run 2): without
    # them v1.2's regret would be taken against a list built around v1's picks. First run, after the
    # confirmations.
    v12 = extra.get("v12", {}).get(f"{pair[0]},{pair[1]}")
    if v12:
        mm = s2_lists.ml.MemoryModel(s2_lists.ml.REFERENCE_SHAPES[s2_lists.MODEL], s2_lists.SEQ_LEN, s2_lists.MAX_NEW)
        out += [(list(n), "v1.2 move") for n in s2_lists.neighbours(v12)
                if n not in key_of and s2_lists.fits(n, *pair, mm)]
    return out, len(chosen) - len(keep), missing


def build(data, extra):
    lists, report = {}, []
    for pair in s2_lists.PAIRS:
        if pair not in data:
            report.append((pair, [], 0, [], None, None))
            continue
        chosen, thirds, missing = list_for_pair(pair, data[pair], extra)
        lists[pair] = [s for s, _ in chosen]
        med = [statistics.median(v) for v in data[pair].values()]
        report.append((pair, chosen, thirds, missing, len(data[pair]), min(med)))
    return lists, report


def write_module(lists, path, files):
    order = [p for p in s2_lists.PAIRS if p in lists]  # cheapest pair first, as the first run ran them
    with open(path, "w") as f:
        f.write('"""S2 fresh-pair confirmation splits, written by s2_confirm_lists.py '
                "(%d fresh-pair result files read).\n\n"
                "The second measurement SCORING.md requires of every fresh-pair split that is scored:\n"
                "all four versions' picks and the GPipe pick, in the 3%% group or not, plus the 3%% group\n"
                "itself. All on GPU 2, the GPU the first run used, cheapest pair first.\n"
                'First-run medians chose the splits; no ranking or constant comes from them."""\n\n'
                % files)
        f.write("LANES = %r\n\n" % (LANES,))
        f.write("ALL = {\n    %r: {\n" % MODEL)
        for pair in order:
            f.write("        (%d, %d): %s,\n" % (pair[0], pair[1], lists[pair]))
        f.write("    },\n}\n\nLANE_JOBS = [\n")
        for gpu in range(len(LANES)):
            jobs = [(MODEL, p) for p in order] if gpu == GPU else []
            f.write("    %s,  # GPU %d\n" % (jobs, gpu))
        f.write("]\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=RUNS, help="export root holding %s/ (default %%(default)s)" % "/".join(STAGES))
    ap.add_argument("--picks", help="the picks.json the first run was built with (s2_picks.py)")
    ap.add_argument("--out", default=os.path.join(HERE, "s2_confirm_split_order.py"))
    a = ap.parse_args()

    extra = json.load(open(a.picks)) if a.picks else {}
    # The same 18-pick completeness check the first-run builder makes (s2_lists.py --picks). A short
    # picks file here silently confirms fewer versions than the protocol scores: dropping v1.1 took
    # the confirmation from 28 configs to 23 without a word, leaving v1.1's regret on one run
    # (review 2026-12-14). Run 2 is the last chance to measure these, so refuse instead.
    if a.picks:
        need = s2_lists.VERSIONS + tuple(v for v in s2_lists.OPTIONAL if v in extra)
        missing = [f"{v} {b},{mb}" for v in need
                   for b, mb in s2_lists.PAIRS if not extra.get(v, {}).get(f"{b},{mb}")]
        if missing:
            raise SystemExit("--picks is incomplete, refusing to build a confirmation that would "
                             f"leave versions on one run:\n  missing {len(missing)} of {len(need) * len(s2_lists.PAIRS)}: "
                             + ", ".join(missing)
                             + "\n\npass the same picks.json the first run was built with")
    else:
        raise SystemExit("--picks is required: without it only v1's and GPipe's picks are forced "
                         "into the list, and the other three versions are confirmed only where they "
                         "happen to fall in the 3% group. Pass the picks.json the first run used.")

    data, files = read_fresh(a.runs)
    lists, report = build(data, extra)

    total, gaps = 0, []
    for pair, chosen, thirds, missing, measured, best in report:
        if measured is None:
            print(f"({pair[0]:2d},{pair[1]:2d}): NOT MEASURED in the first run; no confirmation built")
            gaps.append(f"pair {pair} absent from the first run")
            continue
        total += len(chosen)
        tags = collections.Counter(t for _, t in chosen)
        print(f"({pair[0]:2d},{pair[1]:2d}): {len(chosen):2d} splits  "
              + ", ".join(f"{k} {v}" for k, v in tags.items())
              + f"   (of {measured} measured, best {best:.1f} s"
              + (f"; {thirds} already measured twice, skipped)" if thirds else ")"))
        for pick, tag in missing:
            print(f"           MISSING {tag} pick {pick}: the first run never measured it, "
                  f"so it cannot get a second run")
            gaps.append(f"{tag} pick {pick} at {pair}")

    print(f"\n{total} configs on GPU {GPU}")
    if gaps:  # loud, but still written: a partial confirmation beats none, and the gaps are named
        print("\nWARNING: the confirmation is incomplete -- these are scored on one run only:\n  "
              + "\n  ".join(gaps))
    write_module(lists, a.out, files)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
