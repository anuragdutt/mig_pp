"""S2 fresh-pair list builder: Qwen2.5-14B, the 6 pairs no box has measured (SCORING.md, sealed
2026-12-13). Writes s2_freshpair_split_order.py in the repo root.

The list per pair, exactly as the sealed pre-registration states it:
  - the pick of every version (frozen v1, control 1, control 2, v1.1), de-duplicated
  - the GPipe v1 pick
  - every one-layer move of the v1 and v1.1 picks, and their rank 2 <-> 3 swap
  - memory-proportional 4:2:1:1 where it fits
all filtered to >= 1 layer per rank and fitting in memory at that pair (memory_limits, 40/20/10/10).

Frozen v1's picks are in SCORING.md and are hardcoded below: they were fixed on 2026-12-02, before
any S2 data existed, and must not be recomputed. The other three versions' picks need S2's probe set,
which does not exist until the probe runs, so they are passed in with --picks on the box:

    python3 s2_lists.py                      # v1 only: the list that can be built before the lease
    python3 s2_lists.py --picks picks.json   # after the probe, folding in the other three versions

picks.json: {"control1": {"24,8": [33,10,4,1], ...}, "control2": {...}, "v11": {...}}

Run order inside a pair is cheapest-first so a --stop-at cut loses the least.
"""
import argparse
import json
import os
import sys

VERSIONS = ("control1", "control2", "v11")  # the sealed versions, always required with --picks
OPTIONAL = ("v12",)  # added 2026-12-14 (SCORING.md, "S2 v1.2"); required at every pair once present

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import memory_limits as ml  # noqa: E402

GB = [40, 20, 10, 10]
MODEL = "qwen_14b"
# s1_config.py: S1_LANES = list(LANES) and one GPU lane per entry. Four entries = four lanes; the
# model name is repeated because only GPU 2 runs jobs and the planner needs a lane per GPU.
LANE_MODELS = [MODEL, MODEL, MODEL, MODEL]
L = ml.REFERENCE_SHAPES[MODEL]["L"]  # 48 decoder layers
SEQ_LEN, MAX_NEW = 64, 512

# The 6 fresh pairs, cheapest first (Qwen-14B's own measured S1 medians interpolated to these pairs;
# timing only, no ranking is read from them).
PAIRS = [(24, 8), (48, 16), (24, 4), (48, 8), (24, 2), (48, 4)]

# Frozen v1's picks, SCORING.md "v1 picks on the fresh pairs" (computed 2026-12-02, before S2 data).
# (24,8) is GPU-dependent: GPU 2's pick is used here because Qwen's home lane is GPU 2; the other
# GPUs' variant is added to the list so the pick is measured wherever the pair runs.
V1 = {
    (24, 8): [33, 10, 4, 1],
    (48, 16): [33, 10, 4, 1],
    (24, 4): [25, 15, 6, 2],
    (48, 8): [25, 14, 6, 3],
    (24, 2): [23, 14, 7, 4],
    (48, 4): [23, 14, 7, 4],
}
V1_GPU_VARIANT = {(24, 8): [29, 13, 5, 1]}  # the same pick on GPUs 0/1/3 (SCORING.md "Across GPUs")

# GPipe v1's pick per pair, computed 2026-12-14 from the frozen v1 object and the S1 probe sets
# (gpipe_placement.optimize_placement, the same call s1_freeze.picks makes). Same on all 4 GPUs.
# An earlier draft put a flat [12,12,12,12] here as a placeholder: that is not GPipe's pick and does
# not even fit Qwen-14B at these pairs. The baseline must be the solver's answer, not an even split.
GPIPE = {
    (24, 8): [30, 16, 1, 1],
    (48, 16): [30, 16, 1, 1],
    (24, 4): [24, 14, 7, 3],
    (48, 8): [24, 13, 7, 4],
    (24, 2): [23, 13, 7, 5],
    (48, 4): [23, 13, 7, 5],
}
MEMORY_4211 = [int(round(L * w / 8)) for w in (4, 2, 1, 1)]  # 4:2:1:1 over 48 layers


def fits(split, batch, mb, mm):
    """>= 1 layer per rank, sums to L, and no rank predicted to OOM at this pair."""
    return (len(split) == 4 and sum(split) == L and all(x >= 1 for x in split)
            and not mm.oom_ranks(list(split), batch, mb, GB))


def neighbours(pick):
    """Every one-layer move between two ranks, plus the rank 2 <-> 3 swap."""
    out = []
    for i in range(4):
        for j in range(4):
            if i == j:
                continue
            s = list(pick)
            s[i] -= 1
            s[j] += 1
            out.append(tuple(s))
    s = list(pick)
    s[2], s[3] = s[3], s[2]
    out.append(tuple(s))
    return out


def list_for_pair(batch, mb, extra_picks):
    """The pair's splits, in run order: the picks first (they carry the acceptance criteria), then
    the neighbourhood, then the baselines. De-duplicated, keeping first appearance."""
    mm = ml.MemoryModel(ml.REFERENCE_SHAPES[MODEL], SEQ_LEN, MAX_NEW)
    picks, seen, dropped = [], set(), []

    def add(split, why, bucket):
        t = tuple(split)
        if t in seen:
            return
        seen.add(t)
        if fits(t, batch, mb, mm):
            bucket.append((list(t), why))
        else:
            dropped.append((list(t), why))

    v1 = V1[(batch, mb)]
    add(v1, "v1", picks)
    if (batch, mb) in V1_GPU_VARIANT:
        add(V1_GPU_VARIANT[(batch, mb)], "v1 (other GPUs)", picks)
    bases = [v1]
    for name in VERSIONS + OPTIONAL:
        p = extra_picks.get(name, {}).get(f"{batch},{mb}")
        if p:
            add(p, name, picks)
            if name == "v11":  # v1.2's one-layer moves run in run 2 (s2_confirm_lists.py): here they
                bases.append(p)  # would take run 1 from ~5.4 h to ~8 h, past the manual handoff
    add(GPIPE[(batch, mb)], "gpipe", picks)

    nbrs = []
    for base in bases:
        for n in neighbours(base):
            add(n, "neighbour", nbrs)

    base = []
    add(MEMORY_4211, "memory 4:2:1:1", base)
    return picks + nbrs + base, dropped


def build(extra_picks):
    out, report = {}, []
    for b, mb in PAIRS:
        splits, dropped = list_for_pair(b, mb, extra_picks)
        out[(b, mb)] = [s for s, _ in splits]
        report.append((b, mb, splits, dropped))
    return out, report


def write_module(lists, path, extra_picks):
    have = ", ".join(sorted(extra_picks)) or "v1 only"
    with open(path, "w") as f:
        f.write('"""S2 Qwen2.5-14B fresh-pair splits, written by s2_lists.py (%s).\n\n'
                "The 6 pairs of the sealed S2 pre-registration (SCORING.md), which no box has measured.\n"
                "Per pair: every version's pick, the GPipe pick, the one-layer moves and rank 2<->3 swap\n"
                "of the v1 and v1.1 picks, and memory 4:2:1:1 -- memory-filtered at that pair.\n"
                'Lane assignment: the 6 pairs spread over the 4 GPUs so no lane carries them all."""\n\n'
                % have)
        # one entry per GPU lane: s1_config builds len(LANES) lanes (see LANE_JOBS above)
        f.write("LANES = %r\n\n" % (LANE_MODELS,))
        f.write("ALL = {\n    '%s': {\n" % MODEL)
        for b, mb in PAIRS:
            f.write("        (%d, %d): %s,\n" % (b, mb, lists[(b, mb)]))
        f.write("    },\n}\n\n")
        f.write("LANE_JOBS = [\n")
        for gpu, jobs in enumerate(LANE_JOBS):
            f.write("    %s,  # GPU %d\n" % ([(MODEL, p) for p in jobs], gpu))
        f.write("]\n")


# Which lane runs which fresh pair.
#
# ALL 6 PAIRS ON GPU 2. Two reasons, both found by review on 2026-12-14 after an earlier draft spread
# them over GPUs 0/1/2:
#  1. s1_config.py builds one GPU lane per entry of the module's LANES (S1_LANES = list(LANES), and
#     _uuids() iterates range(len(S1_LANES))). A single-model module therefore gets ONE lane, the
#     planner only ever reads LANE_JOBS[0], and every job in LANE_JOBS[1:] is dropped without a word
#     -- the dry run still printed "check: OK" because the lost jobs never reached it. The earlier
#     draft scheduled 29 of 89 configs and silently lost 4 of the 6 pairs.
#  2. SCORING.md's frozen v1 picks for Qwen are GPU 2's. (24,8) differs by GPU ([33,10,4,1] on GPU 2,
#     [29,13,5,1] elsewhere), so running a pair on another GPU would score the sealed pick against a
#     split the protocol does not name.
# LANES keeps 4 entries so the planner builds 4 lanes; only GPU 2 carries jobs.
LANE_JOBS = [
    [],                                              # GPU 0: idle during the fresh-pair stage
    [],                                              # GPU 1: idle
    [(48, 4), (24, 4), (24, 2), (48, 8), (48, 16), (24, 8)],  # GPU 2: Qwen's home lane, all 6 pairs
    [],                                              # GPU 3: idle
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", help="JSON with control1 / control2 / v11 picks per pair")
    ap.add_argument("--out", default=os.path.join(HERE, "s2_freshpair_split_order.py"))
    a = ap.parse_args()

    extra = {}
    if a.picks:
        extra = json.load(open(a.picks))
        for name in extra:
            if name not in VERSIONS + OPTIONAL:
                raise SystemExit(f"--picks: unknown version {name!r}; expected control1/control2/v11, optionally v12")
        need = VERSIONS + tuple(v for v in OPTIONAL if v in extra)
        # Every version needs a pick at every pair, or the four-version comparison the sealed
        # pre-registration rests on is quietly reduced to whatever happened to be in the file.
        # An empty dict used to be accepted and produced v1's own 89-config list (review 2026-12-14).
        missing = [f"{v} {b},{mb}" for v in need
                   for b, mb in PAIRS if not extra.get(v, {}).get(f"{b},{mb}")]
        if missing:
            raise SystemExit("--picks is incomplete, refusing to build a list that would measure "
                             f"fewer versions than the protocol scores:\n  missing {len(missing)} of {len(need) * len(PAIRS)}: "
                             + ", ".join(missing))
        mm = ml.MemoryModel(ml.REFERENCE_SHAPES[MODEL], SEQ_LEN, MAX_NEW)
        bad = [f"{v} {b},{mb} {extra[v][f'{b},{mb}']}" for v in need
               for b, mb in PAIRS if not fits(tuple(extra[v][f"{b},{mb}"]), b, mb, mm)]
        if bad:
            raise SystemExit("--picks has splits that do not fit at their pair:\n  " + "\n  ".join(bad))
    else:
        print("no --picks: building v1's list only. Rebuild with --picks after the S2 probe,\n"
              "or the other three versions' picks are never measured.\n")

    lists, report = build(extra)
    total = 0
    for b, mb, splits, dropped in report:
        kinds = {}
        for _, why in splits:
            kinds[why] = kinds.get(why, 0) + 1
        total += len(splits)
        print(f"({b:2d},{mb:2d}): {len(splits):2d} splits  " +
              ", ".join(f"{k} {v}" for k, v in kinds.items()))
        for s, why in dropped:
            print(f"           dropped {s} ({why}): does not fit at this pair")
    print(f"\n{total} configs over {len(PAIRS)} pairs"
          + ("" if extra else "  (v1 only -- more once the other versions' picks are in)"))
    for gpu, jobs in enumerate(LANE_JOBS):
        n = sum(len(lists[p]) for p in jobs)
        print(f"  GPU {gpu}: {[f'{b},{mb}' for b, mb in jobs] or 'none'} = {n} configs")

    write_module(lists, a.out, extra)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
