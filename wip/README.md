# wip/: drafts not yet in the code (2026-11-26)

Saved from the 2026-11-25/26 chat so a new chat can pick them up. Nothing here is used by any run.

| File | What | Status |
|---|---|---|
| `graph_placement.sandbox.patch` | ILP kernel-boundary gap + pooled rank-0 variants | **Gap moved into `mig_pp/milp/graph_placement.py` (2026-11-26)** after Run A passed with it (`SCORING.md`); pinned by `tests/test_frozen_picks.py`. The pooled rank-0 variants (diagnostic, all worse) were left out. Kept here for reference only |
| `measure_common.sandbox.patch` | Probe v7.1 | **Moved into `mig_pp/milp/measure_common.py` (2026-11-26)**; see `mig_pp/milp/PROBES.md`, "Probe v7.1". Kept here for reference only |
| `s1_build_lists.py` | S1 phase-1 lists: memory-feasible space per pair, grid with endpoints, baselines; ordering audit; timing from oracle_v2 job logs | Draft for the open grid decision (current.md) |
| `score_ilp_vs_run17_max.py` | Scores ILP variants (no gap / queued / live) against run 17's max data | Run inside a sandbox copy with the patch applied |
| `analyse_32_16.py` | (32,16): measured vs predicted per split, error by rank-0 layers | Same |
| `score_mistral7b_runB.py` | Scores the frozen graph ILP on Mistral-7B (P3 Run B steps 1-3 + 3b) as pre-registered; baselines | Result in `mig_pp/milp/SCORING.md` (2026-11-28); runs on the repo as is (PuLP < 3) |
| `mistral7b_32_8_compute.py`, `_moves.py`, `_transport.py` | Why (32,8) misses: per-rank compute vs ILP terms; one-layer moves measured vs predicted; transport summaries per split | Diagnosis in `problems.md` (2026-11-28); known limitation, not pursued |
| `score_vicuna7b_frozen.py` | Re-scores Vicuna-7B (development model) with the frozen setup on main-condition data (run 17 max, Run A, P2, top-up); baselines | Result in `mig_pp/milp/SCORING.md` (2026-11-28) |

Apply a patch in a scratch copy: `patch -p0 < wip/graph_placement.sandbox.patch` from a copy of the
repo root (paths in the patch are repo-relative on the `---` side).
