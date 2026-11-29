# Current tracks

What is in flight: what we are doing, where it stands, what comes next, and where the details
live. Replace a track's section when it changes; delete it when done. Results and details go in
the other notes (`learnings.md`, `problems.md`, `setup.md`, `mig_pp/milp/PROBES.md`,
`mig_pp/milp/SCORING.md`), not here.

Agreed sequence (2026-11-14, after outside review): 1 repeat runs -> 2 reconcile docs -> 3 probes
-> 4 freeze model + acceptance criteria -> 5 one test on an untouched model -> 6 change the model
only where a reproducible miss changes the pick.

Analysis scripts (Mac, not in the repo) live in the scratchpad:
/private/tmp/claude-501/-Users-limarkdcunha-Desktop-AP-mig-pp/c0ab995b-d33b-4792-9f5b-944608cd1f31/scratchpad

## NOW (2026-11-28, read this first in a new chat)

**S1 (final, user 2026-11-28):** S1 Sun 11/29 2:45 am - Mon 11/30 2:30 pm EST, S2 Mon 12/14 2:55 pm -
Tue 12/15 2:30 pm EST, exact. 4 big models in parallel, one per GPU, main condition only. Stages A
(pattern-placed: Mistral-7B's 40GB main-condition bests scaled, ridge step 2 at 2 microbatches, 1-layer
steps at 4+; the same lists for every model, lanes balanced by moving whole pairs, ~14 h), B (refinement + picks + baselines), C/D in S2 (repeats). Probes and the
freeze move to one Sunday ~6 pm handoff. oracle_v2 = indicator only; Qwen same rule; every rank >= 1 decoder
layer for every model (SCORING.md, "Search space"); Vicuna and Llama same lists. Plan: `new-plan.md`, "S runs"; runbook: `TO-DO.md`, "S1
runbook". Code: `s1_lists.py`, `s1_stageA_split_order.py`, `s1_config.py`, `s_study.sh`,
`tests/test_s1.py` (15 pass). Built and tested (27 pass): `s_study.sh probes`, `s1_finish_check.py`, stage B in `s1_lists.py`
(cap from the time left). To build before Sunday ~6 pm: the S1 freeze script (`s1_picks.py`).

**mig5 now:** Qwen2.5-7B step 1 (`qwen_step1`, 101 x 9 pairs, ~27.6 h), started Sat 11/28 7:12 pm EST
(00:12 UTC), ends ~Sun 10:45 pm EST. Then Qwen steps 2-3 (needs the Qwen freeze and the Run B tools
generalised), Llama-2-7B on the staged method, `runB_post` last.
**Mistral-7B scored 2026-11-28: PASS** (8/9 in the 2% group, median regret 0.48%, worst 2.62% at
(32,8); `SCORING.md`). Run B steps 1-3 + the (8,2) 3rd run and the Vicuna top-up all exported, finish
checks ALL OK. **Vicuna-7B re-scored with the same frozen setup:** 9/9 in the 2% group, median 0.00%, worst
1.61% (development model, not blind). Both families: 17/18 pairs within 2%.

**Done 2026-11-26/27:** Run A scored as pre-registered: PASS at both pairs (+0.57% / +0.52%, tau
0.87 / 0.73; `SCORING.md`). Probe v7.1 on mig5 under the main condition -> `probe_sets/mig5.json`,
step-3 gate Vicuna 36/36, Qwen 35/36 (`PROBES.md`). Boundary gap moved into
`mig_pp/milp/graph_placement.py` (identical to the sandbox; `tests/test_frozen_picks.py`).
**Mistral-7B frozen** (`SCORING.md`, "Pre-registered: Mistral-7B"): graph ILP picks (primary), GPipe
ILP + even / GPC- / memory-proportional baselines, acceptance >= 7/9 in the 2% group, median regret
<= 1%, worst <= 3%, seal note. Committed: 973402f.

**After step 3 on mig5:** 3rd run for a pair only if median repeat diff > 0.5% or any split > 2%
(`runB_step3_rerun`), then `vicuna_topup`, then `runB_post` (rank 0 = 25 + rank 2/3 swaps, ~25 h).
**Then Qwen2.5-7B on mig5** (held-out main-condition run; not fully blind, its default-condition development check is scored; user 2026-11-27). Scripts and presets: committed
(`runb_*.py`, `clock_study.sh` presets; `TO-DO.md`). Data counted under the rule: `runs.md`.

**Run condition (hard rule, user, 2026-11-26):** every run is `performance` + GPU locked +
`OMP_NUM_THREADS=1`; `schedutil`/default-thread runs only with the user's explicit OK after a written
justification (`mig_pp/milp/SCORING.md`, "Which condition counts").

**Working rules (user, 2026-11-26; memory has them too):** plan every run/command/code change with
the user and get an explicit OK first; one command per run, no chains/waiters unless asked; run
scripts never export -- export is a separate manual command; lease times are exact (buffer = copy +
one retry).

**Decisions made (2026-11-25/26):**
- Main condition for everything new (PCIe P3 and S runs): `performance` governor + GPU clock locked +
  1 thread per rank. Framed as a prospective protocol change; argument + sources: `justification.md`.
- P2 (mig4) outcome: drift, probe v7, (32,2) at max, Mistral (32,4) ok; the 7-pair Mistral pass never
  ran (waiter bug, ~12 GPU-h lost). Data `logs/mig4_p2_7_mistral_32_4/`. Mistral (`schedutil`) is
  sealed and now secondary.
- Run 17 analysed (blocks 1-5): `problems.md` "Run 17"; block-5 script
  `investigative_runs_results/scripts/run17_block5.py`.
- S runs (SXM4): big models only (Vicuna-13B, Llama-2-13B, Qwen2.5-14B, Mistral-Small-24B); B128
  skipped; all 14 pairs. Search and leases superseded 2026-11-28 (see the top of NOW).

**Open decisions (next chat):**
1. S: none open for stage A (decided 2026-11-28: Mistral-7B Run B data for search placement only;
   stage A ~14 h per lane, equal lists). Stage-B rules (cap per pair) to settle before the Sunday handoff.
2. P3 after Run B: Qwen2.5-7B (decided), 10/10/10/5 support; Llama-2 deprioritised.

**Work not in the repo's code yet (in `wip/`, see `wip/README.md`):** ILP kernel-boundary gap
(sandbox: 8/9 pairs in the 2% group at full clock, (32,16) the miss = thread pool), probe v7.1,
scoring scripts.

## 1. Ground truth from the runs (done)
- Every pair's near-best group and noise under default conditions (runs 2-14): `learnings.md`
  winners table, 16, 17. Used later to score the frozen ILP.

## 2. Graph ILP for mig1/mig2: connect it to the probe data
- Rule: constants from probes or theory, nothing fitted to benchmark results; only
  clock="schedutil" counts (`SCORING.md`).
- Part A done, not committed: GPU time composed from the probe's measured points (`layer_ops.py`);
  `probe_constants.py` writes each box's set to `probe_sets/<box>.json` (CONSTANTS["mig1"] / ["mig2"]).
- Part B done (not committed): CPU busy time from the step graph (harness code), governor threshold
  by step period and slow factor from the probe, thread-pool term, exact search for
  clock="schedutil"; probe sets as `probe_sets/*.json`. 33 + 4 tests pass, old sets bit-identical.
- Development check (`SCORING.md`): right at 8-16 microbatches; 2-4 microbatch pairs load rank 0
  too much (regret 3.2-4.7%). Diagnosed against the events runs: two probe-method gaps (launch
  timed cold, 15% high; GPU timed one slice at a time, 2-9% low). Probe v6 refuted both mechanisms
  (`PROBES.md`); the GPU gap is the idle time between kernels (spans vs summed durations), launch
  still ~10% high for an unknown reason. Probe sets now from v6. Next (proposed): probe v7.

## 3. Probes and step 3 (composed layer within 5% of the measured one at every point)
- Probe v3: step 3 fails (59 of 144); why, and the CPU findings: `PROBES.md`.
- Probe v5 (2026-11-16): step 3 at 142 of 144, median error -0.4% to -1.5% on every slice
  (`PROBES.md`). The 2 misses (-5.3 / -5.5%) are Qwen's bias GEMMs, which the probe does not
  measure; Vicuna and Mistral have no bias. Decided: step 3 passes for bias-free models; a
  GEMM-with-bias probe only when a bias model is scored. Probe v6 proposed (track 2).

## GPU chain (given 2026-11-15 midday; finished 2026-11-16 morning, both boxes)
- Probe v4 done on both boxes (not exported yet). Mistral-7B near sweep, all 9 pairs, 404 splits
  (run 16) started 16:41 UTC on both boxes, ~15 h. Run 15 (Vicuna near repeats at (32,16), (16,8),
  (16,4)) was skipped (an aborted attempt's `# run` line fooled the queue); queued after run 16.
  Commands: `setup.md`. Export: run 16 = second-to-last block, run 15 = last.
- **Run 16 is sealed: export it, but do not analyse it until the ILP is frozen** (untouched model).
- If the chain ends with GPUs free: a second Mistral pass (>= 3 repeats per split for scoring).

## Max-clock reruns (advisor request, 2026-11-16)
- Rerun the variance pairs at max clock, two conditions (user's call): default vs max = CPU
  `performance` + GPU locked at max (log only if MIG refuses the lock). Temperature not
  controlled, only logged. Vicuna only. Both boxes run the same schedule (user's call): problem
  pairs (8,4), (16,8), (16,4), (8,2), NEAR_BEST + BY_PAIR splits, blocks default/max/max/default
  (2 runs per condition per box); then the 5 stable pairs at max, NEAR_BEST, once per box. ~27 h
  per box. Purpose: max-clock data at all 9 pairs to check the ILP against (validation only).
- Run 17 = `clock_study.sh` (commit bd39771), started 2026-11-16 22:07 UTC on both boxes. LOST: the
  machines were taken down before it finished; no data. GPU lock works under MIG (seen at start).
- Rerun 2026-11-24 on mig3 (one box, 2 runs per condition): blocks 1-4 done, all ok, exported to
  `logs/mig3_run17a/`, results in `problems.md` "Run 17". Confirms run 6: noise comes from the CPU
  governor (default up to 24%, max <= 1.3%); `schedutil` costs 2-8% on the best split.
- Block 5 (stable pairs at max, once): (32,16), (32,8), (16,2), (32,4) all ok, stopped 04:55 UTC
  11/25 during (32,2); full export `logs/mig3_run17c/` (supersedes 17a). (32,2) at max -> P2.
  Block 5 not analysed yet.

## 4-5. Freeze and test (after 2-3)
- Freeze formulas, constants and acceptance criteria in `SCORING.md` first. Proposed: median regret
  <= 1%, worst <= 3% vs the median of >= 3 default repeats; pick inside the pair's near-best group
  at >= 80% of pairs.
- Then one test on an untouched model (Llama-2-7B or Mistral-7B; Qwen is no longer untouched).

## Parked
- From `docs/archive/open-questions.md` (2026-11-12/14), still open: (2) did nsys cause the serial
  staircase in the (32,16) timeline (rerun with kernel tracing off, NVTX only); (5) the KV-cache copy
  (`CatArrayBatchedCopy`, ~20% of rank 0's GPU time under nsys): its untraced share and growth with
  microbatch size (run 4's NCU reports, not analysed). The other 8 are answered there.

- Batch 64 (needs the 80GB box); cross-node; the 80GB paired diagnostic (`problems.md`, "Still open").
