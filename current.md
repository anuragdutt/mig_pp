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

## NOW (Tue 2026-12-15, read this first in a new chat)

**All leases are over.** S1 (mig-s-1, Sun 11/29 - Mon 11/30) and S2 (mig-s-1, Mon 12/14 2:55 pm - Tue 12/15
2:30 pm EST) are done and exported; no box is booked. Next: the paper draft, decent by end of January 2027.
More GPU time only after a review, not before submission.

**Headline results** (all in `mig_pp/milp/SCORING.md`; main condition throughout):
- **S2, fresh pairs (blind test, 24 pairs never measured on any box):** v1.2 **PASS** on both sealed criteria,
  23 / 24 in the 2% group, median 0.00%, worst 2.21%; Qwen2.5-14B 5 / 6. v1.1 FAIL (20 / 24, worst 4.30%,
  Qwen 2 / 6); frozen v1 the same 20 / 24, all four misses at Qwen2.5-14B. Section "Result (scored Tue
  2026-12-15, S2 run 1 + run 2)".
- **S1 (56 pairs, 4 big models):** frozen v1 45 / 56, median 0.73%, worst 4.91% after S2's extra rows; Qwen2.5-14B
  4 / 14, the other three 41 / 42. v1.2 55 / 56 on S1 is development only (v1.2 was developed on S1).
- **PCIe blind / held-out tests (v1, mig5):** Run A PASS, Mistral-7B PASS (8 / 9), Qwen2.5-7B PASS;
  Vicuna-7B 9 / 9 (development).

**Known limitations to state in the paper:**
- Regret is against the best measured split. Verified local optima: fresh pairs 21 / 24 (not: Qwen2.5-14B
  (48,16), (24,4), Mistral-Small-24B (24,2)); S1 54 / 56 (not: Qwen2.5-14B (32,4), (8,4)).
- Qwen2.5-14B (48,16), v1.2's only miss: its best was measured once; against the fastest twice-measured
  split v1.2's regret is 1.51% (sensitivity, not the acceptance number). Mistral-Small-24B (24,2) has one
  run per split.
- S1 repeats (stage C) only partly ran: 437 / 845 splits, 31 / 56 pairs; the rest of S1's 3% group has one
  run.
- v1.2's mechanism was chosen on S1 (disclosed in its pre-registration).
- The probe sees a 41st kernel per layer at 4 of 18 (slice, mb) points (flash split-KV combine at mb 1;
  cuBLASLt split-K reduce at 40GB mb 4 / 20GB mb 16); not modelled (`PROBES.md`, "S2 probes").
- Kendall tau over the fresh-pair lists not computed.

**Still open from before S2:** Llama-2-7B (pre-registered 12/02): steps 1a / 1b exported
(`logs/mig5_p3_llama_step1a`, `_step1b`), step 1c ((32,4)) never ran, not scored. Probe v7.2 (`PROBES.md`)
written, not run. `runB_post` did run (11/30-12/01, `logs/mig5_p3_runB_post`; earlier notes said it
had not): Mistral-7B re-scored with it, no faster split, result unchanged (`SCORING.md`, Mistral-7B
result, correction of 2026-12-30).

**Where things are:** S2 runs, times and exports: `setup.md`, "S2 runs". Scoring scripts: `wip/score_s2.py`,
`wip/verify_s2_review.py` (S1: `wip/score_s1.py`). Run 2 builder: `s2_run2_lists.py`.

**Rules that still hold (memory has them too):** main condition only (`performance` / no cpufreq + GPU
locked + `OMP_NUM_THREADS=1`); plan every run, command and code change with the user first; one command per
run; scripts never export; lease times exact (15 min before the end is enough for the export); never read
`oracle/`.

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
