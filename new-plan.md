# GPU plan for the paper: last allocation, intra-GPU (2026-11-23 to 2026-12-15)

Written 2026-11-22, revised the same day: all 4 model families. **Revised 2026-11-26** (P2 outcome,
new main condition, P3 and S plans; the day-to-day state is in `current.md`, "NOW"). Assumes this is the last GPU
time for the paper. Everything is intra-GPU: one model pipelined over the MIG slices of a single
GPU.

## The allocation (from the calendar; times as shown there)

| Slot | Hardware | Start | End (approx.) | Usable |
|---|---|---|---|---|
| P1 | 1 PCIe box: mig3 (A100-PCIE-40GB, one GPU) | Mon 11/23 10:45 pm | Wed 11/25 1:00 am | done |
| P2 | mig4 | Wed 11/25 2:30 am | Thu 11/26 8:30 am | done |
| P3 | mig5 (= mig3's card) | Thu 11/26 9:15 am | Thu 12/3 | ~7 days |
| S1 | 4 x A100-SXM4-80GB (one machine) | Sun 11/29 2:45 am EST | Mon 11/30 2:30 pm EST (exact) | 35 h 45 min |
| S2 | 4 x A100-SXM4-80GB | Mon 12/14 2:55 pm EST | Tue 12/15 2:30 pm EST (exact) | 23 h 35 min |

- **PCIe: one box, one GPU (2026-11-23).** No more mig1 + mig2 in parallel: every PCIe session
  is a single A100-PCIE-40GB. Only S1/S2 have more than one GPU (4 on one machine). P1's box was
  mig3 (hostname `mig`, `INV_HOST=mig3`); a new box needs its own `GPUS_40GB` entry and name.
- **Lease times are exact** (user, 2026-11-26). The first run 17 was lost to a UTC-vs-local mix-up,
  not to an early teardown. Data on the box dies with the lease: export before the end (buffer =
  the copy plus one retry, ~30 min).
- **Deadline:** all experiments done by **Wed 12/17** (moved from 12/12 so S2 counts); paper
  submission Feb 2027.
- Calendar notes (were `allotment.md`): P3 overlaps S1 (separate machines, so they run at the same
  time); Thanksgiving 11/26, Black Friday 11/27; a recurring 1 pm Friday Zoom (SpecDec/D) on 11/27,
  12/4, 12/11 and 12/18.
- **In total:** about 165 box-hours in P3 plus ~50 in P1+P2 on the one PCIe GPU, plus (35.75 h +
  23.6 h) x 4 GPUs on SXM4 (exact leases from the user, 2026-11-28).
- **Time per config** comes from the measured pace:
  - PCIe, 7B: ~2.2 min (run 16: 404 configs in ~15 h).
  - SXM4: 7B ~2.1 min, 13B ~3.3, 24B ~5.
  - Every estimate below comes from these numbers and is approximate.

## The four model families

| Family | PCIe 40GB (20/10/5/5) | SXM4 80GB (40/20/10/10) | Notes |
|---|---|---|---|
| Vicuna | Vicuna-7B | Vicuna-13B (+7B) | development model; Llama shapes |
| Llama-2 | Llama-2-7B | Llama-2-13B (+7B) | same shapes as Vicuna; untouched on PCIe |
| Mistral | Mistral-7B | Mistral-Small-24B (+7B) | GQA; 7B run 16 measured, sealed |
| Qwen2.5 | Qwen2.5-7B | Qwen2.5-14B (+7B) | GQA, GEMMs with bias (needs the bias probe), 28 layers, last rank may hold only the head |

> **Superseded 2026-11-27/28 (repeats and condition).** Repeats now follow the Run B rule: a 2nd run
> of the 3% group plus picks and baselines, and a 3rd run only for pairs whose repeat differences have
> median > 0.5% or any split > 2% ("S runs" below; `TO-DO.md`). Every run is under the main
> condition (`performance` + GPU clock locked + `OMP_NUM_THREADS=1`, hard rule 2026-11-26). The
> tables and claim in this section and in "What the paper needs" are the 11/22 plan, kept for history.

**What each model needs before it can be scored:** a near-best group with at least 3 runs per
split at each pair.

| PCIe 20/10/5/5 | Have | Still needed |
|---|---|---|
| Vicuna-7B | runs 2-14 (3-5 runs per split) | nothing (drift check only) |
| Mistral-7B | run 16 (2 runs per split, one per old box) | 1 more pass (P2) |
| Qwen2.5-7B | run 3 (events), `QWEN7B_BY_PAIR` oracle list; no near-best | coarse sweep, near-best, repeats |
| Llama-2-7B | nothing | coarse sweep, near-best, repeats; weights are gated (check the HF token on the PCIe box) |

On SXM4 every one of the 8 models has one oracle_v2 run per split (14 pairs). Scoring needs 2
more passes over each model's near-best splits.

## What the paper needs

The claim: an ILP built only from hardware probes and the pipeline's code, with nothing fitted to
benchmark results, picks a split inside the measured near-best group (every split within 2% of
the best) ~~under realistic power-saving conditions (`schedutil`, default threads)~~ under the main
condition (`performance` + GPU clock locked + 1 thread; superseded 2026-11-26, argument in
`justification.md`).

To back that claim, in priority order:

1. **Complete the ILP inputs.** Probe v7: the kernel-boundary gap and launch timed the way the
   pipeline issues it, plus GEMM with bias (needed for Qwen).
2. **All 4 families, scored, on both cards.**
   - PCIe: Vicuna-7B is the development model. The others are blind tests, with picks frozen
     before their data is opened: Mistral-7B (sealed), Llama-2-7B (never measured) and
     Qwen2.5-7B (development data exists, but it was never scored with the bias probe).
   - SXM4: all 8 models.
3. **A layout the ILP has not seen** on the same card: 2g.10gb x 3 + 1g.5gb (10/10/10/5). It needs
   no new constants, because every slice type in it is already probed. This is the strongest test
   that the ILP carries over. Vicuna-7B and Mistral-7B only (one PCIe box), lighter depth.
4. **The max-clock study (advisor request; run 17, lost, rerun in P1).** Default vs `performance`
   + GPU clock locked, Vicuna-7B, at the problem pairs. It shows the variation comes from the CPU
   clock and how much a power-saving governor costs. One box now: 2 runs per split per condition
   (was 4 with both boxes).
5. **Baselines, measured:** the GPipe ILP's pick, the even split and the split proportional to
   slice compute, in every list for every model.
6. ~~Unseen batch size.~~ **Batch 64 on the 80GB card** (revised 2026-11-28): not unseen, since oracle_v2's
   batch-64 data seeds the S search; reported as a main-condition evaluation with frozen ILP picks.

Not in this plan:
- Anything cross-node.
- NCU and nsys.
- The "what makes the best split best" curiosity work.

## Rules for every session

- **Export after every step,** not only at the end of a session. Each step's command ends with a
  tarball. Copy it to the Mac (through etracker2) once a day, and always before a session ends.
- **No run crosses a session boundary.** Each session's last block ends at least 2-4 h before
  the expected end (export time + buffer). The leftover time goes to repeats that are useful but can be dropped.
- **Start of each session:** check the governor, the MIG layout, the slice UUIDs, and torch and
  transformers versions. Run one drift oracle ((32,4) [17,9,4,2] plus one 2-microbatch split) and
  compare it with earlier runs.
  - Reboots between sessions can recreate the slices with new UUIDs. They are hardcoded in
    `parallel_config.py`, so before P1 the session scripts should discover them at start.
- ~~Default conditions (`schedutil`, default threads)~~ **Superseded 2026-11-26:** every run is
  `performance` + GPU clock locked + `OMP_NUM_THREADS=1` (hard rule; `SCORING.md`).
- Log GPU power and clocks (`nvidia-smi -l 1`) in every run, for energy per run (cost per
  performance).
- ~~One command per session, written as a single chain~~ **Superseded 2026-11-26:** one command per
  run, started by hand; no chains or waiters unless the user asks (`CLAUDE.md`, working rules).
- **Splits are sealed until the freeze:** Mistral-7B, Llama-2-7B, and everything on 10/10/10/5.
  Export only.

## Before P1 (Sun 11/22 to Mon 11/23, Mac only)

| Task | Gate |
|---|---|
| Probe v7: the gap between kernels (span minus summed durations, per kernel), launch timed as the pipeline issues it, GEMM with bias | Runs on the fake box; old probe sets reproduce unchanged |
| `session_<slot>.sh` per session: preflight, drift oracle, steps, an export after each step, power log | Fake-box test: preflight stops, export written, interrupt restores |
| MIG UUID discovery at start, so a reboot does not break the run | Fake-box test |
| Coarse-sweep lists: every split that fits on a 2-layer grid, per model and layout, plus the baselines | `memory_limits` predicts 0 OOM on every list |
| Layout 10/10/10/5: `layer_limits`, `memory_limits`, slice constants map (2g, 2g, 2g, 1g) | Torch-free tests pass |
| `download_models.py --check` for Llama-2-7B and Qwen2.5-7B on the PCIe box (gated repo needs a token) | User runs it in P1 |

## P1: Mon 11/23 10:45 pm, ~26 h. Run 17 (max-clock study)

One PCIe box (mig3). Commands, timeline and stop steps: `docs/archive/current-plan.md`.

**Done (2026-11-25).** Started 04:50 UTC 11/24, stopped 04:55 UTC 11/25 (11:55 pm EST). Blocks 1-4
complete (740 configs ok); block 5: (32,16), (32,8), (16,2), (32,4) at max, all ok; (32,2) not
run. Data: `logs/mig3_run17c/` (all of it). Results of blocks 1-4: `problems.md`, "Run 17".
Block 5 not analysed yet.

1. Run 17 (`clock_study.sh`), one continuous run. Blocks 1-4 (problem pairs, default, max, max,
   default; ~17.9 h) overnight, ending ~4:45 pm Tue; export right away.
2. Block 5 (stable pairs at max, ~8.6 h) starts by itself; stop at lease end - 2 h and export
   again. Unfinished stable pairs ((32,2), maybe (32,4)) go to P2.
3. One box: 2 runs per split per condition (default / max) at the problem pairs, 1 at the stable pairs.

**On the Mac during P1-P2:** write probe v7, then the step-3 gate on it (Qwen bias GEMMs
included), rebuild the probe set, rescore on the Vicuna development data and run 17. Then
**freeze** formulas, constants and acceptance criteria in `SCORING.md` before P3 starts. Write the
frozen picks for every model, layout and pair (including batch 64 on SXM4) to a file, and commit
it before any sealed data is opened.

## P2: Wed 11/25 2:30 am to Thu 11/26 8:30 am (mig4). Done

Box from ~3 pm Wed. Done: drift oracle (2 configs), probe v7 (all 3 slice types), run 17's (32,2) at
max (53/53), Mistral-7B (32,4) under `schedutil` (48/48). **The 7-pair Mistral pass never ran**: a
waiter command started its follow-up too early (~12 GPU-h idle). Data: `logs/mig4_p2_7_mistral_32_4/`.
Lessons now standing rules: no chains unless asked, scripts never export (`current.md`).

## P3: Thu 11/26 9:15 am to Thu 12/3 (mig5)

Main condition from now on: `performance` governor + GPU clock locked + 1 thread per rank
(`justification.md`). Each run started by hand, checked, exported by hand.

> **Historical: the plan as of 2026-11-26.** The statuses below are not current. Run A is done and
> scored (PASS); Run B (Mistral-7B) runs in steps 1-3 + post pass with presets in `clock_study.sh`;
> Qwen2.5-7B is a held-out main-condition run, not a blind test. Current state: `current.md`, NOW;
> runbook: `TO-DO.md`.

| Order | Run | Why | Time | Status |
|---|---|---|---|---|
| A | 1-thread check: Vicuna (32,16) + (16,8) x 2 passes, (32,16) once with default threads between | The new condition end to end; the pre-registered ILP test (`SCORING.md`); same-box thread effect | ~7.4 h | **running** (from ~10:50 am Thu) |
| B | Mistral-7B, main condition, 9 pairs over NEAR_BEST, 2-4 microbatch pairs first. Sealed | Blind test #1 (GQA); its `schedutil` data no longer counts | ~15 h per pass | needs a `clock_study.sh` MODEL setting (approved in principle) |
| later | Qwen2.5-7B (blind test #2), 10/10/10/5 layout with Vicuna then Mistral (unseen layout), Mistral 2nd pass | Generalization | ~42 h, ~35 + ~25 h | split lists / layout support not built |
| last or dropped | Llama-2-7B | Same architecture as Vicuna-7B: a replication | ~50 h | deprioritised (user to confirm) |
| for S | method test (step-3 grid on Vicuna at 4 pairs, refinement simulated on the Mac), memory-edge configs, S1 script rehearsal, probe v7.1, big-model download check | De-risk S1 | ~5-7 h total | to plan |

Budget: ~165 box-hours; the list above is over it, so Llama-2 goes first if needed.

## S runs: S1 Sun 11/29 2:45 am - Mon 11/30 2:30 pm EST + S2 Mon 12/14 2:55 pm - Tue 12/15 2:30 pm EST, 4 x A100-SXM4-80GB

**Revised 2026-11-28** (user): the leases are 35 h 45 min and 23 h 35 min, not 56 h + 24 h. A grid
plus refinement no longer fits, so the search is seeded from earlier data. Replaces the 11/26 plan
(coarse grid, day-1 thread block, oracle_v2 "timing only").

Decided:
- Big models only, **all 4 in parallel, one model per GPU lane**: GPU 0 Vicuna-13B, GPU 1
  Llama-2-13B, GPU 2 Qwen2.5-14B, GPU 3 Mistral-Small-24B. All 14 pairs, B128 skipped. The 7B models
  stay on PCIe (oracle_v2's 7B SXM4 runs remain single-run supplementary data).
- **Main condition only:** `performance` + GPU clock locked + `OMP_NUM_THREADS=1`. No day-1
  default-threads block, no `schedutil` block.
- **Probes on the S machine:** v7.1 on all 4 GPUs at the start of S1 (main condition), then the
  step-3 gate. S2: probe check at the start (full re-probe if it is a different card). ILP picks
  (graph primary, GPipe for comparison) come from the S1 probes and are frozen on the Mac before any
  S1 benchmark data is opened.
- **Split selection, per model and pair** (every split through `memory_limits`, 0 predicted OOM):
  1. oracle_v2 SXM4 (`oracle_v2/intra_gpu/80gb/40_20_10_10/`, same card type and setup, default
     condition, 41-46 splits per pair, all 14 pairs): its near-best group, their one-layer moves
     and rank 2 <-> rank 3 swaps;
  2. the P-run pattern (PCIe, main condition): the best split's shape follows the microbatch count
     (few microbatches -> rank 0 heavy, many -> toward balanced); the splits along that line,
     scaled to each model's layer count;
  3. the frozen ILP picks (graph + GPipe) and the baselines (even where it fits, GPC 3:2:1:1,
     memory 4:2:1:1).
- **Stages per lane:** S1 = A (the list above, ~60% of S1) + B (refinement around A's 3% group,
  Run B step-2 rules, capped). S2 = C (2nd run of the 3% group + picks + baselines) + D (3rd run only
  for pairs the noise check flags; Run B rule: median repeat difference > 0.5% or any split > 2%).
  The picks go at the end of stage A's list (the freeze runs while A runs).
- Paper wording: "best measured split from a search seeded by earlier measurements on the same
  hardware, then local refinement" (weaker than a model-independent sweep; say so).

Budget (run time per lane ~33 h in S1 after ~2 h setup + probes and a 30 min export buffer, ~21 h
in S2; min per split from `wip/s1_build_lists.py`):

| GPU | Model | Min per split | Splits in ~54 h | Per pair |
|---|---|---|---|---|
| 0 | Vicuna-13B | ~3.2 | ~1,000 | ~72 |
| 1 | Llama-2-13B | ~3.2 | ~1,000 | ~72 |
| 2 | Qwen2.5-14B | ~3.8 | ~850 | ~61 |
| 3 | Mistral-Small-24B | ~5.1 | ~635 | ~45 |

For scale: a 3-layer grid alone (4-layer for Qwen) is 27.5 / 27.5 / 29.7 / 51.8 h per lane.

Engineering before Sun 11/29 2:45 am EST: a 4-GPU runner (`clock_study.sh` locks and checks GPU 0
only and accepts only the 40GB hosts), the stage-A list builder, probe config for the 4 big models,
the S1 runbook. Done 2026-11-28: `layer_ops.py` names a KV-head count the probe set lacks (the S
models have 40 / 40 / 8 / 8, all probed).

Stage-A size is set from time, not a fixed count: ~60% of S1's ~33 h = ~20 h per lane, i.e. about
26 splits per pair for the 13B models, ~22 for Qwen, ~16 for Mistral-24B at the mean minutes above.
Per-split time grows with batch, so the list builder prints each lane's estimated hours from the
generated per-pair lists (per-pair timings from `wip/s1_build_lists.py`), and each lane must be
<= ~20 h before launch; what is left is stage B's time on that GPU.

Open: may Run B's Mistral-7B data be opened for the pattern (its picks are frozen), or Vicuna-7B
only; per-pair caps equal by time (above) or one count for all.

## What the paper gets

| Result | Models | From |
|---|---|---|
| ILP regret and near-best hit rate, development | Vicuna-7B, 20/10/5/5 | existing runs + v7 |
| Blind, unseen models | Mistral-7B, Llama-2-7B on 20/10/5/5 | run 16 + P2, P3 |
| Held-out main-condition run (not blind: its default-condition development check is scored) | Qwen2.5-7B on 20/10/5/5 | P3 |
| Blind, unseen layout | Vicuna-7B, Mistral-7B on 10/10/10/5 | P3 |
| Second hardware | all 4 families x 2 sizes on 80GB SXM4, 14 pairs | oracle_v2 + S1, S2 |
| Batch 64, main condition, frozen ILP picks (not blind: oracle_v2's batch-64 data seeds the search) | all 4 S models, batch 64 | S1, S2 |
| ILP vs GPipe ILP, even split, compute-proportional split, all measured | every model | every list |
| Variation is the CPU clock; cost of the power-saving governor | Vicuna-7B | P1 + P2 (run 17) |
| Thread-pool effect | Vicuna-7B | existing runs 8-10 |
| Energy per run | everything | power logs |
| Search cost: ILP seconds vs sweep GPU-hours | everything | sweep wall clock |

## Open decisions for the user

Kept current in `current.md`, "NOW" (2026-11-26).
