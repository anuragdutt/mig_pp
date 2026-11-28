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

**Revised 2026-11-28 (user), final for S1.** The leases are 35 h 45 min and 23 h 35 min. Replaces the
11/26 plan (coarse grid, day-1 thread block) and the first 11/28 draft (seeds from oracle_v2).

**Setup.** Big models only, **all 4 in parallel, one model per GPU lane**: GPU 0 Vicuna-13B, GPU 1
Llama-2-13B, GPU 2 Qwen2.5-14B, GPU 3 Mistral-Small-24B; MIG 40/20/10/10 on each GPU; all 14 pairs,
B128 skipped. **Main condition only:** `performance` governor + every GPU's SM clock locked +
`OMP_NUM_THREADS=1` (no default-threads block, no `schedutil` block). Vicuna-13B and Llama-2-13B run
**the same lists** (user, 2026-11-28): each model's best comes from its own search, no surface
stitched across two cards, and the pair doubles as a card-to-card replication. The 7B models stay
on PCIe (oracle_v2's 7B SXM4 runs remain single-run supplementary data).

**Stages (as Run B on PCIe: placed, refined, confirmed).**

| Stage | Lease | What |
|---|---|---|
| A | S1 | pattern-placed splits, below |
| B | S1 | one-layer moves (and the rank 2 <-> 3 swap) around A's 3% group, capped per pair; the frozen graph and GPipe picks and the baselines (even where it fits, GPC 3:2:1:1, memory 4:2:1:1) |
| C | S2 | 2nd run of the 3% group after A+B, the picks and the baselines |
| D | S2 | 3rd run only for pairs whose repeat differences have median > 0.5% or any split > 2% |

**Stage-A rule (one rule for all 4 models; `s1_lists.py`).** Centre per microbatch count = Mistral-7B's
best split on the 40GB card under the main condition (Run B steps 1-2: [23, 6, 2, 1], [20, 9, 2, 1],
[17, 9, 4, 2], [16, 9, 4, 3] at 2, 4, 8, 16 microbatches; used to place the search only, never for
the ILP), scaled to the model's layer count; 32 microbatches reuse 16's (the 40GB card has no
32-microbatch pair). Vicuna-7B's winners agree within 1 layer.

| Microbatches | Centre, 40 layers / 48 layers | Points around it |
|---|---|---|
| 2 | [29, 8, 2, 1] / [35, 9, 3, 1] | along the ridge (more on rank 0 = less on rank 1): rank 0 = centre +- w in steps of 2, rank 2 = centre +- 1, rank 3 = centre, rank 1 = the rest |
| 4 | [25, 11, 3, 1] / [30, 14, 3, 1] | rank 0 = centre +- w, rank 1 = centre +- 1 (1-layer steps), rank 3 = centre, rank 2 = the rest |
| 8 | [21, 11, 5, 3] / [26, 13, 6, 3] | same |
| 16, 32 | [20, 11, 5, 4] / [24, 14, 6, 4] | same |

Why these steps (measured, Run B on PCIe): at 2 microbatches the near-best region is a flat ridge
(rank 0 23-27 and rank 1 3-6 of 32 within ~1%), so a step of 2 lands inside the 3% group; at 4+ the
minimum is sharp (rank 0 +-1 costs 0.1-1.8%, rank 1 +-1 up to 3.8%; oracle_v2 on SXM4 1.6-4.3%), so
1-layer steps. Rank 3 at the floor at 2-4 microbatches (+1 costs 0.7-5.4%). Every split has >= 1
layer on ranks 0-2 and fits in memory at its pair (`memory_limits`).

**Every model gets the same lists** (user, 2026-11-28): w = 4 at 2 microbatches, 2 at 4+, for all 4
models; counts differ only by memory and Qwen's 48 layers. **Lanes are balanced by moving whole
pairs** of the heavier models (Mistral-24B, Qwen) to the lanes that would finish first; a pair's
splits all run on one card, and it stays on that card in stage B (its picks use that GPU's probe set).

| GPU | Home model | Splits (home) | Lane runs | Stage A (oracle_v2 job times, x1.1) |
|---|---|---|---|---|
| 0 | Vicuna-13B | 188 | its 14 pairs, then Mistral-24B (32,2), Qwen (8,4) | ~13.9 h |
| 1 | Llama-2-13B | 188 | its 14 pairs, then Mistral-24B (64,2) | ~14.4 h |
| 2 | Qwen2.5-14B | 206 | its other 13 pairs | ~13.8 h |
| 3 | Mistral-Small-24B | 200 | its other 12 pairs | ~13.6 h |

782 splits in all, 56 jobs. `s1_lists.balance()` writes the assignment into the module (LANE_JOBS).

**oracle_v2 is an indicator, not a seed** (user, 2026-11-28): default condition (`schedutil`, default
threads), and its lists stopped at rank 0 <= 23 (28 for Qwen) and rank 1 <= 10-11, budget caps in
`layer_limits.py`; its best sits on that edge at many pairs. Its job wall times give the hours above.

**Qwen-14B: the same rule, no special case** (user, 2026-11-28). Its last rank may hold 0 layers (head
only; per-job `min_last_rank_layers=0` in `s1_config.py`, `layer_limits.py` unchanged), so stage B's
one-layer moves can reach rank 3 = 0; the S1 smoke runs one head-only split ([30, 10, 8, 0]) because
that path never ran on 80GB. If mig5's Qwen-7B run (after Mistral) shows something Qwen-specific,
S2 adds an extension for Qwen before stage C.

**Probes move to the Sunday handoff** (user, 2026-11-28): stage A does not need them; only stage B
needs the frozen picks. Stage A's data stays sealed (counts only) until the picks are frozen.

**S1 schedule (EST):**

| When | What | User |
|---|---|---|
| Sun 11/29 2:45 am | MIG 40/20/10/10 on 4 GPUs, weights check, `./s_study.sh stageA --dry-run`, `./s_study.sh smoke`, then `./s_study.sh stageA` (~3:30 am) | ~45 min if the weights are on the box (~130 GB to download otherwise) |
| Sun ~5:00-6:00 pm | stage A ends (~13.6-14.4 h per lane) | - |
| Sun ~6:00 pm | one session: export A; probes on all 4 GPUs (~1 h); freeze the picks on the Mac (~30 min); finish check (counts); build the B lists; `./s_study.sh stageB --stop-at '2026-11-30 14:00'` (~8:00 pm) | ~2 h |
| Sun ~8:00 pm - Mon 11/30 2:00 pm | stage B (~18 h per lane) | - |
| Mon 2:00-2:30 pm | export; the lease ends 2:30 pm | export |

**Code.** `s1_lists.py` (stage-A rule) -> `s1_stageA_split_order.py`; `s1_config.py` (run_parallel.sh
config: one job per pair, MIG UUIDs from `nvidia-smi -L`, 40/20/10/10 checked); `s_study.sh` (the
4-GPU main-condition wrapper: smoke / stageA / stageB, `--dry-run`, `--stop-at` in US Eastern);
`tests/test_s1.py` (rule, planner, fake-box runs). Also: `s_study.sh probes` (per GPU, one after the other; `MEASURE_MIG_GPU` picks
the MIG probe's GPU), `s1_finish_check.py` (counts only), and stage B in `s1_lists.py` (stage="B"):
its cap is the largest number of refinement splits per pair, the same for every pair, that keeps
every lane within the time from its start to Mon 2:00 pm EST (x1.05 on stage A's own job times;
probes excluded). Still to write before the Sunday ~6 pm handoff: the S1 freeze script
(`s1_picks.py` from the four GPUs' probe sets).

**Paper wording:** "best measured split from a search placed by the 40GB card's measured pattern,
refined locally and confirmed by repeats"; say that the placement used another card's data.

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
