# Scoring the ILP against measured sweeps

How we check `pulp_layer_placement.py` against oracle CSVs. **The CSVs are verification
data only. Nothing in the model is fitted to them.** Constants come from
`measure_constants.py`; the formulas come from the harness code and NVIDIA's MIG docs.

## Which condition counts (2026-11-26, hard rule)

**Every run from 2026-11-26 on uses the main condition: `performance` CPU governor + GPU SM clock
locked at max + `OMP_NUM_THREADS=1` per rank. Score and pick against main-condition runs (`clock="fast"`,
no pool term).** A `schedutil` or default-thread run needs the user's explicit OK after a written
justification (question it answers, GPU-h, why main-condition data cannot answer it). Why the
condition changed, and how the paper reports it: `justification.md`. Data from before the change
(oracle_v2, runs 2-14, run 16, P2's Mistral (32,4), run 17's default blocks) keep their original
conditions and are reported as separate, secondary results; they are not rerun.

### Superseded: which clock setting counted before (2026-11-14)

**Score and pick with `clock="schedutil"` only.** The runs we use (oracle_v2 and anything
compared with it) run with the default CPU thread pool: the harness never sets
`OMP_NUM_THREADS`. On mig1/mig2 they run under the `schedutil` governor, the boxes' default
(not recorded in the data, so almost certain rather than measured). The 80GB box's (cc@mig)
governor during oracle_v2 is unknown (problems.md, "Run 6"). These conditions are what the ILP
must predict. `clock="fast"` (every CPU core at full clock) and the clean
runs it matches (run 10: `performance` + `OMP_NUM_THREADS=1`) are a diagnostic only: they
check the GPU side of the model with the CPU effects removed. Do not report `clock="fast"`
results as the ILP's accuracy.

## Search space: every rank holds at least 1 decoder layer (rule, user, 2026-11-28)

- **Every split, measured or picked by an ILP, puts >= 1 decoder layer on every MIG slice (rank).**
  All models (Vicuna, Llama-2, Mistral, Qwen2.5, both sizes), both cards, every run from P3 Run B on.
- Why: a pipeline stage runs decoder layers; a last slice holding only the output head is head
  offloading, a different optimization. One problem definition for every model, the same space for
  the ILP and the ground truth, and it matches the Mistral-7B pre-registration
  (`min_last_rank_layers 1`). Memory never forces a head-only last rank for the models run now:
  Qwen-7B's last 5GB slice holds 3 layers beside its 152k-vocab head, Qwen-14B's 10GB slice 9, at
  every planned pair (`memory_limits.py`, the layouts' measured slice sizes).
- Where it is enforced: in the split lists (`qwen7b_40gb_split_order.py`, `s1_lists.py` stages A and
  B, every Run B module) and `min_last_rank_layers=1` in every ILP freeze. The runner takes explicit
  lists as given; `layer_limits.HEAD_ONLY_LAST_RANK` and `parallel_config._inv_job` still permit 0
  for the old sweeps and are left as they are.
- Older head-only data (PCIe Qwen-7B run 3, the old qwen branches) is development data only.
- Paper (limitations): "Every slice runs at least one decoder layer. Placing only the output head on
  the last slice is a different optimization; for large-vocabulary models such as Qwen2.5 it may
  lower latency at small microbatch counts, which we leave to future work."

## S1 clock mode (pre-registered 2026-11-29, before any S data is opened)

mig-s-1 has no CPU governor: the firmware manages the CPU clock (2445 MHz base, ~3092 MHz when busy;
`problems.md`, "SXM4 box mig-s-1"). Fixed before stage A starts:
- **Primary: the frozen setup, `clock="fast"`**, as Mistral-7B passed with, with the S1 probe sets
  (v7.1, per GPU). Run condition: GPU SM clock locked, `OMP_NUM_THREADS=1`, no governor (none exists;
  `s_study.sh` with `S_NO_CPUFREQ_OK=1`), CPU clock logged in `s_cpu.txt`.
- **Sensitivity (reported next to it, never chosen after scoring):** `clock="schedutil"` mode with
  mig-s-1's own governor-response probe (`probe_cpu_interactions.py` part B, run at the handoff).
  Basis for not making it primary: on Vicuna `schedutil` data the current clock mode put 1/4 problem
  pairs in the 2% group (`clock="fast"` 2/4).
- Paper wording: every operator setting fixed (GPU clock, 1 thread, the `performance` governor
  where the OS has one); the SXM4 box's CPU P-states are firmware-managed and reported.
- **Update, same day, still before any S data (user, 2026-11-29): ILP v2 may replace v1 as primary.**
  v2 = v1 + launch measured with a deep GPU queue (probe v7.2, run at the handoff) + the clock mode
  with mig-s-1's governor-response probe. Rule, checked at the handoff on earlier data only
  (`wip/ilp_v2_validate.py`: Vicuna-7B run 17 schedutil + max, Mistral-7B Run B): v2 is primary if on
  each set it puts at least as many pairs in the 2% group as v1, with a worst regret no higher than
  v1's + 0.5 points, and is better (more in the group, or a lower median) on at least one; otherwise
  v1. Also v1: probe v7.2 inconclusive (queue deep in < 90% of stacks), or an optimiser pick (exact
  search, as the freeze) absent from a data set. Every version built is frozen (`s1_picks.py`; v1
  only when the probe is inconclusive). We report each frozen version. Stage B measures any of its
  picks missing from Stage A. GPIPE_V2 takes the launch change
  only (the GPipe ILP has no clock mode). Mistral-7B stays v1's blind test (PASS); if v2 is primary,
  Llama-7B and the S models are its blind tests and Qwen-7B its held-out main-condition test (its
  default-condition development check is already scored).
- **Outcome at the handoff (2026-11-29, before stage A's data was opened): v1 is primary, the only
  version frozen; probe v7.2 inconclusive.** Probe export `s1_probes/probes_s1_launch/
  constants_launch_v72.json` (+ `constants_launch_v72.log`; sha256 prefix `21503e4ddc626ea4`), run by
  `s_study.sh probes` on GPU 0's 3g.40gb slice, pinned to its NUMA CPUs. The probe completed; its
  `deep_real` method kept the queue deep in **0% of stacks in all four cases** (vicuna_13b and
  mistral_24b, ctx 64 and 320), below the pre-registered 90%: on this slice the GPU drains real
  layers faster than the CPU launches them, so the deep-queue launch time it was built to measure
  never occurred. `wip/ilp_v2_validate.py` printed "inconclusive probe: v1 stays primary";
  `s1_freeze.py` (primary "v1") wrote `s1_picks.py` at 18:59 EST without v2 tables.
  `s1_picks.py` records `SOURCES['launch'] = None` and `LAUNCH_RATIO = None`: that means "not
  used, inconclusive", not "missing"; the probe file is the one named here.
  | case | shallow us/layer | deep_sleep (deep 100%) | deep_real (deep 0%) |
  |---|---|---|---|
  | vicuna_13b ctx 64 | 875.6 | -0.0% | -0.6% |
  | vicuna_13b ctx 320 | 880.9 | -0.1% | -0.5% |
  | mistral_24b ctx 64 | 918.9 | -0.1% | -0.6% |
  | mistral_24b ctx 320 | 916.8 | -0.1% | -0.8% |
  Context, not part of the rule: `deep_sleep` (a valid deep queue) shows no launch change on this
  box, so the launch correction v2 carries (~15% on mig5) does not apply here; the governor-response
  probe (`probes_s1_cpu/probe_cpu_interactions.json`) gives relative CPU speed 0.95-1.04 at every
  busy share (`CLOCK_MODEL = (1.0, ...)` in `s1_picks.py`), so the `clock="schedutil"` sensitivity
  above coincides with `clock="fast"` on mig-s-1. v1's launch input is the v7.1 CPU probe per GPU
  (`launch_us` 21.42-21.58 us on GPUs 0-3).

### Result (scored 2026-11-30, S1 stages A + B + repeat on mig-s-1): 45 / 56 picks in the 2% group, provisional

No S1 acceptance threshold was pre-registered. Mistral-7B's (>= 7 of 9 picks in the 2% group, read as
the same share: >= 11 of 14; median regret <= 1%; worst <= 3%) is applied per model for comparison
only. Provisional: S2's stages C/D repeat the near-best splits and can move a pair's best measured split.

Data: `../logs/s1_stageA` (782 splits), `s1_stageB` (1,055 splits) and `s1_repeat` (a second run of the
graph pick and the A+B best per pair, fastest pairs first; `--stop-at` stopped it at 2:15 pm EST with 39
of 56 jobs complete, 4 cut and 13 not started: 65 rows). Finish checks ALL OK for A and B; every row
`ok`. Each (model, pair) ran on one GPU in all three stages (checked): the model's home GPU, except
Qwen2.5-14B (8,4) on GPU 0 and Mistral-Small-24B (32,2) / (64,2) on GPUs 0 / 1; its pick uses that
GPU's probe set. Measured = median over a split's runs, the three exports pooled. The frozen model was
reproduced first (all 56 picks' predictions equal `PRED_V1` within 0.2 ms). Script: `wip/score_s1.py`.

Regret of the frozen graph ILP pick (0.00% = the pick is the best measured split; **bold** = outside
the 2% group):

| Pair | Microbatches | Vicuna-13B | Llama-2-13B | Qwen2.5-14B | Mistral-Small-24B |
|---|---|---|---|---|---|
| (8,4) | 2 | +0.72% | +0.45% | **+2.92%** | 0.00% |
| (16,8) | 2 | +0.04% | +0.70% | **+2.65%** | 0.00% |
| (32,16) | 2 | +0.75% | +0.47% | +1.91% | 0.00% |
| (64,32) | 2 | +0.67% | +0.72% | +0.82% | +0.58% |
| (8,2) | 4 | **+2.44%** | +1.87% | **+3.21%** | +0.17% |
| (16,4) | 4 | +0.46% | 0.00% | **+2.47%** | 0.00% |
| (32,8) | 4 | +1.12% | 0.00% | +0.98% | +0.35% |
| (64,16) | 4 | +0.54% | +0.18% | +0.99% | 0.00% |
| (16,2) | 8 | 0.00% | +0.24% | **+2.75%** | +1.00% |
| (32,4) | 8 | +0.59% | +0.71% | **+2.56%** | +1.33% |
| (64,8) | 8 | 0.00% | 0.00% | **+2.87%** | 0.00% |
| (32,2) | 16 | +1.42% | +1.17% | **+4.71%** | +0.86% |
| (64,4) | 16 | 0.00% | 0.00% | **+4.80%** | +0.78% |
| (64,2) | 32 | +1.22% | +1.21% | **+4.63%** | +0.91% |

| Model | In the 2% group | Median regret | Worst | Median Kendall tau | Mistral-7B's criteria |
|---|---|---|---|---|---|
| Vicuna-13B | 13 / 14 | 0.63% | 2.44% (8,2) | +0.74 | met |
| Llama-2-13B | 14 / 14 | 0.46% | 1.87% (8,2) | +0.75 | met |
| Qwen2.5-14B | 4 / 14 | 2.70% | 4.80% (64,4) | +0.62 | **none of the three met** |
| Mistral-Small-24B | 14 / 14 | 0.26% | 1.33% (32,4) | +0.88 | met |
| All 4 | 45 / 56 | 0.72% | 4.80% | | |

Qwen2.5-14B, pick vs best measured split (runs in brackets):

| Pair | Best measured | Pick | Regret | 2% group | Rank 0, pick - best |
|---|---|---|---|---|---|
| (8,4) | [38, 6, 3, 1] (2), 54.22 s | [45, 1, 1, 1] (2) | +2.92% | 11 | +7 |
| (16,8) | [40, 5, 2, 1] (2), 56.23 s | [45, 1, 1, 1] (2) | +2.65% | 12 | +5 |
| (32,16) | [36, 8, 3, 1] (2), 59.37 s | [43, 3, 1, 1] (2) | +1.91% | 15 | +7 |
| (64,32) | [32, 11, 4, 1] (2), 66.25 s | [37, 7, 3, 1] (2) | +0.82% | 11 | +5 |
| (8,2) | [28, 14, 5, 1] (2), 81.34 s | [26, 15, 6, 1] (2) | +3.21% | 7 | -2 |
| (16,4) | [29, 13, 5, 1] (1), 82.07 s | [27, 15, 5, 1] (2) | +2.47% | 10 | -2 |
| (32,8) | [29, 13, 5, 1] (2), 84.34 s | [28, 14, 5, 1] (2) | +0.98% | 13 | -1 |
| (64,16) | [30, 13, 4, 1] (1), 88.35 s | [28, 14, 5, 1] (2) | +0.99% | 11 | -2 |
| (16,2) | [26, 14, 6, 2] (2), 125.06 s | [23, 14, 7, 4] (2) | +2.75% | 10 | -3 |
| (32,4) | [26, 14, 6, 2] (1), 127.09 s | [23, 14, 7, 4] (1) | +2.56% | 15 | -3 |
| (64,8) | [26, 13, 6, 3] (1), 130.01 s | [25, 14, 6, 3] (1) | +2.87% | 7 | -1 |
| (32,2) | [24, 13, 7, 4] (1), 204.29 s | [23, 14, 7, 4] (1) | +4.71% | 2 | -1 |
| (64,4) | [24, 13, 7, 4] (1), 207.24 s | [23, 14, 7, 4] (1) | +4.80% | 2 | -1 |
| (64,2) | [24, 13, 7, 4] (1), 365.04 s | [23, 13, 7, 5] (1) | +4.63% | 1 | -1 |

- At 2 microbatches the pick holds 5-7 more layers on rank 0 than the best; at 4-32 microbatches 1-3
  fewer. At 16-32 microbatches the pick is one layer from the best and costs 4.6-4.8%: the 2% group
  holds 1-2 splits there and every one-layer move of the best was measured.
- 4 of the 10 misses have two runs of both the best and the pick ((8,4), (16,8), (8,2), (16,2)); the
  other 6 rest on one run of the best or the pick (pairs the repeat did not reach).

Baselines (context): median regret vs the same best (picks in the 2% group). "Predicted infeasible" =
the memory model says the split does not fit, so stage B never ran it (not a measured OOM).

| Model | Graph ILP | GPipe ILP | Memory 4:2:1:1 | GPC 3:2:1:1 | Even |
|---|---|---|---|---|---|
| Vicuna-13B | +0.63% (13 / 14) | +3.1% (5 / 14) | +7.8% (5 / 14) | +13.1% (0 / 14) | +53.2% (0 / 5; fits at 5 pairs) |
| Llama-2-13B | +0.46% (14 / 14) | +3.0% (6 / 14) | +7.8% (4 / 14) | +13.1% (0 / 14) | +53.4% (0 / 5; fits at 5 pairs) |
| Qwen2.5-14B | +2.70% (4 / 14) | +7.1% (0 / 14) | +18.0% (0 / 14) | +23.8% (0 / 14) | predicted infeasible |
| Mistral-Small-24B | +0.26% (14 / 14) | +1.5% (8 / 14) | +11.8% (0 / 14) | predicted infeasible | predicted infeasible |
| All 4: median, worst | +0.72%, +4.80% (45 / 56) | +3.5%, +16.5% (19 / 56) | +12.1%, +25.5% (9 / 56) | +20.4%, +32.0% (0 / 42) | +53.3%, +56.9% (0 / 10) |

- The graph ILP's regret is <= every measured baseline's at 47 / 56 pairs. The other 9: the GPipe ILP
  pick is ahead by 0.05-0.69 points at Vicuna-13B (64,32) and (64,16), Llama-2-13B (64,32),
  Qwen2.5-14B (64,8) and Mistral-Small-24B (32,4); memory 4:2:1:1 = [20, 10, 5, 5] is itself the best
  measured split at Vicuna-13B and Llama-2-13B (32,2) and (64,2) (graph +1.17% to +1.42%). The graph
  pick is in the 2% group at 8 of the 9 (not Qwen2.5-14B (64,8): +2.87% vs GPipe +2.18%).
- Repeat noise: 65 splits have two runs; their spread (slower / faster - 1) has a median of 0.10-0.30%
  per model, worst 1.11%. The repeat changed the best measured split at 9 pairs and no pair's verdict
  (A + B alone: 45 / 56, median 0.81%, worst 4.80%).
- Coverage: the best measured split rests on one run at 25 / 56 pairs (Vicuna-13B 8, Llama-2-13B 5,
  Qwen2.5-14B 7, Mistral-Small-24B 5), the pick at 17. At 24 pairs some one-layer moves of the best
  (or its rank 2 <-> 3 swap; >= 1 layer per rank, fitting in memory) were never measured: 102 splits
  (Vicuna-13B 17 at 5 pairs, Llama-2-13B 8 at 3, Qwen2.5-14B 25 at 6, Mistral-Small-24B 52 at 10).
  Measuring them can only lower a best, so regret there can only stay or rise (repeats aside). They
  are the input for S2's edge-coverage rule, which is written after this score was seen.
- Sensitivity (`clock="schedutil"` with mig-s-1's governor-response probe): predictions equal the
  primary's at all 1,837 measured splits (slow factor 1.0 changes no term), so the same picks and score.
- Predicted level (not scored): 4.3-8.0% below measured at 2 microbatches, 3.6% below to 0.6% above at
  4-32.
- Model changes follow the agreed sequence (`current.md`, step 6): only where a reproducible miss
  changes the pick; S2's stage C gives the second runs. The Qwen2.5-7B test runs with the frozen setup
  as pre-registered (seal note in its section).

## Development check: probe sets, nothing fitted (2026-11-16)

`graph_placement` with `hardware_constants.CONSTANTS["mig1"]` / `["mig2"]` (probe_sets/*.json from
probe v5 + v3's CPU probes; written by `probe_constants.py`) and `clock="schedutil"`: GPU time
composed from the probe's measured points (step 3: 142/144 within 5%), CPU clock from the
governor probe and the CPU busy time read off the harness code, thread pool from the CPU probe,
split picked by exact search (~13 s for the 9 pairs). Measured: Vicuna-7B single-node default runs
2, 5, 9, 11-14, both boxes pooled. A development check, not the frozen test.

| Pair | Pick (mig1 set) | Measured best | Regret | In the 2% group |
|---|---|---|---|---|
| (16,2) | [17,9,4,2] (mig2 set: [16,9,4,3], 1.2%) | [17,9,4,2] | 0.0% | yes |
| (32,4) | [17,9,4,2] | [17,9,4,2] | 0.0% | yes |
| (32,2) | [16,9,4,3] | [16,9,4,3] | 0.0% | yes |
| (16,4) | [19,9,3,1] | [18,9,4,1] | 1.2% | yes |
| (32,8) | [19,9,3,1] | [19,10,2,1] | 3.2% | no |
| (8,2) | [17,10,4,1] | [18,9,4,1] | 4.6% | no |
| (8,4) | [29,1,1,1] | [26,4,1,1] | 3.9% | no |
| (16,8) | [29,1,1,1] | [22,8,1,1] | 4.7% | no |
| (32,16) | [23,7,1,1] | [20,8,3,1] | 4.7% | no |

Median regret 3.2%, worst 4.7%, 4 of 9 picks in the group: below the proposed acceptance criteria.
Right at 8-16 microbatches; at 2 microbatches it loads rank 0 too much (as on the 80GB box, "Open
points").

**Diagnosis against the events runs** (runs 3 and 11, 195 split runs, Vicuna, default conditions;
scratchpad `diag_clock.py`, `layer_gpu.py`, `step_parts.py`, `whatif.py`). Validation only:
- Clock levels: the model matches the measured level (launch ms per layer) for rank 0 in 191/195
  split runs, ranks 1-3 in 151-158/195. CPU busy shares agree on ranks 0-1; ranks 2-3 run ~8-10
  points busier than modelled (CPU work outside the model).
- Latency error grows with rank 0's layers at (8,4) / (16,8): -1% at [24,6,1,1], -14% at [29,1,1,1].
  In the step: rank 0's own part is 3-6 ms short in every split, and the tail after rank 0's last
  publish is short with 1-2 layers on rank 1 but up to 11 ms long with 4-8 slowed layers there.
- Two input gaps, both from how the probes measure:
  - Launch: the harness launches at 0.67 ms per layer (full clock) and 1.50 (slowed); the model
    uses 0.77 and 1.73 (40 x the probe's 19.3 us, x2.25). The slow factor matches; the base is 15%
    high because the CPU probe times one layer call after a synchronize, cold, while the harness
    launches a stack of layers back to back.
  - GPU: the harness's layer time is 2-9% above the composed one on every rank (rank 0 at (8,4):
    0.885 vs 0.838 ms per layer); the probes ran one slice at a time, the pipeline runs all four.
  - Kernel-level launch / GPU interleaving was checked and is small (~0.3-0.4 ms per microbatch).
- What-ifs with the harness's own values (diagnostic, not adopted): launch 16.8 us and GPU x1.05
  give median regret 1.2%, worst 3.2%, 5/9 in the group; (8,4) then picks its measured winner.
  Still off: (32,8) 3.2%, (32,16) 2.4%, (8,2) / (16,2) 2.2%.

**With probe v6 sets** (launch 18.5 us, concurrency factors ~1; runs 2, 5, 9, 11-15): Vicuna
median regret 2.9-3.1%, worst 4.8%, 4/9 in the group ((8,2) fixed, (16,8) 2.9%, (16,4) 3.1%);
Qwen2.5-7B (run 3's 15 splits per pair, 2 runs each; a second development check) median 1.5%,
worst 2.6%. Diagnostic what-ifs on Vicuna (not adopted): + a GPU gap of 1.2 us per kernel gives
median 1.1%, worst 4.2%, 5/9; + that gap and launch at the harness's 16.8 us gives median 0.8%,
worst 3.2%, 7/9, with (8,4) picking its measured winner. Next: probe v7 measures both (`PROBES.md`).

## What is measured

For every (batch, microbatch) pair in the CSV, the ILP predicts the latency of every measured split:

| Metric | Meaning | Good |
|---|---|---|
| **Median error** | (predicted − measured) / measured, over all rows. + = model too slow | near 0% |
| **p10 / p90** | spread of that error | narrow |
| **Error by N** | median error per number of microbatches N = batch / mb | flat across N |
| **Kendall tau** | does the model order the splits like the measurements? 1 = same order, 0 = random | near 1 |
| **Pick rank** | the split the model thinks is fastest (among measured ones): where it really placed | 1 |
| **Pick penalty** | how much slower that pick really ran than the true best measured split | near 0% |
| **Free pick** | `optimize_placement` over *every* split that fits in memory, flagged if it was measured | — |

Pick rank and pick penalty are what matter for choosing a split. Median error is how far
off the absolute times are.

## How to run

The script below is self-contained. It needs PuLP **3.x** (`pulp<4`: PuLP 4.0 removed
`PULP_CBC_CMD`). Run it from `mig_pp/milp/`. The ILP's own example config in `main()` is
not used: the config here comes from the CSV.

```bash
cd mig_pp/milp
python3 score.py ../../oracle_v2/80gb/40_20_10_10/vicuna/vicuna_13b.csv vicuna_13b
python3 score.py ../../oracle_v2/80gb/40_20_10_10/llama/llama_13b.csv llama_13b
python3 score.py ../../oracle_v2/80gb/40_20_10_10/qwen/qwen_14b.csv qwen_14b
python3 score.py ../../oracle_v2/80gb/40_20_10_10/mistral/mistral_24b.csv mistral_24b
```

Arguments: CSV path, then the model key in `memory_limits.REFERENCE_SHAPES`. The card is
hardcoded to `A100-80GB` (the CSV cannot tell); the slice layout comes from the CSV header.

```python
# score.py -- ILP vs a measured sweep CSV. CSV is for checking only, never fitting.
import statistics, sys, warnings
warnings.simplefilter("ignore")
import pulp_layer_placement as plp
import validate as V

CSV, MODEL = sys.argv[1], sys.argv[2]
rows, gb = V.load_rows(CSV)
cfg = dict(model=MODEL, slice_gb=gb, card="A100-80GB", seq_len=64, max_new_tokens=512,
           samples=8, min_last_rank_layers=1, constants=plp.DEFAULT_CONSTANTS)

pairs = {}
for r in rows:
    pairs.setdefault((r["batch"], r["mb"]), []).append(r)
print(f"{CSV}: {len(rows)} ok rows, {len(pairs)} pairs, layout {gb}")

errs, by_n, taus, ranks, pen, free_info = [], {}, [], [], [], []
for (b, mb), grp in sorted(pairs.items()):
    steps = plp.prepare(cfg, b, mb, 8)
    meas = {}  # split -> (fastest measured ms, predicted ms)
    for r in grp:
        p = plp.evaluate(list(r["split"]), steps, cfg)
        e = (p - r["meas"]) / r["meas"] * 100
        errs.append(e)
        by_n.setdefault(b // mb, []).append(e)
        if r["split"] not in meas or r["meas"] < meas[r["split"]][0]:
            meas[r["split"]] = (r["meas"], p)
    order = sorted(meas, key=lambda s: meas[s][0])  # by measured latency
    pick = min(meas, key=lambda s: meas[s][1])  # model's best measured split
    taus.append(V.kendall_tau([meas[s][1] for s in order], [meas[s][0] for s in order]))
    ranks.append((order.index(pick) + 1, len(order)))
    pen.append((meas[pick][0] - meas[order[0]][0]) / meas[order[0]][0] * 100)
    free, _ = plp.optimize_placement(cfg, b, mb)
    free_info.append((b, mb, free, tuple(free) in meas, order[0]))

s = sorted(errs)
print(f"error% median {statistics.median(errs):+.1f}  p10 {s[len(s)//10]:+.1f}  "
      f"p90 {s[9*len(s)//10]:+.1f}  mean|err| {statistics.mean(abs(e) for e in errs):.1f}")
print("by N: " + "  ".join(f"N={n}:{statistics.median(v):+.0f}%" for n, v in sorted(by_n.items())))
print(f"Kendall tau median {statistics.median(taus):+.2f} (min {min(taus):+.2f}, max {max(taus):+.2f})")
print(f"pick rank median {statistics.median(r for r, _ in ranks):.0f} of "
      f"~{statistics.median(n for _, n in ranks):.0f}, penalty median {statistics.median(pen):+.1f}%, "
      f"worst {max(pen):+.1f}%")
for b, mb, free, measured, best in free_info:
    print(f"  B{b:<2d} mb{mb:<2d} measured best {list(best)}  ILP free pick {free}"
          f"{' (measured)' if measured else ''}")
```

`validate.py` covers the same ground in its own format. This script adds pick penalty,
error by N, and the summary lines used in the tables below.

## Results, 2026-10-17 (40/20/10/10 on A100-80GB, `oracle_v2/80gb/40_20_10_10/`)

Constants: `DEFAULT_CONSTANTS` from `measure_constants.py` on a whole A100 80GB PCIe (job
2302084). No MIG measurements yet.

### Before the fixes

| Model | Median error | Kendall tau | Pick rank | Penalty median / worst |
|---|---|---|---|---|
| vicuna_13b | +56% | 0.48 | 32/46 | +8.1% / — |
| llama_13b | +56% | 0.48 | 32/46 | +8.1% / +9.3% |
| qwen_14b | +40% | 0.16 | 24/41 | +10.1% / +29.3% |
| mistral_24b | +36% | 0.29 | 34/41 | +10.8% / +15.0% |

The error grew with N (up to +68–100% at N=32): a per-microbatch cost was counted too many times.

### Fixes (from code logic and NVIDIA docs, not from the data)

1. **Kernel launch time counted twice.** It was in a layer's GPU time *and* in the CPU
   launch edge `Lc` (F ≥ A + Lc). Now only in `Lc`. Applies to the layers and to the
   per-microbatch extra kernels (rotary, embed, clone, norm/lm_head/argmax).
2. **Slice bandwidth follows memory slices, not GPCs.** NVIDIA MIG docs: each memory slice
   is 1/8 of capacity *and* bandwidth; 3g.40gb has 4/8 of memory but 3/7 of SMs. Bandwidth =
   card peak × memory slices / 8 (`MEMORY_SLICES`), was × GPCs / 7.

### After the fixes

| Model | Median error | p10…p90 | Kendall tau | Pick rank | Penalty median / worst |
|---|---|---|---|---|---|
| vicuna_13b | +8.4% | −10…+16% | 0.67 | 4/46 | +1.5% / +4.3% |
| llama_13b | +8.5% | −10…+16% | 0.66 | 4/46 | +1.1% / +4.5% |
| qwen_14b | +6.6% | −14…+12% | 0.79 | 5/41 | +2.0% / +2.9% |
| mistral_24b | +1.2% | −6…+10% | 0.66 | 2/41 | +1.4% / +3.4% |

Error by N after the fixes:

| Model | N=2 | N=4 | N=8 | N=16 | N=32 |
|---|---|---|---|---|---|
| vicuna_13b / llama_13b | +10% | +9% | +5% | +8% | +4% |
| qwen_14b | −2% | 0% | +9% | +10% | +10% |
| mistral_24b | 0% | +1% | +1% | +8% | +9% |

In plain words: among measured splits, the model's favourite is within 1–2% of the real best
(worst 4.5%) on all four models.

## Open points

- **~10% too slow at N ≥ 16 on qwen_14b / mistral_24b.** Something per microbatch is still too
  big. Suspects: `timing_event_calls` / `send_queue_calls` (never measured), and copy speeds
  measured on the whole GPU (small slices have fewer copy engines). Fix by measuring on
  MIG slices, not by tuning to the CSV.
- **Free picks are mostly unmeasured.** At N=2–4 the ILP picks extreme splits like
  [45,1,1,1] or [36,2,1,1]. For qwen_14b it puts 14–16 layers on rank 1, but the sweep stopped
  at 10. Only running a few of these will tell whether the model is right there.
- **Sweep ranges** (layers per rank 0/1/2/3): vicuna/llama_13b 17–23 / 7–11 / 3–6 / 1–6;
  qwen_14b 20–28 / 8–10 / 5–9 / 1–9; mistral_24b 18–23 / 7–10 / 4–7 / 1–5.

## Sandbox: boundary gap from probe v7, scored at full clock vs run 17 (2026-11-25)

Not in the repo's ILP yet (sandbox copy of `graph_placement.terms()`: GPU time per layer +
kernels x the slice's measured gap per kernel, `boundary_gap` from probe v7, interpolated in
log(mb); the same per kernel outside the layers). Probe set: mig4 v7 (`probe_constants.py`; v3's
`probe_cpu_interactions.json` copied in, as before). `clock="fast"`, scored against run 17's
`performance` + GPU-locked data on mig3 (problem pairs: mean of blocks 2 + 3; stable pairs: block 5,
one run). Scored at full clock at the user's request (2026-11-25); the main-score decision is open.

| | No gap | Gap, GPU side (queued) | Gap, live |
|---|---|---|---|
| Median regret | 0.85% | 0.00% | 0.00% |
| Worst regret | 3.51% | 3.51% | 3.51% |
| Pick in the 2% group | 6/8 | 7/8 | 7/8 |
| Median prediction error | -6.5% | -5.5% | -5.0% |
| Median Kendall tau | 0.69 | 0.76 | 0.78 |

Live gap, per pair: winner at (8,2), (16,4), (32,8), (16,2), (32,4); (16,8) [23,6,2,1] (0.04%, a
tie); (8,4) [27,3,1,1] +1.6% (in the group; still rank-0 heavy); (32,16) [22,7,2,1] vs measured
[21,7,3,1] +3.5% under every variant, tau 0.15: the open pair.

- (32,2), scored later the same day against P2's (32,2) at max on mig4 (53/53 ok, one run; probes and
  benchmark from the same box): pick [16, 9, 4, 3] = measured best (0.00%), free pick the same, tau
  0.94 with the live gap (0.92 without). With it, 8 of 9 pairs in the 2% group; (32,16) is the only miss.
- The absolute level (predictions 4-9% fast) is not a target (user, 2026-11-25): picks and ranking are.
- Caveats: probes from mig4, benchmark from mig3; block 5 is one run per split.

## Pre-registered: (32,16) and (16,8) at max + 1 thread (written 2026-11-25, before the run)

Purpose: check the condition planned for S runs (`performance` + GPU locked + `OMP_NUM_THREADS=1`,
the thread setting torchrun uses for multi-process jobs) and the ILP under it, before S1.
(32,16) is the pair where the receive copy pools at default threads (mb 16 x 4096 = 65,536 >
32,768); (16,8) is the control (same 2 microbatches, 32,768: never pooled).

Model: sandbox `graph_placement` (not the repo's), probe set mig4 (probe v7), live boundary gap,
no pool term (1 thread), `clock="fast"`, exact search. Picks, frozen before the data:

| Pair | Frozen pick | Predicted | In the measured list |
|---|---|---|---|
| (32,16) | [23, 6, 2, 1] | 43.50 s | NEAR_BEST + BY_PAIR (62 splits; includes run 10's 13) |
| (16,8) | [23, 6, 2, 1] | 36.10 s | NEAR_BEST + BY_PAIR (48) |

List for (32,16) changed from NEAR_BEST (58) to NEAR_BEST + BY_PAIR (62) before any data (2026-11-25),
so run 10's 13 one-thread splits are measured again on the same box. Run: `clock_study.sh` with
VALIDATE="32,16;16,8", VALIDATE_PASSES=2 (forward, reversed), THREADS=1, max (~5.7 h).

Added before any data (2026-11-25, after a review): (32,16) once more with torch's default threads
(`CONTRAST="32,16"`, step condition `max`), between the two 1-thread passes, so the thread effect
is measured on one box with drift balanced. Not a pick test. Run total ~7.4 h.

Pass: pick within 2% of the measured best (median of the passes); also report regret and
Kendall tau over the list. Context: at default threads (run 17 max) [23, 6, 2, 1] was +12.2% at
(32,16); run 10 (1 thread) did not measure it. Below the threshold, 1 thread vs default threads
differ by a uniform 0.6-1.1% (box offset) with the same winners (run 10 vs run 17 max, 8 pairs).

### Result (scored 2026-11-26, P3 Run A on mig5): PASS at both pairs

Data `../logs/mig5_p3_runA/` (`clock_study.sh`, commit 2f814f3; steps `clock_blk01_max-t1_*` and
`clock_blk03_max-t1_*`, the two 1-thread passes, forward then reversed; `clock_blk02_max_b32_mb16`,
the default-thread contrast, is not part of the pick test). Harness: 62 / 48 / 62 / 62 / 48 rows, all
`ok`; governor and GPU clock restored at the end. Measured = median of the two 1-thread passes.

| Pair | Measured best | Frozen pick [23, 6, 2, 1] | Regret | Rank | Kendall tau (list) | Verdict |
|---|---|---|---|---|---|---|
| (32,16) | [21, 8, 2, 1], 47.64 s | 47.91 s | +0.57% | 4 / 62 | +0.87 | **PASS** |
| (16,8) | [22, 7, 2, 1], 39.96 s | 40.17 s | +0.52% | 2 / 48 | +0.73 | **PASS** |

- 2% groups: (32,16) 13 splits, (16,8) 10 splits; the pick is in both.
- Repeat difference pass 1 vs pass 2: median 0.16% / 0.21%, worst 1.35% / 1.09%.
- Reproduction: the sandbox model (setup above) gives [23, 6, 2, 1] at 43.50 s / 36.10 s, equal to
  the pre-registered values; tau uses its predictions for every split in the list.
- Predicted level ~9% below measured (43.50 vs 47.91 s): not a target (picks and ranking are).

## Pre-registered: Mistral-7B, blind test #1 (written 2026-11-26, before any Run B data is opened)

Data to score against: P3 Run B on mig5 (steps `mistral7b_clock_blk01_max-t1_*`, then step 2 and the
confirmation repeats), main condition (`performance` + GPU locked at 1410 MHz + `OMP_NUM_THREADS=1`),
20/10/5/5. Run B step 1 started Thu 11/26 6:35 pm EST; nothing of it has been read.

Model (frozen): `mig_pp/milp/graph_placement.py` with the kernel-boundary gap (moved from the sandbox
2026-11-26; identical to the sandbox Run A passed with: 448 predictions equal, exact-search picks
equal at 9/9 pairs; pinned by `tests/test_frozen_picks.py`). Commit: the one that adds this section.
Probe set `probe_sets/mig5.json` (probe v7.1, same card and condition as Run B), `gap_mode="live"`, no
pool term (the set has none), `clock="fast"`, exact search (`optimize_placement`), model `mistral_7b`,
seq_len 64, max_new_tokens 512, samples 8, min_last_rank_layers 1.

| Pair | Frozen pick | Predicted | In Run B step 1 (136 splits) |
|---|---|---|---|
| (8,4) | [27, 3, 1, 1] | 31.00 s | yes |
| (16,8) | [27, 3, 1, 1] | 31.81 s | yes |
| (32,16) | [26, 4, 1, 1] | 34.69 s | yes |
| (8,2) | [19, 9, 3, 1] | 49.89 s | yes |
| (16,4) | [19, 9, 3, 1] | 50.40 s | yes |
| (32,8) | [20, 8, 3, 1] | 51.56 s | yes |
| (16,2) | [16, 9, 4, 3] | 77.34 s | yes |
| (32,4) | [17, 9, 4, 2] | 78.53 s | yes |
| (32,2) | [16, 9, 4, 3] | 130.27 s | yes |

Per pair: pass = pick within 2% of the best measured split (median of its runs). Report regret,
rank, Kendall tau over the measured list, and n of 9 picks in the 2% group.

**Acceptance (proposed by Claude, approved by the user 2026-11-27, before any Run B data is opened):** the blind test
passes when all three hold: **at least 7 of 9 picks in the 2% group**, **median regret <= 1%**,
**worst regret <= 3%**. Kendall tau and the baselines' regret are reported as context, with no
threshold. Basis: development model at full clock 8/9 in the group, median 0-0.85% (sandbox section
above); Run A +0.52% / +0.57%.

**What is scored:** Run B steps 1-3 only (`TO-DO.md` holds the step 2 and step 3 rules, fixed
2026-11-27). Measured value = median over a split's runs; the best measured split and the 2% group
come from those medians. Step 3 repeats every split within 3% of the best plus the frozen picks and
the baselines. The later pass on mig5 (rank 0 = 25, ranks 2/3 swapped) does not change this score; if
it finds a faster split, regret against it is reported separately as a sensitivity result.

**Seal note:** oracle_v2's Mistral-7B best splits (`schedutil`, cross-node, not this setup) were seen
by the user and Claude on Thu 11/26 5:35 pm EST, before this freeze. The picks above come
mechanically from the frozen model and probe set; no setting was chosen with Mistral in mind (the
setup is Run A's pre-registered one with the probe set swapped to the same-card mig5 set).

### Baselines for the Mistral-7B blind test (frozen 2026-11-26, before any Run B data is opened)

Primary model: the graph ILP above. Baselines, scored the same way (regret vs the best measured split):

| Pair | Even | GPC-proportional 3:2:1:1 | Memory-proportional 4:2:1:1 | GPipe ILP pick (predicted) |
|---|---|---|---|---|
| (8,4) | [8, 8, 8, 8] | [14, 9, 5, 4] | [16, 8, 4, 4] | [20, 10, 1, 1] (28.65 s) |
| (16,8) | [8, 8, 8, 8] | [14, 9, 5, 4] | [16, 8, 4, 4] | [20, 10, 1, 1] (29.82 s) |
| (32,16) | [8, 8, 8, 8] | [14, 9, 5, 4] | [16, 8, 4, 4] | [20, 10, 1, 1] (32.81 s) |
| (8,2) | [8, 8, 8, 8] | [14, 9, 5, 4] | [16, 8, 4, 4] | [16, 9, 3, 4] (44.35 s) |
| (16,4) | [8, 8, 8, 8] | [14, 9, 5, 4] | [16, 8, 4, 4] | [18, 10, 1, 3] (45.26 s) |
| (32,8) | [8, 8, 8, 8] | [14, 9, 5, 4] | [16, 8, 4, 4] | [18, 10, 3, 1] (47.21 s) |
| (16,2) | [8, 8, 8, 8] | [14, 9, 5, 4] | [16, 8, 4, 4] | [16, 9, 3, 4] (71.45 s) |
| (32,4) | [8, 8, 8, 8] | [14, 9, 5, 4] | [16, 8, 4, 4] | [16, 9, 3, 4] (72.91 s) |
| (32,2) | [8, 8, 8, 8] | [14, 9, 5, 4] | [16, 8, 4, 4] | [16, 9, 3, 4] (125.65 s) |

- GPipe ILP: `mig_pp/milp/gpipe_placement.py`, the same inputs as the graph ILP (its stage times are the
  graph ILP's step terms, gap included: mig5 set, live gap, `clock="fast"`); only the step law differs
  (fill + (N-1) x slowest stage). Exact search; equals brute force at (32,16) and (32,2).
- Even, GPC- and memory-proportional are rules, not models. A profile-based stage balancer is not a
  separate baseline: the GPipe law with probed stage times is that approach in exact form.
- In Run B step 1 already: GPC- and memory-proportional, GPipe at (8,4) (16,8) (32,16) (32,8). Added to
  step 2 (all fit in memory): [8, 8, 8, 8] at all 9 pairs; GPipe [16, 9, 3, 4] at (8,2) (16,2) (32,4)
  (32,2) and [18, 10, 1, 3] at (16,4).
- **Primary model rule (user, 2026-11-26):** the graph ILP stays primary; the GPipe ILP is a
  comparison and would only become primary if it scores better than the graph ILP. If that switch is
  made on Run B data, the paper must say the primary was chosen after scoring the blind test (Mistral
  then is no longer a blind test for the chosen model; the held-out main-condition Qwen2.5-7B run
  on mig5 would be its first unseen test, and that run is not fully blind either: Qwen's
  default-condition development check is already scored above).

### Result (scored 2026-11-28, P3 Run B on mig5): PASS

Data: `../logs/mig5_p3_runB_step1`, `_step2`, `_step3`, `_step3b` (step names `mistral7b_clock_`,
`_s2_`, `_s3_`, `_s3b_`); finish checks ALL OK (136 x 9, 86, 116, 17 splits, every row `ok`); noise
check: 8 pairs ok, (8,2) median repeat difference 0.52% (> 0.5%) -> its 17-split confirmation set
ran a 3rd time, as the rule says. Measured = median over a split's runs (picks and bests: 2 runs,
3 at (8,2)). Frozen model reproduced first (`tests/test_frozen_picks.py`, commit d536f06). Script:
`wip/score_mistral7b_runB.py`.

| Pair | Best measured | Frozen pick | Regret | Rank | Kendall tau (list) | Verdict |
|---|---|---|---|---|---|---|
| (8,4) | [23, 6, 2, 1], 35.12 s | [27, 3, 1, 1], 35.29 s | +0.48% | 2 / 142 | +0.86 | in group |
| (16,8) | [23, 6, 2, 1], 36.28 s | [27, 3, 1, 1], 36.68 s | +1.10% | 5 / 142 | +0.81 | in group |
| (32,16) | [23, 6, 2, 1], 38.81 s | [26, 4, 1, 1], 39.43 s | +1.61% | 8 / 142 | +0.84 | in group |
| (8,2) | [20, 9, 2, 1], 51.53 s | [19, 9, 3, 1], 51.68 s | +0.30% | 3 / 149 | +0.77 | in group |
| (16,4) | [20, 9, 2, 1], 52.08 s | [19, 9, 3, 1], 52.15 s | +0.14% | 2 / 145 | +0.77 | in group |
| (32,8) | [20, 9, 2, 1], 53.60 s | [20, 8, 3, 1], 55.00 s | +2.62% | 9 / 146 | +0.78 | **miss** |
| (16,2) | [17, 9, 4, 2], 79.84 s | [16, 9, 4, 3], 81.05 s | +1.51% | 4 / 147 | +0.90 | in group |
| (32,4) | [17, 9, 4, 2], 81.41 s | [17, 9, 4, 2] | 0.00% | 1 / 146 | +0.93 | best |
| (32,2) | [16, 9, 4, 3], 134.72 s | [16, 9, 4, 3] | 0.00% | 1 / 151 | +0.96 | best |

**Acceptance: 8 / 9 picks in the 2% group (>= 7), median regret 0.48% (<= 1%), worst 2.62% (<= 3%):
PASS on all three.** Median Kendall tau +0.84 (context).

Baselines (context), regret vs the same best:

| Baseline | Median | Worst | In 2% group |
|---|---|---|---|
| Even [8, 8, 8, 8] | +50.9% | +60.4% | 0 / 9 |
| GPC 3:2:1:1 [14, 9, 5, 4] | +10.7% | +23.3% | 0 / 9 |
| Memory 4:2:1:1 [16, 8, 4, 4] | +9.9% | +21.6% | 1 / 9 ((32,2) +0.23%) |
| GPipe ILP (frozen picks) | +8.3% | +12.5% | 1 / 9 ((32,2) +1.79%) |

- The graph ILP has the lower regret at all 9 pairs: it stays primary, and Mistral-7B is a clean
  blind test for it (primary model rule above).
- Predicted level 3-13% below measured (-12 to -13% at 2 microbatches, -3 to -6% at 4-16): not
  scored (picks and ranking are).
- The rank 0 = 25 / ranks 2-3 swapped pass (`runB_post`) has not run; if it finds a faster split,
  regret against it is reported as a sensitivity result, separately.
- **Correction (2026-12-30): `runB_post` did run** (mig5, main condition `max-t1`, Mon 2026-11-30
  06:09 to Tue 2026-12-01 08:21 UTC, 9 pairs x 88 splits, 792 configs, all `ok`; export
  `logs/mig5_p3_runB_post`, the last run block of its manifest). It was missed when this section was
  scored. Re-scored with it (`wip/score_mistral7b_runB.py` + that export): 225-227 splits per pair
  instead of 142-151, **no faster split at any pair, the best split unchanged at all 9**, so the graph
  ILP's result is unchanged: 8 / 9 in the 2% group, median regret 0.48%, worst 2.62% ((32,8)), PASS.
  Median Kendall tau +0.84 -> +0.87. Baselines: even, GPC and memory unchanged; GPipe ILP worst
  +12.5% -> +12.26% (its picks got extra runs), median +8.26% unchanged. No sensitivity result is needed.

## Vicuna-7B re-scored with the frozen setup (2026-11-28; development model, not a blind test)

The frozen setup Mistral-7B was scored with (graph ILP, probe set `probe_sets/mig5.json` v7.1,
`gap_mode="live"`, no pool term, `clock="fast"`, exact search, seq_len 64, max_new_tokens 512,
samples 8, min_last_rank_layers 1), model `vicuna_7b`, so both families sit in one table. Vicuna is
the development model: this is a re-score, not a blind test. Data: only what counts under the main
condition (`runs.md`): run 17's max blocks (mig3 = mig5's card; blocks 2 + 3 at (8,4) (16,8) (16,4)
(8,2), block 5 at (32,8) (16,2) (32,4)), P3 Run A's two 1-thread passes ((32,16), (16,8)), P2's
(32,2) at max (mig4, a different card) and the top-up (baselines, mig5, 2 passes). Measured =
median over a split's runs, all sources pooled. Script: `wip/score_vicuna7b_frozen.py`.

| Pair | Best measured | Frozen pick | Runs (pick) | Regret | Rank | Kendall tau (list) |
|---|---|---|---|---|---|---|
| (8,4) | [23, 6, 2, 1], 36.32 s | [27, 3, 1, 1] | 2 | +1.61% | 8 / 51 | +0.73 |
| (16,8) | [22, 7, 2, 1], 40.04 s | [23, 6, 2, 1] | 4 | +0.27% | 2 / 49 | +0.71 |
| (32,16) | [21, 8, 2, 1], 47.64 s | [23, 6, 2, 1] | 2 | +0.57% | 4 / 63 | +0.85 |
| (8,2) | [19, 9, 3, 1], 50.99 s | the same | 2 | 0.00% | 1 / 40 | +0.76 |
| (16,4) | [19, 9, 3, 1], 53.85 s | the same | 2 | 0.00% | 1 / 53 | +0.81 |
| (32,8) | [19, 9, 3, 1], 59.79 s | the same | 1 | 0.00% | 1 / 37 | +0.83 |
| (16,2) | [17, 9, 4, 2], 80.08 s | [16, 9, 4, 3] | 1 | +1.08% | 2 / 50 | +0.76 |
| (32,4) | [17, 9, 4, 2], 85.26 s | the same | 1 | 0.00% | 1 / 48 | +0.85 |
| (32,2) | [16, 9, 4, 3], 135.12 s | the same | 1 | 0.00% | 1 / 53 | +0.95 |

**9 / 9 picks in the 2% group, median regret 0.00%, worst 1.61%** (Mistral's acceptance, for
comparison only: >= 7 / 9, <= 1%, <= 3%). Median Kendall tau +0.81.

| Baseline | Median | Worst | In 2% group |
|---|---|---|---|
| Even [8, 8, 8, 8] (fits at (8,4), (8,2), (16,2) only) | +49.1% | +51.0% | 0 / 3 |
| GPC 3:2:1:1 [14, 9, 5, 4] | +9.4% | +21.4% | 0 / 9 |
| Memory 4:2:1:1 [16, 8, 4, 4] | +8.7% | +19.6% | 1 / 9 ((32,2) +0.76%) |
| GPipe ILP (same frozen inputs) | +4.9% | +10.1% | 2 / 9 ((32,16) +2.00%, (32,2) 0.00%) |

- The graph ILP beats or ties every baseline at every pair.
- Caveats: (32,8), (16,2), (32,4) and (32,2) rest on one run per split (run 17 block 5, P2), not the
  >= 2 runs Mistral's near-best splits had; (32,2) is from another card (mig4); run 17 ran default
  threads, which counts at those 8 pairs only through the pool-threshold argument (`runs.md`).

**Both families, frozen setup, main condition:** 17 of 18 pairs in the 2% group; the one miss is
Mistral-7B (32,8) at +2.62% (`problems.md`).


## Pre-registered: Qwen2.5-7B, held-out main-condition test (written 2026-11-29, before any Qwen step-1 data is opened)

Not fully blind: Qwen2.5-7B's default-condition development check (PCIe run 3, head-only splits) is
already scored above; say so in the paper. Data to score against: P3 Qwen on mig5, steps 1-3
(`qwen7b_s1_` from Sat 11/28 7:12 pm EST, then `qwen7b_s2_`, `qwen7b_s3_`, and `qwen7b_s3b_` if the
noise check flags pairs), main condition (`performance` + GPU locked at 1410 MHz +
`OMP_NUM_THREADS=1`), 20/10/5/5, the same 9 pairs as Mistral-7B. Nothing of step 1 has been read; it
is still running at the time of writing.

Model (frozen): the Mistral-7B setup with model `qwen_7b` (28 layers): `graph_placement.py`, probe set
mig5 (`hardware_constants.CONSTANTS["mig5"]`, probe v7.1), `gap_mode="live"`, no pool term,
`clock="fast"`, exact search, seq_len 64, max_new_tokens 512, samples 8, min_last_rank_layers 1.
**Primary: v1** (S1's decision, the same version for every model). v2 (launch_us x mig5's probe v7.2
deep_real / shallow ratio, no clock mode) is frozen beside it only if that probe keeps the queue deep
in >= 90% of stacks. Picks: `qwen7b_picks.py`, written by `qwen7b_freeze.py` after this section and
before step 1's data is opened; its GRAPH / GPIPE tables are the scored picks.

**Acceptance (user, 2026-11-29: the same as Mistral-7B):** the test passes when all three hold: **at
least 7 of 9 picks in the 2% group**, **median regret <= 1%**, **worst regret <= 3%**. Per pair:
pass = pick within 2% of the best measured split (median of its runs). Kendall tau, the GPipe ILP
pick's and the baselines' regret, and v2 (if frozen) are reported as context, with no threshold.

**What is scored:** steps 1-3 (+ the 3rd run where flagged), by the Run B rules (`runb_lists.py`,
`runb_noise_check.py`, model `qwen_7b`). Measured value = median over a split's runs.

**Baselines (rule, 28 layers):** memory-proportional [14, 7, 4, 3] fits at all 9 pairs and is
measured. Even [7, 7, 7, 7] and GPC-proportional [12, 8, 4, 4] do not fit at any pair (memory model:
rank 3's 5GB slice beside the 152k-vocab head); they are never run and are reported as "predicted
infeasible", not as measured OOMs.

**Seal note (2026-11-30):** S1's score, Qwen2.5-14B's misses included (4 / 14 in the 2% group, worst
+4.80%; "S1 clock mode", "Result"), was seen by the user and Claude on Mon 11/30 before 4:00 pm EST:
before this freeze (`qwen7b_freeze.py`, not yet run) and before Qwen-7B's step-1 data reached the Mac
(exported on mig5, not copied). The setup above is fixed and the freeze is mechanical; nothing in it is
chosen with the Qwen2.5-14B result in mind.

**Freeze record (2026-11-30):** `qwen7b_picks.py` was written Mon 11/30 4:54 pm EST, v1 only. Probe v7.2
on mig5 was skipped on the user's call (GPU time), so no v2 exists (it was context only). Step 1's
export reached the Mac at 4:24 pm; before the freeze only its row counts and statuses were checked (909
rows, all `ok`), no latency. Also seen before the freeze: a per-rank check of S1 (validation only;
measured layer-stack time vs the ILP's per-layer prediction, Qwen2.5-14B and Llama-2-13B alike).
`qwen7b_freeze.py` with `skip_launch_probe=True` (command in its docstring) regenerates the file
byte-identical.

| Pair | Frozen pick | Predicted | GPipe ILP pick |
|---|---|---|---|
| (8,4) / (16,8) / (32,16) | [21, 4, 2, 1] | 33.32 / 34.04 / 35.19 s | [17, 9, 1, 1] |
| (8,2) / (16,4) / (32,8) | [16, 8, 3, 1] | 48.45 / 48.80 / 49.69 s | [14, 8, 4, 2] |
| (16,2) / (32,4) | [15, 8, 4, 1] | 74.06 / 74.89 s | [14, 8, 4, 2] |
| (32,2) | [14, 8, 4, 2] | 125.01 s | [14, 8, 4, 2] |

### Result (scored 2026-12-01, P3 Qwen on mig5, steps 1-3): PASS

Data: `../logs/mig5_p3_qwen_step1` (101 splits x 9 pairs), `_step2` (32 splits over the 6 pairs with
unmeasured one-layer moves; (16,2), (32,4), (32,2) had none), `_step3` (62 splits: the 3% group after
steps 1-2 + picks + baselines, all 9 pairs). Every row `ok`. Noise check (`runb_noise_check.py`): all 9
pairs ok (median repeat difference 0.07-0.27%, worst split 1.11%), no 3rd run. Every best and every pick
has 2 runs. Measured = median over a split's runs. Script: `wip/score_qwen7b.py` (FINAL inputs).

| Pair | Best measured | Frozen pick | Regret | Rank | Kendall tau (list) | Verdict |
|---|---|---|---|---|---|---|
| (8,4) | [18, 6, 3, 1], 37.62 s | [21, 4, 2, 1] | +1.90% | 7 / 112 | +0.79 | in group |
| (16,8) | [18, 6, 3, 1], 38.33 s | [21, 4, 2, 1] | +1.44% | 4 / 110 | +0.80 | in group |
| (32,16) | [18, 6, 3, 1], 39.59 s | [21, 4, 2, 1] | +2.16% | 9 / 110 | +0.75 | **miss** |
| (8,2) | [15, 8, 4, 1], 51.38 s | [16, 8, 3, 1] | +1.24% | 2 / 102 | +0.82 | in group |
| (16,4) | [15, 8, 4, 1], 52.12 s | [16, 8, 3, 1] | +0.77% | 2 / 102 | +0.84 | in group |
| (32,8) | [15, 8, 4, 1], 53.11 s | [16, 8, 3, 1] | +0.59% | 2 / 102 | +0.86 | in group |
| (16,2) | [15, 8, 4, 1], 78.46 s | the same | 0.00% | 1 / 101 | +0.93 | best |
| (32,4) | [15, 8, 4, 1], 79.46 s | the same | 0.00% | 1 / 101 | +0.92 | best |
| (32,2) | [14, 8, 4, 2], 129.55 s | the same | 0.00% | 1 / 101 | +0.96 | best |

**Acceptance: 8 / 9 picks in the 2% group (>= 7), median regret 0.77% (<= 1%), worst 2.16% (<= 3%):
PASS on all three.** Median Kendall tau +0.84 (context).

| Baseline | Median | Worst | In 2% group |
|---|---|---|---|
| Even [7, 7, 7, 7], GPC [12, 8, 4, 4] | predicted infeasible, never run | | |
| Memory 4:2:1:1 [14, 7, 4, 3] | +12.6% | +13.7% | 0 / 9 |
| GPipe ILP (frozen picks) | +4.3% | +9.0% | 3 / 9 ((16,2) +0.63%, (32,4) +0.62%, (32,2) 0.00%) |

- The graph ILP's regret is <= every measured baseline's at all 9 pairs; it stays primary.
- Step 2 found no faster split: every pair's best after step 3 is its step-1 best. Step 1 alone gave
  8 / 9, median 0.81%, worst 2.49%; the repeat moved no verdict.
- At 2 microbatches the pick holds 3 more layers on rank 0 than the best (the S1 direction, smaller
  than Qwen2.5-14B's 5-7); at 4 microbatches one layer more on rank 0 (rank 2 one less).
- Predicted level 3.5-13% below measured (-13% at 2 microbatches): not scored.
- **Frozen setup on the 40GB card, main condition, blind / held-out:** Mistral-7B 8 / 9, Qwen2.5-7B 8 / 9.

## Pre-registered: Llama-2-7B, held-out main-condition test (written 2026-12-02 5:45 pm EST, before any Llama data reaches the Mac)

**Status of the data:** step 1a (pairs (8,4), (16,8), (32,16), (8,2), (16,4), (32,8); `llama_step1a`)
finished on mig5 Wed 12/2 11:16 am EST and has not been exported to the Mac; step 1b ((16,2), (32,2))
starts Wed 12/2 ~6 pm EST, step 1c ((32,4)) later. No Llama-2-7B data exists on the Mac (none in
oracle_v2 either). Not fully independent: Llama-2-7B has Vicuna-7B's shapes (Vicuna-7B is a
Llama-2-7B fine-tune), and Vicuna-7B is a development model (re-scored above, 9 / 9); the picks are
therefore Vicuna-7B's. What is new is the measured surface of a different checkpoint on the same card.

**Model (frozen): v1**, the setup Mistral-7B and Qwen2.5-7B passed with: `graph_placement.py`, probe set
mig5 (v7.1), `gap_mode="live"`, no pool term, `clock="fast"`, exact search, seq_len 64, max_new_tokens
512, samples 8, min_last_rank_layers 1. No v2 (none was built for any model). Picks: `llama7b_picks.py`,
written by `llama7b_freeze.py` Wed 12/2 5:43 pm EST (it stops unless the picks equal Vicuna-7B's).
The S2 v1.1 draft below does not apply to this test.

| Pair | Frozen pick | Predicted | GPipe ILP pick |
|---|---|---|---|
| (8,4) | [27, 3, 1, 1] | 32.51 s | [20, 10, 1, 1] |
| (16,8) / (32,16) | [23, 6, 2, 1] | 36.28 / 43.50 s | [20, 10, 1, 1] |
| (8,2) | [19, 9, 3, 1] | 49.97 s | [18, 10, 3, 1] |
| (16,4) | [19, 9, 3, 1] | 51.54 s | [16, 9, 3, 4] |
| (32,8) | [19, 9, 3, 1] | 56.38 s | [18, 10, 1, 3] |
| (16,2) | [16, 9, 4, 3] | 77.77 s | [16, 9, 3, 4] |
| (32,4) | [17, 9, 4, 2] | 81.92 s | [16, 9, 3, 4] |
| (32,2) | [16, 9, 4, 3] | 131.18 s | [16, 9, 4, 3] |

**Acceptance (the same as Mistral-7B and Qwen2.5-7B):** passes when all three hold: **at least 7 of 9
picks in the 2% group**, **median regret <= 1%**, **worst regret <= 3%**. Kendall tau, the GPipe ILP
pick and the baselines are context, no threshold.

**What is scored:** steps 1-3 (+ 3rd run where the noise check flags), Run B rules, measured value =
median over a split's runs. Step 1 = `llama7b_40gb_split_order` (Mistral-7B's step-1 list minus the
memory model's predicted OOMs), exported in three parts (1a, 1b, 1c) and merged. Every graph pick is in
step 1's list. Frozen picks and baselines missing from it that fit in memory are measured first in step 2
(`runb_lists.step2_list`, rule (c), always) and repeated in step 3, as for Mistral: the GPipe picks at
(16,4), (32,8), (16,2), (32,4) and even [8, 8, 8, 8] at (8,4), (8,2), (16,2) (7 splits).

**Baselines (rule, 32 layers):** even [8, 8, 8, 8] fits only at (8,4), (8,2), (16,2) (memory model;
elsewhere "predicted infeasible"; not in step 1's list, measured from step 2); GPC 3:2:1:1 [14, 9, 5, 4] and memory 4:2:1:1 [16, 8, 4, 4] fit at
all 9 and are in step 1.

**Seal note:** seen before this freeze: S1's score (Qwen2.5-14B misses), the Qwen2.5-7B PASS, the
Qwen2.5-14B diagnosis and its what-ifs (none adopted), the S2 v1.1 draft. None changes v1; the freeze
is mechanical.

## Pre-registered: S2 v1.1 (gap divisor fix + gap probe at more microbatch sizes), tested on fresh pairs (written 2026-12-02, revised and SEALED 2026-12-13 on the user's OK, before any S2 data exists)

**Sealed.** The thresholds, the four-version design and the lease priority below were fixed on
2026-12-13, before the S2 probe ran and before any S2 measurement existed. Nothing in this section is
to be edited once S2 data is opened; a later change goes in a new section with its own date, and the
original stays as written. The 2026-12-13 revision (two acceptance criteria instead of one, four
versions instead of two, the divisor fix named as part of v1.1) was made in response to code review of
the probe, not to any measurement.

**Why, from the mechanism (S1 is the diagnosing data, so S1 scores of v1.1 are post-hoc and labelled so).**
v1 reads the live kernel-boundary gap at microbatch sizes 1, 8 and 32 and interpolates in log(microbatch
size). On mig-s-1's 40GB slice the gap at size 1 (3.08-3.55 us per kernel) is about twice the gap at 8
and 32 (~1.4-1.6 us), so sizes 2-4 sit on the steepest, unmeasured part of the curve. v1.1 measures
them instead of interpolating.

**v1.1 = v1 with two changes (revised 2026-12-13, after the second review; still before any S2 data).**
The 2026-12-02 draft called this "one change". It is two, because a probe bug was found on 2026-12-13
and fixed before the probe runs:

1. **The gap's divisor (bug fix).** `boundary_gap` divided the stack's total idle time by the kernel
   count *including* Memcpy/Memset, while `graph_placement` multiplies the per-kernel rate by the
   layer's **compute**-kernel count from `layer_ops.layer_us`. Two conventions, and they differ by a
   different amount at each microbatch size, so the error varied across the curve: on mig-s-1's 40GB
   slice the gap term was charged ~17% low at mb 1, ~2% low at mb 8 and correct at mb 32. The probe now
   records both counts and divides by the compute count. The ILP is unchanged -- it always expected a
   per-compute-kernel rate; the probe supplied the wrong one.
2. **The gap at microbatch sizes 1, 2, 4, 8, 16, 32** instead of 1, 8, 32 (`PRIMITIVE_CONFIG["gap_mb"]`),
   measuring the steep part of the curve instead of interpolating across it.

Probe method otherwise unchanged (8 generic decode layers, ctx 320, 5 windows, `gap_mode="live"`), plus
`kernel_names`: the compute kernels by name, recorded from one window per size, so the count is
explained from measurement. **No claim is made that the count differences are allocator memsets** -- the
S1 counts per layer are 40GB 48 / 41 / 40 and 20GB 48 / 45 / 41 at mb 1 / 8 / 32 but 10GB 40 / 42 / 41,
which rises, so that story does not fit and the names will settle it. If a kernel the op list does not
model shows up by name (e.g. a flash-attention split-KV combine), that is a finding about `layer_ops`
affecting every model's GPU term, reported separately and **not** folded into v1.1.

Run once by `s_study.sh probes` at the start of S2 on every slice of all 4 GPUs, main condition. **Its
values go in as measured, whatever they are. No re-probe.** Everything else is v1's: S2's own probe set
per GPU, `clock="fast"`, no pool term, exact search, >= 1 layer per rank.
- Check (Mac, 2026-12-02): probe points added at 2 / 4 / 16 with v1's interpolated values leave every
  prediction identical (216 / 216; scratchpad `gap_identity.py`). So the added points change predictions
  only through measured values.
- Check (Mac, 2026-12-13): the frozen-pick tests reproduce all S1 picks after the divisor fix, since the
  fix changes what the probe *records*, not how the graph composes it.
- Not in v1.1: no launch change (probe v7.2 on mig-s-1 showed no deep-queue change, "S1 clock mode"; and
  per-slice launch would need `launch_us` plumbed per slice through `probe_constants` and
  `graph_placement`, not a probe-only change), no "flat below 8" rule, no ratio from run logs, no
  what-if from the S1 diagnosis.

**Test data: fresh pairs, never measured on any box** (S1, P runs and oracle_v2 have batch 8/16/32/64 only):
(24,8) and (48,16) at 3 microbatches, (24,4) and (48,8) at 6, (24,2) and (48,4) at 12, for all 4 S
models: 24 pairs. Each pair's list: the v1 pick, the v1.1 pick, the control pick (below) where it differs from
both, the GPipe v1 pick, every one-layer move
and the rank 2 <-> 3 swap of the v1 and v1.1 picks (>= 1 layer per rank, fits in memory), and memory
4:2:1:1 where it fits. Then a second run of the 3% group and of every pick: v1, v1.1, the control and
the GPipe v1 pick, inside the 3% group or not (built on the box from the first run; no Mac step). Best = the fastest measured split in that list, so regret is a lower bound.

**Scoring:** as before (median over runs, regret vs the best measured, 2% group, Kendall tau over the
list). All four versions are scored on their own picks, on the same data. **Acceptance for v1.1
(revised 2026-12-13, second review):** two thresholds, **both** required, because the overall one can be
met while the model that motivated v1.1 stays broken -- 19 / 24 passes even if Qwen manages 1 / 6, as
long as the other three models go 18 / 18.
1. **Overall:** >= 19 / 24 picks in the 2% group, median regret <= 1%, worst <= 3%.
2. **Qwen2.5-14B alone (the motivating model):** >= 4 / 6 of its fresh pairs in the 2% group and worst
   regret <= 3%. Below that, v1.1 is reported as **not accepted for Qwen-14B** whatever the overall
   number says, and v1 stays the headline.

**If the lease only allows the reduced Qwen experiment** (probes + S1 development check + Qwen-14B's 6
pairs, without the other three models' 18): criterion 2 is scored as written and criterion 1 is
**reported as not evaluated**, never as passed on 6 pairs. A Qwen-only result is reported as a
single-model test with its pair count stated, and the paper says the other three models were not
re-tested on fresh pairs in that round. v1 on the same pairs is a further blind test of v1. Both are
reported whatever the outcome. v1 stays the headline for S1, Mistral-7B and Qwen2.5-7B.

**Lease priority (2026-12-13).** The goal is a decent first-draft paper by end of January, and a
reviewer round can buy later GPU time, so the lease is ordered by what cannot be got any other way:
(1) the probes, (2) the S1 development check (indication only, never a paper number), (3) the
Qwen2.5-14B fresh-pair test, (4) S1 Stage C with whatever time remains. Stage C is 13.57 h on its
longest lane and only sharpens an already-reportable provisional 45/56, so it may be reported partial
with the noise caveat. Qwen-14B's test stays on SXM4: it has **no feasible split** on PCIe 20/10/5/5
(last rank needs 5,230 MiB for one decoder layer against 4,864 MiB; Mistral-24B likewise at 5,150 MiB),
verified against `memory_limits.py` on 2026-12-13.

**Rounds:** one probe, one version. A v1.2 only if its mechanism and probe are written here before
that probe runs; at most one more round; every round reported.

**Lanes:** home GPUs as S1 (0 Vicuna-13B, 1 Llama-2-13B, 2 Qwen2.5-14B, 3 Mistral-Small-24B), Mistral
(24,2) on GPU 0 and (48,16) on GPU 1 (their v1 picks are the same on every GPU). v1 lists ~22.9
GPU-h at S1 wall times, ~5.3-5.9 h per GPU, plus v1.1's extra splits where its picks differ.

**v1 picks on the fresh pairs (frozen v1, S1 probe sets, computed 2026-12-02; no measured data read).**
**These are v1's scored picks** (the frozen object, S1 probe sets, fixed today), so v1's test is
blind from today.

**Controls: four versions, not two (revised 2026-12-13, second review).** v1.1 now differs from v1 in
three ways at once -- a fresh probe draw, the divisor fix and the added gap points -- so two versions
cannot attribute a change to any of them. Four versions are scored, all computed from the same probe
output, so only *distinct predicted splits* cost benchmark time:

| Version | Probe data | Divisor | Gap points | What it isolates |
|---|---|---|---|---|
| frozen v1 | S1 sets | old (incl. copies) | 1, 8, 32 | the frozen object; blind test of v1 |
| control 1 | S2 sets | old (incl. copies) | 1, 8, 32 | v1 on a fresh draw: probe-to-probe variation |
| control 2 | S2 sets | **fixed** (compute) | 1, 8, 32 | control 1 -> 2 = the divisor fix alone |
| **v1.1** | S2 sets | **fixed** (compute) | **1, 2, 4, 8, 16, 32** | control 2 -> v1.1 = the added points alone |

Control 1 and control 2 are computed by re-deriving the gap per kernel from the probe's own recorded
`kernels` / `kernels_all` and the measured span, which the S2 probe stores for every window, so no extra
GPU time is needed to produce them. Each version's pick is measured at every pair where it differs from
the others, and every pick is run a second time whether or not it is in the 3% group, so all four
regrets rest on two runs. Controls are reported as context, with no acceptance threshold; **v1.1 carries
the threshold below.**

| Model | Pair | GPU | v1 pick | Predicted | Across GPUs |
|---|---|---|---|---|---|
| vicuna_13b | (24, 8) | 0 | [26, 11, 2, 1] | 66.86 s | same on all 4 GPUs |
| vicuna_13b | (48, 16) | 0 | [25, 12, 2, 1] | 79.50 s | same on all 4 GPUs |
| vicuna_13b | (24, 4) | 0 | [22, 11, 4, 3] | 97.49 s | same on all 4 GPUs |
| vicuna_13b | (48, 8) | 0 | [22, 11, 4, 3] | 107.14 s | same on all 4 GPUs |
| vicuna_13b | (24, 2) | 0 | [20, 11, 5, 4] | 155.52 s | same on all 4 GPUs |
| vicuna_13b | (48, 4) | 0 | [20, 11, 5, 4] | 161.67 s | same on all 4 GPUs |
| llama_13b | (24, 8) | 1 | [26, 11, 2, 1] | 67.04 s | same on all 4 GPUs |
| llama_13b | (48, 16) | 1 | [25, 12, 2, 1] | 79.62 s | same on all 4 GPUs |
| llama_13b | (24, 4) | 1 | [22, 11, 4, 3] | 97.74 s | same on all 4 GPUs |
| llama_13b | (48, 8) | 1 | [22, 11, 4, 3] | 107.38 s | same on all 4 GPUs |
| llama_13b | (24, 2) | 1 | [20, 11, 5, 4] | 155.15 s | same on all 4 GPUs |
| llama_13b | (48, 4) | 1 | [20, 11, 5, 4] | 161.92 s | same on all 4 GPUs |
| qwen_14b | (24, 8) | 2 | [33, 10, 4, 1] | 72.71 s | GPU-dependent: [29, 13, 5, 1], [33, 10, 4, 1] |
| qwen_14b | (48, 16) | 2 | [33, 10, 4, 1] | 74.65 s | same on all 4 GPUs |
| qwen_14b | (24, 4) | 2 | [25, 15, 6, 2] | 106.98 s | same on all 4 GPUs |
| qwen_14b | (48, 8) | 2 | [25, 14, 6, 3] | 109.68 s | same on all 4 GPUs |
| qwen_14b | (24, 2) | 2 | [23, 14, 7, 4] | 169.90 s | same on all 4 GPUs |
| qwen_14b | (48, 4) | 2 | [23, 14, 7, 4] | 171.17 s | same on all 4 GPUs |
| mistral_24b | (24, 8) | 3 | [24, 12, 3, 1] | 90.54 s | GPU-dependent: [23, 13, 3, 1], [24, 12, 3, 1] |
| mistral_24b | (48, 16) | 1 | [23, 13, 3, 1] | 95.55 s | same on all 4 GPUs |
| mistral_24b | (24, 4) | 3 | [21, 12, 5, 2] | 141.86 s | GPU-dependent: [20, 12, 5, 3], [21, 12, 5, 2] |
| mistral_24b | (48, 8) | 3 | [21, 12, 5, 2] | 144.86 s | same on all 4 GPUs |
| mistral_24b | (24, 2) | 0 | [19, 11, 6, 4] | 235.12 s | same on all 4 GPUs |
| mistral_24b | (48, 4) | 3 | [19, 11, 6, 4] | 238.70 s | same on all 4 GPUs |

## Pre-registered: S2 v1.2 (launch time measured inside the pipeline), tested on the same fresh pairs (written Mon 2026-12-14, before the launch stage ran and before any fresh-pair result exists)

**The v1.1 section above stays as sealed; v1.1 is still scored by its own rules.** This adds a fifth
version. It departs from that section in one point, stated here: "a v1.2 only if its mechanism and probe
are written here before that probe runs" holds, but S1 was used to choose the mechanism.

**Developed on S1 (disclosed).** v1.1, computed from the S2 GPU 2 probe, picks the same split as v1 at all
14 Qwen2.5-14B S1 pairs (4/14 in the 2% group). Scaling `launch_us` on S1 with v1's probe sets:

| `launch_us` x | Vicuna-13B | Llama-2-13B | Qwen2.5-14B | Mistral-Small-24B |
|---|---|---|---|---|
| 1.00 (v1) | 13/14 | 14/14 | 4/14 | 14/14 |
| 0.95 | 14/14 | 13/14 | 8/11 | 13/13 |
| 0.92 | 14/14 | 13/14 | 10/11 | 11/11 |
| 0.89 | 14/14 | 13/14 | 11/13 | 11/11 |
| 0.86 | 14/14 | 13/14 | 12/14 | 11/11 |
| 0.83 | 13/14 | 13/14 | 12/14 | 11/11 |
| 0.80 | 12/14 | 11/14 | 11/14 | 12/12 |

(picks in the 2% group / picks S1 measured.) So S1 scores of v1.2 are development numbers, never results.

**Mechanism, known before S1:** the CPU probe reads launch higher than the running pipeline (`problems.md`,
"Why the probes measure CPU launch ~15% above the pipeline"; it was also named there as the cause of
Mistral-7B's PCIe (32,8) miss). PCIe events runs at full clock and 1 thread (run 10): median 0.69 ms per
layer against the probe's ~0.755. Why the probe reads high is still unexplained.

**v1.2 = v1.1 with one change:** `launch_us` is measured inside the running pipeline instead of by the CPU
probe. No scale factor, nothing chosen by score.
- Run: `s_study.sh launch` (`s2_launch_split_order.py`, `trace_bench.py`), main condition. CPU time around
  each decoder layer's launch, every 16th decode step, the timing's own event call included.
- Value for a GPU: **Vicuna-13B** [20, 11, 5, 4] at (16,4) on that GPU, decode steps only; median within
  each rank, then the median of the 4 ranks, / 40 kernels. Qwen2.5-14B's own launch time is recorded as a
  check and never used as the constant.
- **The value goes in as measured, whatever it is. One run; repeated only if it fails to complete.**

**Test:** Qwen2.5-14B's 6 fresh pairs on GPU 2, the same measurements as v1.1. v1.2's pick and its one-layer
moves join each pair's list. Picks are computed and committed before `run1` starts. Acceptance is v1.1's
Qwen criterion: >= 4 / 6 in the 2% group and worst regret <= 3%. All five versions are reported whatever
the outcome, with v1.2 described as developed on S1 and tested blind on pairs no box had measured.

### Amendment to v1.2: the gap is the GPU's own (written Mon 2026-12-14 6:30 pm EST, before any launch-stage or fresh-pair data was read)

**v1.2 = v1.1 + two changes:** (1) `launch_us` measured inside the pipeline, as above; (2)
`gap_mode="queued"` instead of `"live"`. No new measurement: the probe records both. The text above
described (1) alone; that version is not scored.

**Why, from the code and the probe.** The graph already makes a microbatch wait for its launches
(F >= A + Lc). The live gap is the idle time of a stack launched onto an idle GPU, so where the CPU is
barely ahead of the GPU it contains the wait for launches too, and launch is charged twice. On the 40GB
slice at mb 1 / 2 the live span (6,457 / 6,125 us) is just the launch time (6,257 / 5,920) plus ~200 us.
The queued gap (every launch queued before the GPU starts) is the GPU's own idle time.

**Check on S1 without the ILP's picks.** Time per extra microbatch = (latency at batch 64 - at batch 32) /
(513 steps x extra microbatches), same split and mb. Where one rank is clearly the slowest, that is its time per
microbatch. Predicted GPU time against it, median error:

| mb 2 | Qwen2.5-14B | Vicuna-13B | Llama-2-13B |
|---|---|---|---|
| rank 0 (40GB), live | +6.9% | +6.0% | +6.6% |
| rank 0 (40GB), queued | -2.3% | -2.3% | -2.0% |
| ranks 1-3, live | -0.8 to +0.2% | -0.2 to +0.3% | -0.3 to +0.2% |
| ranks 1-3, queued | -1.6 to -1.2% | -1.2 to -0.6% | -1.8 to -0.4% |

For Qwen2.5-14B the probe's launch time alone is 4.4% above rank 0's measured time per microbatch, which is
impossible if it were right: the probe's `launch_us` is too high on mig-s-1 as well.

**S1 (development, not a result)**, v1's probe sets, queued gap, pass / fail / pick not measured:

| `launch_us` x | Vicuna-13B | Llama-2-13B | Qwen2.5-14B | Mistral-Small-24B |
|---|---|---|---|---|
| 1.00 | 13/0/1 | 13/0/1 | 1/8/5 | 13/0/1 |
| 0.95 | 13/0/1 | 13/0/1 | 7/5/2 | 13/0/1 |
| 0.92 | 14/0/0 | 14/0/0 | 11/0/3 | 13/0/1 |
| 0.89 | 14/0/0 | 14/0/0 | 11/0/3 | 12/0/2 |
| 0.86 | 14/0/0 | 14/0/0 | 12/0/2 | 11/0/3 |

Both changes are needed: queued alone makes Qwen2.5-14B worse.

**PCIe, data not used to find this** (mig5 probe set, queued gap, launch 17.25 us per kernel = the
pipeline value from run 10 on mig1, Vicuna-7B; also post hoc): Qwen2.5-7B 9/9, worst 0.63% (v1 8/9, 2.16%);
Mistral-7B 9/9, worst 1.91% (v1 8/9, 2.62%); Llama-2-7B 8/8 pairs so far, worst 1.80% (v1 8/8, 1.07%).
The frozen v1 results for those models stay the headline.

**Run order.** v1.2's picks run in run 1. Its one-layer moves that run 1 does not hold run in run 2, after
the confirmations (one run each), so run 1 ends before the manual handoff.

### v1.2 frozen (Mon 2026-12-14 6:40 pm EST, before run 1 started)

Launch stage: 8/8 jobs ok. Pipeline launch, Vicuna-13B (16,4), us per kernel against the CPU probe:
GPU 0 19.39 (x0.891), GPU 1 19.44 (x0.907), **GPU 2 19.38 (x0.898)**, GPU 3 19.30 (x0.905). Check only:
Llama-2-13B 19.35, Qwen2.5-14B 19.72, Mistral-Small-24B 19.69, so it varies by about 2% between models.
The amendment above was written and staged at 6:29 pm, before this data reached the Mac at about 6:37 pm;
it was committed together with this section.

| Fresh pair | (24,8) | (48,16) | (24,4) | (48,8) | (24,2) | (48,4) |
|---|---|---|---|---|---|---|
| v1.2 pick, GPU 2 | [34, 9, 4, 1] | [32, 11, 4, 1] | [26, 14, 6, 2] | [28, 14, 5, 1] | [24, 13, 7, 4] | [24, 13, 7, 4] |

S1 with the measured values (development, not a result), S2 probe sets, pass / fail / pick not measured:

| Version | Qwen2.5-14B | Vicuna-13B | Llama-2-13B | Mistral-Small-24B | All |
|---|---|---|---|---|---|
| v1 (S1 probe sets) | 4/10/0 | 13/1/0 | 14/0/0 | 14/0/0 | 45/11/0 |
| v1.1 | 4/10/0 | 12/1/1 | 11/2/1 | 14/0/0 | 41/13/2 |
| v1.2 | 11/0/3 | 14/0/0 | 14/0/0 | 12/0/2 | 51/0/5 |

### The full 24-pair test is back (Mon 2026-12-14 ~7 pm EST, before any fresh-pair measurement)

The reduced Qwen2.5-14B-only plan is replaced by the original one: the 24 fresh pairs of all 4 models,
because v1.2 changes the ILP for every model. All versions' picks on all 24 pairs are frozen in
`s2_fresh24_split_order.py` (`PICKS`), each on the probe set and launch value of the GPU the pair runs on;
the v1 picks reproduce the table above at all 24.

- **v1.2 acceptance, the same two criteria as v1.1:** overall >= 19 / 24 in the 2% group, median <= 1%,
  worst <= 3%; and Qwen2.5-14B alone >= 4 / 6 with worst <= 3%. v1.1 is again scored on both.
- Run 1 (`s_study.sh fresh24`): 23 pairs, every version's pick, the GPipe v1 pick, the one-layer moves of
  v1's pick, memory 4:2:1:1. Mistral-Small-24B (24,2) runs at the start of run 2 (time).
- Run 2: second runs of every pick and the 3% group, then the one-layer moves of the v1.1 / v1.2 picks that
  run 1 does not hold, then S1 pairs' unmeasured splits, then S1 repeats as time allows.

### Run 2 fixed, S1 repeats dropped (Mon 2026-12-14 ~7:30 pm EST, before run 1's results exist)

`s2_run2_lists.py` writes `s2_run2_split_order.py` on the Mac from run 1's export; `s_study.sh run2` runs
it. Three parts, each lane runs them in this order, so `--stop-at` cuts the last:
1. **confirm**: Mistral-Small-24B (24,2) first on GPU 0 (its only run: every pick + the one-layer moves of
   the v1, v1.1, v1.2 picks + memory 4:2:1:1); then per run-1 pair a second run of every pick (v1,
   control 1, control 2, v1.1, v1.2, GPipe) and of run 1's 3% group (kept at 3%, as pre-registered), plus
   any run-1 split with no ok row.
2. **moves**: one-layer moves and the rank 2 <-> 3 swap of the v1.2 and v1.1 picks and of run 1's measured
   best, where run 1 does not hold them. With these a pair's best can be reported as a **verified local
   optimum** (every fitting neighbour measured and slower) or not; S1 has 32 / 56 so far.
3. **s1gap**: per S1 pair, v1.2's pick where S1 never measured it (Qwen (8,4), (16,8), (64,32); Mistral
   (16,8), (32,16)), then the unmeasured moves of v1.2's pick and of S1's best.

Each pair runs on the GPU it was measured on before. Exception: an s1gap pair that would push its lane past
the stop moves to the lane that ends first and **re-measures S1's best there first (the anchor)**; its new
splits are compared with the anchor, measured on the same GPU, not with S1's GPU.

**S1 repeats (the old run 3) are dropped**: run 2 fills the time to the stop. S1's picks and bests already
have two runs from the 11/30 repeat stage.

### S1 repeats back in run 2 (Tue 2026-12-15 00:30 EST, run 1 exported, run 2 not started)

Run 1 ran faster than estimated, so run 2's three parts end ~06:45-09:55 EST, hours before the stop. The
user will not be at the box until the end of the lease, so instead of a chained run 3 the S1 repeats go
into run 2 as a fourth, last part, **s1rep**: stage C's list (`s1_stageC_lists.lists_for`: S1's 3% group,
baselines, v1 / GPipe picks, only splits with fewer than two S1 runs), each pair on the GPU S1 measured it
on (never moved), cheapest pair first. `--stop-at` is now **Tue 14:15 EST** (lease end 14:30; one export
after). s1rep is ~11-13.5 h per GPU against ~4.5-7.5 h free, so the stop cuts its tail; whatever it
reaches gives those S1 splits their second run. Built from run 1 = `20261214_235615`: 1,315 splits.

### Result (scored Tue 2026-12-15, S2 run 1 + run 2 on mig-s-1): v1.2 PASS on both criteria; v1.1 FAIL on both

**Data.** Run 1 = `../logs/s2_fresh24` (`runs/20261214_235615`, 23 / 23 jobs ok); run 2 = `../logs/s2_run2`
(`runs/20261215_054054`, started 00:40 EST, `--stop-at` 14:15 EST: 96 jobs ok, 4 cut, 21 not started; the 4
cut and the 21 not started are all `s1rep`, the last part). Every row of both runs is `ok` (306 fresh-pair
rows and 601 S1-pair rows in run 2). Main condition throughout. Measured = median over a split's runs, the
two runs pooled; each pair ran on the same GPU in both runs. Best = fastest measured split in the pair's
list, so regret is a lower bound.

Run 2 coverage: confirm 205 / 205 splits (24 / 24 pairs), moves 101 / 101, s1gap 164 / 164 (31 / 31 pairs),
s1rep 437 / 845 (31 / 56 pairs; the stop cut the rest, as planned).

**Acceptance (sealed criteria, fresh pairs).**

| Version | Overall: >= 19 / 24 in 2% group, median <= 1%, worst <= 3% | Qwen2.5-14B: >= 4 / 6, worst <= 3% |
|---|---|---|
| **v1.2** (carries the threshold) | **23 / 24, median 0.00%, worst 2.21%: PASS** | **5 / 6, worst 2.21%: PASS** |
| v1.1 (carries the threshold) | 20 / 24, median 0.00%, worst 4.30%: FAIL (worst) | 2 / 6, worst 4.30%: FAIL |
| frozen v1 (blind test of v1) | 20 / 24, median 0.00%, worst 4.30%: FAIL (worst) | 2 / 6, worst 4.30%: FAIL |
| control 1 | 20 / 24, median 0.00%, worst 4.30% | 2 / 6 |
| control 2 | 20 / 24, median 0.00%, worst 4.30% | 2 / 6 |
| GPipe v1 pick | 10 / 24, median 2.86%, worst 8.86% | 0 / 6 |

Per model, in the 2% group / worst: v1 Vicuna-13B 6/6 1.18%, Llama-2-13B 6/6 1.26%, Qwen2.5-14B 2/6 4.30%,
Mistral-Small-24B 6/6 0.97%; v1.1 6/6 1.18%, 6/6 1.18%, 2/6 4.30%, 6/6 0.97%; **v1.2 6/6 0.19%, 6/6 0.10%,
5/6 2.21%, 6/6 0.51%**.

Regret per pair (%, **bold** = outside the 2% group; v1 / control 1 / control 2 / v1.1 / **v1.2** / GPipe):

| Model | Pair | Best measured | v1 | ctl 1 | ctl 2 | v1.1 | v1.2 | GPipe |
|---|---|---|---|---|---|---|---|---|
| Vicuna-13B | (24,8) | [26, 11, 2, 1] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **3.49** |
| Vicuna-13B | (48,16) | [25, 12, 2, 1] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.90 |
| Vicuna-13B | (24,4) | [22, 11, 4, 3] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **4.98** |
| Vicuna-13B | (48,8) | [22, 11, 4, 3] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **4.60** |
| Vicuna-13B | (24,2) | [21, 11, 5, 3] | 1.18 | 1.18 | 1.26 | 1.18 | 0.19 | 1.96 |
| Vicuna-13B | (48,4) | [20, 11, 5, 4] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.92 |
| Llama-2-13B | (24,8) | [26, 11, 2, 1] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **3.00** |
| Llama-2-13B | (48,16) | [25, 12, 2, 1] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.83 |
| Llama-2-13B | (24,4) | [22, 11, 4, 3] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **4.95** |
| Llama-2-13B | (48,8) | [22, 11, 4, 3] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **4.42** |
| Llama-2-13B | (24,2) | [21, 11, 5, 3] | 1.26 | 1.26 | 1.18 | 1.18 | 0.10 | 1.99 |
| Llama-2-13B | (48,4) | [20, 11, 5, 4] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.76 |
| Qwen2.5-14B | (24,8) | [34, 9, 4, 1] | 0.26 | 0.99 | 0.26 | 0.26 | 0.00 | **8.00** |
| Qwen2.5-14B | (48,16) | [31, 12, 4, 1] | 0.69 | 0.69 | 0.69 | 0.69 | **2.21** | **8.86** |
| Qwen2.5-14B | (24,4) | [27, 14, 6, 1] | **4.30** | **4.30** | **4.30** | **4.30** | 0.79 | **2.28** |
| Qwen2.5-14B | (48,8) | [28, 14, 5, 1] | **2.99** | **2.99** | **2.99** | **2.99** | 0.00 | **2.73** |
| Qwen2.5-14B | (24,2) | [24, 13, 7, 4] | **3.70** | **3.70** | **3.70** | **3.70** | 0.00 | **5.26** |
| Qwen2.5-14B | (48,4) | [24, 13, 7, 4] | **4.25** | **4.25** | **4.25** | **4.25** | 0.00 | **5.57** |
| Mistral-Small-24B | (24,8) | [23, 13, 3, 1] | 0.67 | 0.67 | 0.67 | 0.67 | 0.00 | **3.69** |
| Mistral-Small-24B | (48,16) | [23, 13, 3, 1] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **3.76** |
| Mistral-Small-24B | (24,4) | [21, 12, 5, 2] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.59 |
| Mistral-Small-24B | (48,8) | [21, 12, 5, 2] | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 1.84 |
| Mistral-Small-24B | (24,2) | [20, 11, 5, 4] | 0.97 | 0.97 | 0.97 | 0.97 | 0.51 | 0.97 |
| Mistral-Small-24B | (48,4) | [20, 11, 5, 4] | 0.84 | 0.84 | 0.84 | 0.84 | 0.00 | 0.84 |

v1.2's pick is the best measured split at 19 / 24 pairs. Picks changed by each step (of 24 pairs): v1 ->
control 1 (fresh probe draw) 1, Qwen2.5-14B (24,8); control 1 -> control 2 (divisor fix) 3, Vicuna-13B and
Llama-2-13B (24,2) and Qwen2.5-14B (24,8); control 2 -> v1.1 (added gap points) 1, Vicuna-13B (24,2); v1.1
-> v1.2 (launch measured in the pipeline + queued gap) 11. The first three steps move a few picks but no
acceptance count: v1, both controls and v1.1 are all 20 / 24, worst 4.30%, Qwen 2 / 6. The acceptance change
is v1.2's. Kendall tau over the lists was not computed.

**Noise and stability.** 184 splits ran in both runs: |run 2 / run 1 - 1| median 0.14%, p90 0.49%, max
3.64%. The maximum is Qwen2.5-14B (48,16) [32, 11, 4, 1], which is v1.2's pick at its only miss (77.69 s in
run 1, 74.86 s in run 2); the next largest, 2.79%, is also Qwen (48,8). Every pick has two runs except at
Mistral-Small-24B (24,2) (run 2 only; one run per split). Three fresh pairs' best measured splits have one
run (they came from run 2's moves): Qwen2.5-14B (48,16) [31, 12, 4, 1], (24,4) [27, 14, 6, 1] and
Mistral-Small-24B (24,2) [20, 11, 5, 4].

**Sensitivity (not the acceptance number).** Against the fastest split measured twice, v1.2's regret at Qwen2.5-14B
(48,16) is 1.51% ([33, 10, 4, 1]) instead of 2.21% against the once-measured [31, 12, 4, 1]. The acceptance
numbers above keep the sealed rule (best = fastest measured, whatever its run count). Run 2
changed the best measured split at 3 / 24 pairs, all Qwen2.5-14B: (48,16) [33, 10, 4, 1] -> [31, 12, 4, 1],
(24,4) [26, 14, 6, 2] -> [27, 14, 6, 1], (48,8) [26, 13, 6, 3] -> [28, 14, 5, 1]; each old best is within
0.79% of the new one.

**Verified local optimum** (every fitting one-layer move and the rank 2 <-> 3 swap of the best measured,
and slower; neighbours counted once, so a swap that gives the split back or repeats a one-layer move is not
counted): fresh pairs **21 / 24** (Vicuna-13B 6/6,
Llama-2-13B 6/6, Qwen2.5-14B 4/6, Mistral-Small-24B 5/6). Not verified: Qwen2.5-14B (48,16) (6 of 10
neighbours unmeasured), (24,4) (5 of 10), Mistral-Small-24B (24,2) (4 of 12); regret there may be
understated. Other local minima in the measured sets (>= 3 measured neighbours, all slower): 5, worst +1.74%
(Qwen2.5-14B (48,8) [25, 14, 7, 2]); the others are Qwen (48,16) [33, 10, 4, 1] +0.69%, Vicuna-13B (24,2)
[20, 10, 5, 5] +0.19%, Llama-2-13B (24,2) [20, 10, 5, 5] +0.10% and Qwen (48,8) [27, 13, 6, 2] +0.09%.

**S1 with run 2's s1gap + s1rep rows (601 added).** S1 stays scored on v1; v1.2 on S1 is development
(it was developed on S1), never a result.

| Version | S1 only (before run 2) | S1 + run 2 |
|---|---|---|
| frozen v1 | 45 / 56, median 0.72%, worst 4.80% | 45 / 56, median 0.73%, worst 4.91% |
| v1.2 (development) | 51 / 51 + 5 picks never measured, worst 1.25% | 55 / 56, median 0.00%, worst 2.19% |

v1 per model after run 2: Vicuna-13B 13/14, Llama-2-13B 14/14, Qwen2.5-14B 4/14 (worst 4.91%),
Mistral-Small-24B 14/14. v1.2 (development): 14/14, 14/14, 13/14, 14/14. v1.2's five S1 picks never measured
before: 4 in the 2% group; the fifth, Qwen2.5-14B (8,4) [44, 2, 1, 1], at +2.19% because run 2 found a
faster split there ([40, 5, 2, 1]). S1 verified local optima: **32 / 56 before run 2, 54 / 56 after**; the
two left are Qwen2.5-14B (32,4) and (8,4), whose bests were found in run 2 (old bests +0.27% / +0.11%) and
whose own neighbours are partly unmeasured
((32,4) 5 of 10, (8,4) 5 of 9).

**Reading.** v1.2 is accepted on both sealed criteria, on 24 pairs no box had measured, with picks frozen
and committed before run 1. v1.1 is not accepted (it fails both, on the worst-regret threshold and on Qwen).
Frozen v1, blind on the same pairs, is 20 / 24 with all four misses at Qwen2.5-14B. Caveats for the
paper: v1.2's mechanism was chosen on S1 (disclosed above); regret is against the best measured split, and
three fresh pairs' bests are not verified local optima; Mistral-Small-24B (24,2) rests on one run.

## Decision: the headline is frozen v1, reported as a full regret distribution (Mon 2026-12-28, user and advisor, after all S data was scored)

**What changed and why.** The advisor does not accept v1.2's calibration: its `launch_us` is measured inside
the running benchmark pipeline, i.e. taken from the workload the picks are scored on. The paper's headline is
therefore **frozen v1** (probe constants only, frozen before any S data existed). He also judged the single
2%-group threshold too strict. Instead of a new cutoff chosen after the data was seen, every result is
reported as its **full regret distribution**: the share of pairs at each regret level, plus median, mean,
90th percentile and worst. **The sealed sections above are unchanged and still stand:** under its sealed
criteria v1 fails on the fresh pairs (worst 4.30% > 3%; Qwen2.5-14B 2 / 6), v1.1 fails, v1.2 passes. v1.2
stays in this file as the record of that test; it is not the headline.

**Definitions.** Regret = pick's median latency / best measured split's median - 1, so it is a lower bound
(the true best can only be faster). Best = the fastest split measured for that pair. Columns "= 0" to "<= 10%"
count pairs with regret at or below that level; p90 = nearest rank (the ceil(0.9 n)-th smallest; corrected
2026-12-30: eight cells of the per-model fresh rows and the PCIe table had used round(0.9 n), the other rows were
already nearest rank; `results/score.py` computes every cell). Baselines are rows only where they were
measured (they do not fit in memory everywhere, and even / GPC were not run on the fresh pairs).

**Data.** Fresh pairs: S2 run 1 + run 2 (`../logs/s2_fresh24`, `../logs/s2_run2`), pooled, 24 pairs.
S1: stages A, B, repeat, final + S2 run 2's s1gap / s1rep rows on the same GPUs, 56 pairs. PCIe: the per-pair
regrets of the result sections above (Mistral-7B, Qwen2.5-7B, Vicuna-7B), single A100-PCIE-40GB (mig5).

### Fresh pairs (24, never measured on any box before S2), SXM4

| Version | Pairs measured | = 0 | <= 1% | <= 2% | <= 3% | <= 5% | <= 10% | Median | Mean | p90 | Worst |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **v1, all** | 24 / 24 | 13 | 18 | 20 | 21 | **24** | 24 | **0.00%** | 0.88% | 3.70% | **4.30%** |
| v1, Vicuna-13B | 6 / 6 | 5 | 5 | 6 | 6 | 6 | 6 | 0.00% | 0.20% | 1.18% | 1.18% |
| v1, Llama-2-13B | 6 / 6 | 5 | 5 | 6 | 6 | 6 | 6 | 0.00% | 0.21% | 1.26% | 1.26% |
| v1, Qwen2.5-14B | 6 / 6 | 0 | 2 | 2 | 3 | 6 | 6 | 3.35% | 2.70% | 4.30% | 4.30% |
| v1, Mistral-Small-24B | 6 / 6 | 3 | 6 | 6 | 6 | 6 | 6 | 0.34% | 0.41% | 0.97% | 0.97% |
| GPipe ILP | 24 / 24 | 0 | 4 | 10 | 13 | 20 | 24 | 2.86% | 3.34% | 5.57% | 8.86% |
| Memory 4:2:1:1 | 24 / 24 | 0 | 2 | 4 | 4 | 9 | 12 | 10.68% | 9.70% | 16.93% | 18.82% |
| Even, GPC 3:2:1:1 | 0 / 24 | not measured | | | | | | | | | |

v1 per pair, sorted: 13 x 0.00, 0.26, 0.67, 0.69, 0.84, 0.97, 1.18, 1.26, 2.99, 3.70, 4.25, 4.30 (%). The four
above 2% are all Qwen2.5-14B: (48,8), (24,2), (48,4), (24,4).

### S1 (56 pairs, 4 models: Vicuna-13B, Llama-2-13B, Qwen2.5-14B, Mistral-Small-24B), SXM4

| Version | Pairs measured | = 0 | <= 1% | <= 2% | <= 3% | <= 5% | <= 10% | Median | Mean | p90 | Worst |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **v1, all** | 56 / 56 | 13 | 37 | 45 | 51 | **56** | 56 | **0.73%** | 1.11% | 2.87% | **4.91%** |
| v1, Vicuna-13B | 14 / 14 | 3 | 10 | 13 | 14 | 14 | 14 | 0.64% | 0.72% | 1.42% | 2.44% |
| v1, Llama-2-13B | 14 / 14 | 4 | 11 | 14 | 14 | 14 | 14 | 0.46% | 0.53% | 1.21% | 1.89% |
| v1, Qwen2.5-14B | 14 / 14 | 0 | 3 | 4 | 9 | 14 | 14 | 2.79% | 2.76% | 4.73% | 4.91% |
| v1, Mistral-Small-24B | 14 / 14 | 6 | 13 | 14 | 14 | 14 | 14 | 0.26% | 0.43% | 1.00% | 1.33% |
| GPipe ILP | 56 / 56 | 2 | 7 | 20 | 23 | 35 | 51 | 3.51% | 4.56% | 9.78% | 16.45% |
| Memory 4:2:1:1 | 56 / 56 | 4 | 6 | 10 | 12 | 15 | 26 | 12.04% | 11.72% | 21.76% | 25.77% |
| GPC 3:2:1:1 | 42 / 56 | 0 | 0 | 0 | 0 | 0 | 12 | 20.44% | 18.66% | 30.13% | 32.13% |
| Even | 10 / 56 | 0 | 0 | 0 | 0 | 0 | 0 | 53.28% | 53.41% | 56.76% | 56.98% |

S1's v1 picks were frozen before S1 ran; no acceptance threshold was pre-registered for S1 (see its result
section). S2 run 2 added 601 rows to S1 pairs; v1's numbers moved from 45 / 56, median 0.72%, worst 4.80%
(S1 alone) to the row above.

### PCIe, single A100-PCIE-40GB (20/10/5/5), frozen v1

| Model | Pairs | = 0 | <= 1% | <= 2% | <= 3% | <= 5% | <= 10% | Median | Mean | p90 | Worst |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Mistral-7B (blind) | 9 | 2 | 5 | 8 | 9 | 9 | 9 | 0.48% | 0.86% | 2.62% | 2.62% |
| Qwen2.5-7B (held-out) | 9 | 3 | 5 | 8 | 9 | 9 | 9 | 0.77% | 0.90% | 2.16% | 2.16% |
| **Blind + held-out** | 18 | 5 | 10 | 16 | **18** | 18 | 18 | 0.68% | 0.88% | 2.16% | 2.62% |
| Vicuna-7B (development) | 9 | 5 | 7 | 9 | 9 | 9 | 9 | 0.00% | 0.39% | 1.61% | 1.61% |

PCIe baselines (Mistral-7B, from its result section): even median +50.9%, GPC +10.7%, memory +9.9%, GPipe
ILP +8.3%. Llama-2-7B is not in the table (step 1c never ran; not scored).

### Reading

- **Frozen v1 is within 5% of the best measured split at every pair tested: 24 / 24 fresh, 56 / 56 S1, 18 / 18
  PCIe blind and held-out (98 pairs), and the best measured split itself at 31 of them.** Medians 0.00% (fresh),
  0.73% (S1), 0.68% (PCIe).
- Outside Qwen2.5-14B, v1 is within 2% at 59 / 60 SXM4 pairs (the miss is Vicuna-13B (8,2) at 2.44%); every
  SXM4 pair above 2.44% is Qwen2.5-14B. Qwen2.5-14B is the one model where v1 is systematically off (median
  2.79-3.35%, worst 4.91%); the cause and the v1.2 test that addresses it are documented above.
- Against the simple heuristics measured on the same pairs, v1's median regret is far lower (S1: 0.73% vs
  memory 12.04%, about 16x; GPC 20.44%; even 53.28%. Fresh: 0.00% vs memory 10.68%), and its worst case
  (4.91%) is below the median of every one of those heuristics. v1 also beats the GPipe-objective ILP (S1 median 3.51%, worst 16.45%).
- Caveats unchanged: regret is a lower bound (5 pairs' bests are not verified local optima: `SCORING.md`,
  S2 result); even and GPC were not measured on the fresh pairs; some S1 splits have one run.
