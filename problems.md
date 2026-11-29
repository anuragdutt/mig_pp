# Problems: single-node Vicuna-7B, A100-PCIE-40GB, MIG 20/10/5/5

Results: `investigative_runs_results/11-12-1.md` (first run), `11-12-2.md` (second run),
`11-12-3.md` (third run); runs 5, 6 and 8-10 below.

## Run-to-run variation, first run vs second run (2026-11-13)

All numbers compare the same split at the same pair, measured once in each run. There is no
within-run variation data: each run measures each split once.

**Pairs that repeat well**, all splits within about 2%:

| Pair | Box | Change, run 1 -> run 2 |
|---|---|---|
| (32, 16) | mig1 | <= 1.0% |
| (32, 8) | mig2 | -1.0% to +1.7% |
| (32, 4) | mig2 | -0.9% to +2.1% |
| (32, 2) | mig1 | -0.5% to +1.7% |
| (16, 2) | mig2 | -2.3% to +1.3% |

(8, 2) was not in the first run.

**Splits that changed by more than 3%:** 9 of the ~80 measured in both runs.

| Pair | Split | Run 1 | Run 2 | Change |
|---|---|---:|---:|---:|
| (8, 4) | [18, 9, 4, 1] | 45.7 s | 40.4 s | -11.6% |
| (8, 4) | [28, 2, 1, 1] | 37.8 s | 40.0 s | +5.9% |
| (8, 4) | [13, 8, 6, 5] | 64.6 s | 60.8 s | -5.9% |
| (8, 4) | [12, 8, 6, 6] | 63.8 s | 66.8 s | +4.7% |
| (8, 4) | [24, 5, 2, 1] | 40.2 s | 38.7 s | -3.7% |
| (8, 4) | [24, 6, 1, 1] | 38.2 s | 39.6 s | +3.5% |
| (16, 8) | [12, 10, 5, 5] | 60.5 s | 63.8 s | +5.5% |
| (16, 8) | [14, 8, 6, 4] | 66.2 s | 62.8 s | -5.1% |
| (16, 4) | [17, 9, 4, 2] | 55.9 s | 58.8 s | +5.2% |

- **[18, 9, 4, 1] at (8, 4) is the only really large change.** Its first-run time looks like the
  outlier: 5 s slower than its neighbour [18, 10, 3, 1] in run 1; in run 2 they match (40.4 s each).
- **(8, 4) is the only pair where it reaches the top of the ranking.** Six splits moved more than
  3%, including the first run's winners [28, 2, 1, 1] and [24, 6, 1, 1]. Its winner is not settled.
- **The (16, 8) changes are on slow splits**, about +50% from best; they do not affect the winner.
- **[17, 9, 4, 2] at (16, 4) was the first split of its oracle run.** The next splits there moved
  +2.4%, then +0.5% to +1.5%: possibly a warm-up after the previous step. **Not a warm-up (run
  11):** over 410 default measurements the first split of a sweep is no slower than the rest
  (median 0.0%); this split's +5.3% in run 2 is a one-off outlier, its other 4 runs within ±1.8%.

Outside (8, 4), the two runs agree to about 2%, with a few single-split exceptions.

## Is NCU the cause?

Unlikely, from what the data shows:

- NCU never runs during an oracle. Per pair the steps run one after another (oracle -> events ->
  timelines -> raw -> NCU), so NCU has exited before the next pair's oracle starts.
- No clock lock: run 2's NCU used `--clock-control none`; in run 1 every NCU attempt failed on
  permissions before profiling.
- The changes go both ways (-11.6% to +5.9% at (8, 4), in no order); added latency would only slow
  splits down.
- Run 1 had outliers too ([18, 9, 4, 1] at (8, 4)), with no working NCU before it.
- (16, 8) on mig1 came right after (32, 2)'s NCU, and its first splits moved -0.4% and +0.3%.

Not fully ruled out: no clock data exists for the per-pair steps (the sampler only runs during the
core steps).

**Update: NCU is ruled out.** Run 3 (no NCU) and run 5 (oracles only, no NCU) show the same noise.

## Run 5: four repeats of (8, 4) and (16, 8) (2026-11-13)

`./investigate.sh --runs pairs --pairs "8,4;16,8;8,4;16,8" --pair-steps ""` on both boxes, so each
split was measured 4 more times (mig1 twice, mig2 twice), all `ok`. Data: `logs/mig{1,2}_run5/`.

**(8, 4)**, median of the 4 new runs:

| Split | Median | vs best | Range, 4 new runs | Earlier runs |
|---|---:|---:|---:|---|
| [24, 6, 1, 1] | 39.2 s | best | 39.2-39.5 | 38.3-39.6 |
| [26, 4, 1, 1] | 39.3 | +0.1% | 37.9-39.4 | 37.1-40.6 |
| [25, 5, 1, 1] | 39.4 | +0.6% | 38.8-39.5 | 39.4-40.3 |
| [23, 7, 1, 1] | 39.7 | +1.2% | 37.9-40.1 | 37.7-41.3 |
| [27, 3, 1, 1] | 39.7 | +1.2% | 38.6-39.8 | 39.8-41.1 |
| [29, 1, 1, 1] | 39.8 | +1.6% | 39.4-40.1 | 39.7-41.3 |
| [28, 2, 1, 1] | 39.9 | +1.8% | 39.4-40.0 | 39.8-40.0 |
| [24, 5, 2, 1] | 39.9 | +1.8% | 39.2-40.1 | 38.7-39.6 |
| [18, 9, 4, 1] | 44.1 | +12.5% | 40.1-45.7 | 40.4-43.9 |
| [14, 8, 6, 4] | 58.6 | +49.6% | 52.9-62.2 | 53.2-63.2 |
| [12, 8, 6, 6] | 64.5 | +64.4% | 57.4-66.3 | 55.0-66.8 |

Winner per run: [26, 4, 1, 1], [24, 6, 1, 1], [26, 4, 1, 1], [23, 7, 1, 1].

**(16, 8)**, median of the 4 new runs:

| Split | Median | vs best | Range, 4 new runs | Earlier runs |
|---|---:|---:|---:|---|
| [21, 8, 2, 1] | 42.0 s | best | 41.2-43.2 | 42.9-44.0 |
| [24, 6, 1, 1] | 42.1 | +0.2% | 41.5-42.7 | 41.6-43.4 |
| [25, 5, 1, 1] | 42.6 | +1.4% | 42.4-42.7 | 42.5-43.9 |
| [27, 3, 1, 1] | 42.8 | +1.8% | 42.5-43.3 | 41.7-43.1 |
| [22, 7, 2, 1] | 43.1 | +2.5% | 43.0-43.3 | 43.0-44.1 |
| [26, 4, 1, 1] | 43.1 | +2.5% | 42.8-43.3 | 42.8-43.4 |
| [28, 2, 1, 1] | 43.3 | +3.0% | 42.3-43.6 | 43.3-43.6 |
| [29, 1, 1, 1] | 43.9 | +4.4% | 43.5-44.0 | 43.7-44.5 |
| [14, 8, 6, 4] | 56.6 | +34.8% | 52.2-64.8 | 62.8-66.2 |

Winner per run: [21, 8, 2, 1] (mig1, twice), [24, 6, 1, 1] and [28, 2, 1, 1] (mig2).

**What it shows:**

- **Top splits repeat within 1-3%, on both boxes.** The 10-20% swings are only on slow splits
  (5-6 layers on the 5GB slices: up to 24%, e.g. [14, 8, 6, 4] 52-65 s).
- **The gaps between top splits are smaller than that**, so each run names a different winner (3
  different ones in 4 runs at both pairs). These pairs have a tied group, not a winner (under
  `schedutil`; at full clock the winner holds, see run 6).
- **Some splits sit on one of two levels:** [18, 9, 4, 1] at (8, 4) is 40.1-40.8 s or 42.8-45.7 s;
  [21, 8, 2, 1] at (16, 8) is 41.2-41.4 s (mig1, run 5) or 42.6-44.0 s (everywhere else). Fits the
  two-level CPU launch time seen in run 3's events data (~0.7 vs ~1.5-1.6 ms per layer on ranks
  1-3), which follows the CPU clock (see "CPU clock" below). Run 6 confirms it: at full clock
  [18, 9, 4, 1] is 39.2-39.5 s in all 4 runs.
- **[24, 6, 1, 1] is the safest pick at both pairs:** best or second by median, never more than
  ~3% off.

## CPU clock: why CPU launch time has levels (2026-11-13)

Both boxes: AMD EPYC 7763 (2 sockets x 64 cores, 2 threads per core), cpufreq driver
`acpi-cpufreq`, governor **`schedutil`** (lowers a core's clock when the core is mostly idle),
clock levels 2.45 / 2.0 / 1.5 GHz plus boost up to 3.53 GHz (boost on). Every run so far was
pinned to CPUs 64-127, 192-255 (NUMA node 1) and ran under `schedutil`.

Run 3's events data: CPU time to launch one layer (one value per process per sampled step) falls
into four groups, one per clock level (`investigative_runs_results/scripts/cpu_launch_levels.py`):

| Launch time per layer | Implied clock (launch ~ 1/clock, slowest = 1.5 GHz) | Clock level |
|---:|---:|---:|
| 0.69 ms | 3.37 GHz | boost (up to 3.53) |
| 0.91 ms | 2.57 GHz | 2.45 |
| 1.19 ms | 1.96 GHz | 2.0 |
| 1.56 ms | 1.50 GHz | 1.5 |

- **The whole process runs slow, not just the start of a microbatch:** the first and the eighth
  layer of a microbatch take the same time (fast processes 0.73 / 0.69 ms, slow 1.58 / 1.50 ms).
- **Processes start fast and turn slow** within ~1-5 s of decode, after the busy weight load and
  prefill: 250 fast -> slow changes between sampled steps, 64 slow -> fast.
- **Idle ranks are the slow ones:** rank 0 (always busy) 6 of 171 processes slow; rank 1 with 1
  layer 6 of 7, with 10+ layers 0 of 32; ranks 2-3 with 1-4 layers 64-76%.
- **By pair (ranks 1-3):** (8, 4) slow in 40 of 51 processes, (16, 8) 47 of 60; (32, 16) 0 of 57
  (PyTorch's thread pool keeps them busy there, see run 8); the others mixed.

This matches how `schedutil` works, and explains the two-level splits in run 5. Run 6 shows that
the clock causes the run-to-run variation.

## Run 6 (2026-11-14): `performance` governor

Run 5 again (4 oracles per pair, 2 per box) plus an events run on each oracle's fastest and
slowest split, with every core at full clock. All `ok`. Data: `logs/mig{1,2}_run6/`. On each box:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null; cat /sys/devices/system/cpu/cpu{64,100,200}/cpufreq/scaling_governor
cd ~/mig_pp && ./investigate.sh --runs pairs --pairs "8,4;16,8;8,4;16,8" --pair-steps events
echo schedutil | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null; cat /sys/devices/system/cpu/cpu64/cpufreq/scaling_governor
```

~95 min per box. The last line puts the governor back to `schedutil`.

**The CPU clock caused the run-to-run variation at (8, 4) and (16, 8).**

| Check | `schedutil` (runs 3 and 5) | `performance` (run 6) |
|---|---|---|
| CPU launch per layer, ranks 1-3 | median 1.52-1.58 ms, slow in 87 of 111 processes | 0.66-0.76 ms in all 48 processes |
| One split's spread over 4 runs | 0.6-24% | 0.1-0.9% |
| Winner at (8, 4) | 3 different ones in 4 runs | [24, 6, 1, 1] in 3; in the 4th, 0.1% behind [26, 4, 1, 1] |
| Winner at (16, 8) | 3 different ones in 4 runs | [22, 7, 2, 1] in all 4, by 0.3-1.0% |
| Top splits | | 5-8% faster |
| 5-6 layers on the 5GB slices | | 12-28% faster |

**(8, 4)**, median of 4 runs each; spread = (slowest - fastest) / fastest over the 4 runs:

| Split | Run 5 | Run 6 | Change | Run 6 vs best | Spread, run 5 | Spread, run 6 |
|---|---:|---:|---:|---:|---:|---:|
| [24, 6, 1, 1] | 39.20 s | 36.24 s | -7.6% | best | 0.8% | 0.5% |
| [26, 4, 1, 1] | 39.25 | 36.35 | -7.4% | +0.3% | 4.2% | 0.6% |
| [25, 5, 1, 1] | 39.44 | 36.44 | -7.6% | +0.6% | 1.8% | 0.3% |
| [27, 3, 1, 1] | 39.66 | 36.48 | -8.0% | +0.7% | 3.0% | 0.6% |
| [23, 7, 1, 1] | 39.66 | 36.49 | -8.0% | +0.7% | 5.8% | 0.1% |
| [24, 5, 2, 1] | 39.91 | 36.51 | -8.5% | +0.7% | 2.3% | 0.6% |
| [28, 2, 1, 1] | 39.91 | 36.96 | -7.4% | +2.0% | 1.4% | 0.5% |
| [29, 1, 1, 1] | 39.82 | 37.61 | -5.6% | +3.8% | 1.8% | 0.3% |
| [28, 1, 2, 1] | 40.75 | 38.88 | -4.6% | +7.3% | 2.8% | 0.3% |
| [18, 9, 4, 1] | 44.09 | 39.37 | -10.7% | +8.6% | 14.2% | 0.9% |
| [18, 10, 3, 1] | 40.68 | 39.73 | -2.3% | +9.6% | 2.6% | 0.9% |
| [15, 7, 5, 5] | 52.61 | 44.60 | -15.2% | +23.1% | 7.3% | 0.6% |
| [14, 8, 6, 4] | 58.64 | 45.24 | -22.8% | +24.8% | 17.5% | 0.2% |
| [13, 8, 6, 5] | 64.19 | 45.92 | -28.5% | +26.7% | 2.8% | 0.6% |
| [12, 8, 6, 6] | 64.46 | 47.56 | -26.2% | +31.2% | 15.5% | 0.6% |

**(16, 8)**:

| Split | Run 5 | Run 6 | Change | Run 6 vs best | Spread, run 5 | Spread, run 6 |
|---|---:|---:|---:|---:|---:|---:|
| [22, 7, 2, 1] | 43.08 s | 39.77 s | -7.7% | best | 0.7% | 0.2% |
| [21, 8, 2, 1] | 42.03 | 40.04 | -4.7% | +0.7% | 4.8% | 0.5% |
| [24, 6, 1, 1] | 42.10 | 40.16 | -4.6% | +1.0% | 3.1% | 0.9% |
| [26, 4, 1, 1] | 43.08 | 40.32 | -6.4% | +1.4% | 1.1% | 0.4% |
| [25, 5, 1, 1] | 42.63 | 40.32 | -5.4% | +1.4% | 0.7% | 0.2% |
| [27, 3, 1, 1] | 42.80 | 40.38 | -5.7% | +1.5% | 1.9% | 0.3% |
| [28, 2, 1, 1] | 43.28 | 40.94 | -5.4% | +2.9% | 3.3% | 0.9% |
| [29, 1, 1, 1] | 43.87 | 41.59 | -5.2% | +4.6% | 1.2% | 0.5% |
| [18, 10, 3, 1] | 43.81 | 42.71 | -2.5% | +7.4% | 0.6% | 0.7% |
| [18, 9, 4, 1] | 44.75 | 42.83 | -4.3% | +7.7% | 5.8% | 0.3% |
| [14, 8, 6, 4] | 56.64 | 49.93 | -11.8% | +25.6% | 24.1% | 0.5% |
| [13, 8, 6, 5] | 65.26 | 50.73 | -22.3% | +27.5% | 6.3% | 0.7% |
| [12, 10, 5, 5] | 64.14 | 51.41 | -19.8% | +29.3% | 6.6% | 0.7% |
| [12, 8, 6, 6] | 65.82 | 52.45 | -20.3% | +31.9% | 12.4% | 0.5% |

**Where the time went**, per decode step, median of 4 runs. GPU time per microbatch is the
oracle's `decode_compute_mean_ms` per rank (CUDA events around the layers); non-GPU = step -
(sum of the 4 ranks' GPU time + (microbatches - 1) x the largest).

| Pair | Split | Step, run 5 -> 6 | GPU per microbatch, ranks 0/1/2/3, run 5 | Run 6 | Non-GPU, run 5 -> 6 |
|---|---|---|---|---|---|
| (8, 4) | [24, 6, 1, 1] | 71.6 -> 65.7 ms | 21.3 / 10.0 / 3.1 / 3.0 | 21.2 / 9.5 / 3.0 / 2.9 | 12.9 -> 7.9 ms |
| (16, 8) | [22, 7, 2, 1] | 79.0 -> 72.5 | 22.0 / 12.8 / 6.7 / 3.5 | 21.9 / 12.5 / 6.7 / 3.4 | 12.1 -> 6.1 |
| (8, 4) | [13, 8, 6, 5] | 120.2 -> 84.5 | 18.4 / 13.1 / 17.3 / 14.5 | 11.5 / 12.6 / 17.3 / 14.4 | 38.7 -> 11.4 |
| (16, 8) | [12, 10, 5, 5] | 119.9 -> 95.1 | 17.0 / 17.8 / 16.7 / 16.5 | 12.0 / 17.8 / 16.6 / 16.5 | 34.1 -> 14.5 |

- **GPU time on ranks 1-3 does not change:** rank 1 0.1-0.5 ms less per microbatch, ranks 2-3 at
  most 0.2 ms.
- **Top splits: almost all of the gain is non-GPU time,** 11-14 -> 6-10 ms per step.
- **Slow splits (5-6 layers on the 5GB slices): rank 0 is clocked down too.** It waits most of the
  step in these splits. Run 3's events data has rank 0 launching at 1.2-1.5 ms per layer in them,
  only at (8, 4) and (16, 8) (~0.7 at every other pair). That is slower than its GPU (~0.9-1.0 ms
  per layer), so its GPU time per microbatch includes launch gaps: 14-18 ms instead of 11-14. Only
  in [13, 8, 6, 5] at (8, 4) does that make rank 0 the slowest rank (18.4 vs rank 2's 17.3).
  Most of these splits' gain is still non-GPU time: 23-39 -> 11-15 ms per step.

**What it means for oracle_v2.** oracle_v2 holds about two weeks of runs and cannot be re-run. The
harness does not record the governor. mig1 and mig2 were on `schedutil` before anyone changed it
(their default), so cross-node data from them, or from nodes on the same image, is almost
certainly `schedutil`; cc@mig (80GB) is unknown. The clock's effect is part of oracle_v2's
latencies, and a model fitted to them has to account for it. Runs meant to be compared with
oracle_v2 stay on `schedutil`; `performance` is a diagnostic only.

## Run 7 (dropped, not run): `performance` on the other 7 pairs

Dropped on 2026-11-14 to focus on (32, 16) (run 8). Kept for reference: each pair's oracle plus events on its fastest and slowest split, at full clock. Compared with the
`schedutil` data of the same candidate splits (run 2 oracles, run 3 events), it gives the clock's
cost per split at every pair. In run 3, ranks 1-3 were at low clock in a third to a half of the
processes at the 4-16 microbatch pairs and in none at (32, 16), so expect a cost in between there
and about zero at (32, 16). Also shows whether (32, 16)'s non-GPU gap changes. ~1.5 h on mig1,
~1.8 h on mig2 (run 2's latencies + ~40 s per split). In a new tmux window:

mig1:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null; cat /sys/devices/system/cpu/cpu{64,100,200}/cpufreq/scaling_governor
cd ~/mig_pp && ./investigate.sh --runs pairs --pairs "32,2;32,16;8,2" --pair-steps events
echo schedutil | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null; cat /sys/devices/system/cpu/cpu64/cpufreq/scaling_governor
```

mig2: the same three lines with `--pairs "16,2;16,4;32,4;32,8"`.

## Run 8 (2026-11-14): (32, 16) with one CPU thread per rank

On each box, `schedutil` governor, in a new tmux window:

```bash
cd ~/mig_pp && OMP_NUM_THREADS=1 ./investigate.sh --runs pairs --pairs "32,16" --pair-steps events,raw
```

Oracle (13 splits), then events and raw logs on the oracle's fastest and slowest split. All `ok`;
`torch_threads=1` on every rank. Data: `logs/mig{1,2}_run8/` (the last block of each manifest;
the blocks just before it are aborted starts with no steps). Baseline with default threads: run
2's oracle and run 3's events and raw logs, mig1; mig2 has no earlier (32, 16) data.

**Cause of (32, 16)'s non-GPU time: PyTorch's CPU thread pool on the receive copy.**

- Each receiving rank (1-3) copies a microbatch from shared memory into pinned memory with a torch
  CPU copy (`mig_transport_pipeline.py:598`, `staging[:numel].copy_(torch.from_numpy(peer_view))`).
- Torch splits a CPU copy across its thread pool when it has more than 32,768 elements
  (`GRAIN_SIZE`, `ATen/TensorIterator.h:77`; `ATen/Parallel-inl.h`). The OpenMP backend wakes the
  whole pool (`ATen/ParallelOpenMP.h`).
- A decode microbatch is mb x hidden elements: 32,768 at mb 8 (one thread), 65,536 at mb 16 (the
  pool).
- The harness never sets `OMP_NUM_THREADS`. The pool therefore has one thread per CPU the rank may
  use: 128 (NUMA node 1), shown as `torch_threads=128`, `affinity_cpus=128` in every run 3
  `cpu_time_rank*.csv`. All 4 ranks share those 128 CPUs.
- The sender copies with numpy (one thread), so rank 0 never uses the pool.

| | Default threads (runs 2-3, mig1) | One thread (run 8, both boxes) |
|---|---|---|
| `torch_threads` | 128 | 1 |
| Receive copy + queueing the copy to the GPU (`T14`), per microbatch, ranks 1-3 | median 6.3-7.1 ms (19 splits) | 0.20-0.25 ms ((16, 8) with default threads: 0.22) |
| CPU use, ranks 1-3 (100% = one core) | 1,936-2,669% | 12-38% |
| CPU use, rank 0 | 21-50% | 24-56% |
| CPU launch per layer, ranks 1-3 | 0.86-0.92 ms in every process | 0.67-1.64 ms, slow levels back |
| GPU time per microbatch per rank | | same within 0.2 ms, except rank 0 with 12-14 layers (below) |
| Step, top splits | 110-115 ms | 88-94 ms |
| Non-GPU per step, top splits | 27-34 ms | 6.5-12 ms |

Oracle, total latency; non-GPU as in run 6 (step - (sum of the 4 ranks' GPU time + the largest)):

| Split | Run 2 mig1 | vs best | Run 8 mig1 | vs best | Run 8 mig2 | vs best | Change, mig1 | Non-GPU ms/step, run 2 -> run 8 mig1 / mig2 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| [21, 8, 2, 1] | 59.32 s | +0.8% | 47.74 | best | 48.40 | +1.3% | -19.5% | 29.4 -> 6.5 / 7.6 |
| [20, 9, 2, 1] | 60.44 | +2.7% | 49.03 | +2.7% | 47.77 | best | -18.9% | 31.8 -> 9.0 / 6.8 |
| [25, 5, 1, 1] | 66.45 | +12.9% | 49.34 | +3.4% | 49.02 | +2.6% | -25.7% | 44.2 -> 10.6 / 9.8 |
| [19, 10, 2, 1] | 61.39 | +4.3% | 49.42 | +3.5% | 48.89 | +2.3% | -19.5% | 33.9 -> 9.9 / 9.1 |
| [26, 4, 1, 1] | 67.41 | +14.6% | 49.42 | +3.5% | 48.90 | +2.4% | -26.7% | 45.9 -> 10.4 / 9.4 |
| [18, 10, 3, 1] | 60.30 | +2.5% | 49.65 | +4.0% | 49.44 | +3.5% | -17.7% | 30.0 -> 9.0 / 8.6 |
| [24, 6, 1, 1] | 63.54 | +8.0% | 49.73 | +4.2% | 49.15 | +2.9% | -21.7% | 38.9 -> 11.4 / 10.2 |
| [19, 9, 3, 1] | 58.85 | best | 50.58 | +6.0% | 51.46 | +7.7% | -14.0% | 27.1 -> 10.7 / 12.0 |
| [18, 8, 4, 2] | 60.79 | +3.3% | 54.67 | +14.5% | 56.33 | +17.9% | -10.1% | 27.3 -> 14.8 / 17.8 |
| [14, 8, 6, 4] | 69.69 | +18.4% | 60.66 | +27.1% | 70.29 | +47.2% | -13.0% | 30.2 -> 12.3 / 28.8 |
| [13, 8, 6, 5] | 72.49 | +23.2% | 64.24 | +34.6% | 70.82 | +48.3% | -11.4% | 32.7 -> 15.8 / 27.0 |
| [12, 10, 5, 5] | 71.70 | +21.8% | 70.50 | +47.7% | 73.53 | +53.9% | -1.7% | 34.7 -> 29.5 / 34.9 |
| [12, 8, 6, 6] | 76.20 | +29.5% | 76.07 | +59.3% | 72.15 | +51.0% | -0.2% | 37.0 -> 33.4 / 27.4 |

- **The winners change.** Without the pool, [21, 8, 2, 1] and [20, 9, 2, 1] lead on both boxes, 1.3-2.7%
  apart. Run 2's winner [19, 9, 3, 1] is 8th on both (+6.0%, +7.7%).
- **The splits with 24-26 layers on rank 0 gain the most:** 22-27%, against 14-20% for the top
  splits. They go from +8-15% behind the best to +2.4-4.2%.
  - Likely cause (inferred, not measured directly): the woken threads of ranks 1-3 (3 x 128 on the
    same 128 CPUs) take CPU time from rank 0's launches, and more so the more layers rank 0
    launches.
  - That fits the step simulation's miss at (32, 16), which grew with rank-0 layers
    (`learnings.md`).
- **The non-GPU time left in the top splits (6.5-12 ms) is in line with the other pairs.**
- **Without the pool, (32, 16) has the clock noise of (8, 4) and (16, 8).** Ranks 1-3 now mostly
  wait, and `schedutil` lowers their clock: ranks 1-3 launch at 1.48-1.64 ms per layer in mig1's
  [21, 8, 2, 1].
  - Top splits agree across the boxes within 1-3%.
  - Splits heavy on the 5GB slices differ by up to 16%: [14, 8, 6, 4] is 60.7 s on mig1 and 70.3 s on
    mig2.
  - Rank 0 with 12-14 layers takes 16.1-19.2 ms of GPU time per microbatch, against 14.6-17.1 with
    the pool. That fits rank 0 waiting, being clocked down and turning launch-bound, as at (8, 4)
    and (16, 8) (run 6). With the pool, the busy CPUs kept the clock high.
- Prefill and weight-load columns are about unchanged (mig1: prefill +1.3%, weight load within
  0.04 s).

### oracle_v2 has the same overhead

The torch receive copy has been in the code since 2026-09-26 (`dc75331`), so every oracle_v2 run
has it. oracle_v2's non-GPU time per step (median over ok splits, same formula, steps =
`max_new_tokens`) jumps where mb x hidden crosses 32,768, and stays flat across mb where it does
not. Pairs with the same microbatch count, last pair below the line -> first pair above:

| Setup | Model (hidden) | Microbatches | Pairs | Non-GPU ms/step |
|---|---|---|---|---|
| 80GB | Vicuna-7B (4096) | 2 | (16, 8) -> (32, 16) | 15.6 -> 28.3 |
| 80GB | Vicuna-7B | 4 | (32, 8) -> (64, 16) | 16.1 -> 70.2 |
| 80GB | Qwen2.5-7B (3584) | 4 | (32, 8) -> (64, 16) | 25.2 -> 93.1 |
| 80GB | Vicuna-13B (5120) | 2 | (8, 4) -> (16, 8) | 15.6 -> 28.1 |
| 80GB | Vicuna-13B | 4 | (16, 4) -> (32, 8) | 17.2 -> 60.3 |
| 80GB | Vicuna-13B | 8 | (32, 4) -> (64, 8) | 16.4 -> 113.1 |
| 80GB | Mistral-Small-24B (5120) | 8 | (32, 4) -> (64, 8) | 24.5 -> 67.7 |
| Cross-node 40GB | Vicuna-7B | 2 | (16, 8) -> (32, 16) | 15.0 -> 23.3 |
| Cross-node 40GB | Qwen2.5-14B (5120) | 4 | (16, 4) -> (32, 8) | 22.6 -> 33.1 |

- **The same holds in all 8 models.** Where the line is not crossed, non-GPU time is flat, e.g.
  Vicuna-13B at 16 microbatches: 16.0 / 16.6.
- **On the 80GB box the jump is +11-19 ms per step at 2 microbatches, +22-68 at 4 and +43-98 at 8.**
- **Affected pairs:**
  - 80GB, 7B models: (32, 16), (64, 16), (64, 32), 3 of 14.
  - 80GB, 13B/14B/24B: every pair with mb >= 8, 6 of 14.
  - Cross-node: 7B (32, 16); Qwen2.5-14B (16, 8), (32, 8), (32, 16); Vicuna-13B (16, 8).
  - Prefill (mb x 64 x hidden) is over the line at every pair; it is a small part of the total.

### oracle_v2 80GB: the pool reorders splits too

oracle_v2 has no one-thread runs, so this compares its pairs with each other. Same model and
microbatch count, mb 2x apart: take one pair's winner and see how much slower than the best it is
at the other pair (8 models; the scripts are in the scratchpad, not in the repo).

| Winner moved between | Transfers | Still the winner | Median slower than best | Worst |
|---|---:|---:|---:|---:|
| Two unaffected pairs | 72 | 46 (64%) | 0.0% | 4.1% |
| Across the line | 40 | 4 (10%) | 2.0% | 16.1% |
| Two affected pairs | 32 | 16 (50%) | 0.0% | 3.7% |

- **Observational, not isolated.** Crossing the line also changes the microbatch size. The control
  (moves of the same 2x in mb inside each group) limits that, but only a one-thread run on the
  80GB box isolates the pool as the cause (the paired diagnostic in "Still open").
- **The affected pairs form their own group.** A winner carries over inside each group, not across
  the line.
- **The shift happens at the line, not gradually with mb.** Vicuna-7B at 4 microbatches wins with
  [19, 9, 3, 1] at (8, 2), (16, 4) and (32, 8), and with [17, 10, 4, 1] at (64, 16).
- **Where the layers move** (winners and the mean of each pair's top 3 splits, affected pairs minus
  unaffected pairs at the same microbatch count):
  - **7B models (affected at mb >= 16):** layers leave rank 0 or rank 1, and rank 2 (a 10GB slice)
    gains in all 8 cells (+0.3 to +1.6 layers in the top 3). Examples: Qwen2.5-7B at 4
    microbatches, [14, 9, 4, 1] -> [14, 7, 6, 1]; Mistral-7B at 2, [20, 8, 3, 1] -> [20, 6, 4, 2].
  - **13B/14B/24B (affected at mb >= 8):** the last rank gets lighter, by 0.5-1.7 layers in the top
    3 in 8 of 12 cells and in all 4 at 8 microbatches. The layers go to rank 0 (13B, 24B) or to
    rank 2 (Qwen2.5-14B). Example: Mistral-24B at 8 microbatches, [20, 10, 6, 4] -> [23, 10, 5, 2].
  - Some cells keep their winner, e.g. Llama-13B and Qwen2.5-14B at 2 microbatches.
- **This is not single-node's pattern.**
  - At single-node (32, 16), each extra rank-0 layer cost +2.4 ms/step of non-GPU time with the pool
    and +0.3 without.
  - At the 80GB affected pairs that slope is mixed: about 0 for the 7B models at (32, 16), -3.6 for
    Vicuna-13B at (64, 8).
  - Why the direction differs by model is not known.
- Cross-node: later.

### New problems this raises

1. **oracle_v2's affected pairs include a CPU-side cost**, up to ~100 ms per step. It comes from
   the thread pool and the host's CPU count, not from the GPU work of the split. oracle_v2 cannot
   be re-run, so the cost stays in the data. A model fitted to it has to include the cost, or flag
   or drop those pairs.
2. **It reorders splits, not just adds a constant.**
   - At single-node (32, 16), the default-thread winner is 8th without the pool.
   - On the 80GB box, winners do not carry over across the line (above). The direction differs by
     model.
   - Cross-node: later.
3. **Learnings drawn from affected pairs need a recheck** (`learnings.md` 14 and "Against the
   earlier learnings").
4. **Comparisons across pairs that cross the line compare two different CPU states.** Below the
   line, ranks 1-3 are mostly idle and get the clock noise. Above it, the pool keeps them busy and
   at high clock, at the cost of the overhead. Example: Vicuna-7B (32, 8) -> (32, 16).
5. **Removing the pool brings back the clock noise.**
   - Clean numbers need `OMP_NUM_THREADS=1` and `performance`.
   - Numbers comparable with oracle_v2 need `OMP_NUM_THREADS` unset and `schedutil`.
   - Oracle results record neither: the thread count appears only in events runs' `cpu_time` CSVs,
     and the governor nowhere.
6. **The size depends on the host.** The pool has one thread per CPU a rank may use, so a
   different CPU count or pinning gives a different cost. On mig1/mig2 that is 128 threads per
   rank. On cc@mig it is 32 (each lane's CPU set; see 7), still with 4 ranks on those CPUs.
   Affected-pair numbers do not carry between mig1/mig2 and cc@mig.
7. **Cross-lane interference on cc@mig: small, box-wide, not through shared CPUs.**
   - The 80GB sweeps ran 4 lanes at once, but each lane had its own CPU set (`lanes/gpu*/cpus`):
     GPU0 48-63,176-191; GPU1 16-31,144-159; GPU2 112-127,240-255; GPU3 80-95,208-223. So no lane's
     pool ran on another lane's CPUs.
   - From oracle_v2's timestamps (7,756 configs, 9 runs): for each config, how much of its decode
     window overlapped another lane decoding at an affected pair. The outcome is its non-GPU time
     per step after removing the usual level of its split and of its pair (median polish per job,
     rows = splits, columns = pairs; a split's pairs run back to back).

   | Configs at unaffected pairs: other lanes at an affected pair (>= 50% of the window) | Configs | Mean extra non-GPU, ms/step | Over +5 ms/step |
   |---|---:|---:|---:|
   | 0 | 4,276 | +0.3 | 3.3% |
   | 1 | 1,024 | +1.4 | 7.2% |
   | 2 | 250 | +1.4 | 8.4% |
   | 3 | 22 | +5.9 | 23% |

   - The median is 0.0 in every group: the typical config is not affected. With another lane busy,
     configs go over +5 ms/step (~3-8% of a step) 2-3x as often.
   - It is not per socket (GPU0+1 on CPUs 0-63, GPU2+3 on 64-127). Configs went over +5 ms in 7.6%
     with only the same-socket lane busy, 6.3% with only other-socket lanes busy, and 2.4% with all
     idle. The mechanism is unknown.
   - Configs at affected pairs show no change; their own pool dominates.
   - It is a small extra source of ranking noise for the ~25% of unaffected configs that ran while
     another lane was at an affected pair. It does not favour particular splits (split levels are
     removed). Single-node runs have one lane, so they do not have it.

## Runs 9-10 (2026-11-14): default (32, 16) repeats, then a clean pass

One chained command per box (~9.4 h), in a new tmux window:

```bash
cd ~/mig_pp && ./investigate.sh --runs pairs --pairs "32,16;32,16" --pair-steps "" ; \
echo performance | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null && \
OMP_NUM_THREADS=1 ./investigate.sh --runs pairs --pairs "32,16;8,4;16,8;8,2;16,4;32,8;16,2;32,4;32,2;32,16;8,4;16,8;8,2;16,4;32,8;16,2;32,4;32,2" --pair-steps events ; \
echo schedutil | sudo -n tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null
```

- **Run 9:** the (32, 16) oracle twice per box, default threads and `schedutil` (oracle_v2's
  conditions).
- **Run 10, "clean":** one CPU thread per rank and `performance`, all 9 pairs twice per box (oracle,
  plus events on the fastest and slowest split).
- Data: `logs/mig{1,2}_run9`, `logs/mig{1,2}_run10`. All 76 jobs `ok`.

Checks:

- **Run 10 ran clean.** `torch_threads=1` on every rank. Launch took 0.67-0.76 ms per layer on
  every rank in all 72 events processes, i.e. full clock. The governor is back to `schedutil`.
- **One thread changes nothing where the pool is not used.** At (8, 4) and (16, 8), run 10 matches
  run 6 (full clock, default threads) within ±0.7%, split by split.
- **Clean runs repeat.** Over 121 splits, the spread across the 4 runs has a median of 0.37% and a
  max of 0.98%. mig2 vs mig1: -0.8% to +0.5%.

**Winners, clean vs default.**
- Default = 128 threads + `schedutil`: run 2's oracle, plus run 5 at (8, 4) and (16, 8) and run 9
  at (32, 16), so 5 runs at those three pairs. The other 6 pairs have 1 default run, so their
  default side has ±1-3% noise.
- The last two columns give how much slower each condition's winner is under the other condition.

| Microbatches | Pair | Clean winner (runs won of 4) | Default winner | Default's winner, clean | Clean's winner, default |
|---|---|---|---|---:|---:|
| 2 | (8, 4) | tie: 6 splits within 0.5%, rank 0 23-27 | [26, 4, 1, 1] | +0.0% | +0.0% |
| 2 | (16, 8) | [22, 7, 2, 1] (3; [21, 8, 2, 1] by 0.1% in the 4th) | [24, 6, 1, 1] | +1.1% | +2.6% |
| 2 | (32, 16) | [21, 8, 2, 1] (4) | [19, 9, 3, 1], 5 of 5 runs | +2.5% | +1.0% |
| 4 | (8, 2) | [19, 9, 3, 1] (3) | [18, 9, 4, 1] (1 run) | +1.8% | +0.6% |
| 4 | (16, 4) | [19, 9, 3, 1] (4) | [21, 8, 2, 1] (1 run) | +2.4% | +3.0% |
| 4 | (32, 8) | [18, 9, 3, 2] / [19, 9, 3, 1], 0.03% apart | [19, 10, 2, 1] (1 run) | +0.5% | +1.8% |
| 8 | (16, 2) | [17, 9, 4, 2] (4) | same | 0 | 0 |
| 8 | (32, 4) | [17, 9, 4, 2] (4) | same | 0 | 0 |
| 16 | (32, 2) | [16, 9, 4, 3] (4) | same | 0 | 0 |

- **At 8-16 microbatches the CPU conditions do not change the winner.**
- **At 2-4 microbatches they change it at 5 of 6 pairs** ((8, 4) is a tie either way). Picking the
  default winner costs 0.5-2.5% under clean conditions.
- **At (32, 16) both conditions are stable and they disagree:**
  - Default: [19, 9, 3, 1] in all 5 runs, on both boxes, 58.5-58.9 s.
  - Clean: [21, 8, 2, 1] in 4 of 4 runs.
  - [20, 8, 3, 1] and [21, 7, 3, 1], first in run 3's events and raw runs, are not in the oracle
    candidate list, so run 10 did not measure them.
- **(8, 4) has no single winner even at full clock.** Across runs 6 and 10 (8 runs), 4 different
  splits came first, all within 0.5%.
- **The best split, default -> clean:**
  - (8, 4) -7.3%, (16, 8) -5.2%, (32, 16) -19.1%
  - (8, 2) -3.7%, (16, 4) -3.7%, (32, 8) -1.9%
  - (16, 2) -1.8%, (32, 4) -1.2%, (32, 2) -1.2%
  - Except at (32, 16), this is the clock alone, since the pool is not used at the other pairs.
  - Splits heavy on the 5GB slices gain up to 28%.
- **Non-GPU time per step, clean:** ~6-8 ms in the top splits at 2-4 microbatches and 7-18 ms at
  8-16. Splits heavy on the 5GB slices still take up to 37 ms.

**For oracle_v2:** at the 8-16 microbatch pairs its winners are the clean winners. At the 2-4
microbatch pairs and the pool-affected pairs, they are partly set by the CPU. Runs 9-10 are
diagnostics and are not comparable with oracle_v2.

## Run 11 (2026-11-14): default repeats of (8, 2), (16, 4), (32, 8)

`./investigate.sh --runs pairs --pairs "8,2;16,4;32,8;8,2;16,4;32,8" --pair-steps events` on both
boxes, `schedutil`, `OMP_NUM_THREADS` unset. With run 2, 5 default runs per split. All `ok`. Data:
`logs/mig{1,2}_run11/`. Details: `learnings.md` 15 and 16.

| Pair | Winner per run | Near-best group (median) |
|---|---|---|
| (8, 2) | [18, 9, 4, 1] x2, [19, 9, 3, 1] x2, [20, 9, 2, 1] | [18, 9, 4, 1], [19, 9, 3, 1], 0.1% apart |
| (16, 4) | 4 different winners in 5 runs | 6 splits within ~1.6% |
| (32, 8) | [19, 10, 2, 1] x4, [20, 9, 2, 1] | [19, 10, 2, 1] alone; next +1.4% |

- One default run was not enough at (8, 2) and (16, 4); at (32, 8) the winner is stable.
- Noise: 23 of 82 splits are noisier than their pair's typical run-to-run variation (about 4
  expected by chance), and one run reverses two splits' order often below a 2% gap
  (`learnings.md` 16).

## Runs 12-14 (2026-11-14/15): near-best splits, then repeats

Default conditions on both boxes (mig2 runs each list reversed). Run 12: `--runs near --pairs
"8,4;16,8;32,16;8,2;16,4;32,8"`; run 13: `--runs near --pairs "16,2;32,4;32,2"`; run 14: `--runs
pairs` with those 3 pairs twice per box, oracles only. `NEAR_BEST` (404 splits) is in
`vicuna7b_40gb_split_order.py`. All `ok`. Data: `logs/mig{1,2}_run{12,13,14}/`. Details and the
near-best group of every pair: `learnings.md` winners table, 16 and 17.

- One new winner: (32, 16) [20, 8, 3, 1] on both boxes, 1.9% ahead of [19, 9, 3, 1], which the
  earlier oracles never compared with it.
- (16, 8) and (16, 4) stay ties (8 splits within 2% each); the other 6 pairs are unchanged.
- Runs 12 and 13 sit within 0.3% of the earlier default runs on shared splits (-1.3% at (8, 4)).

## Run 17 (2026-11-24, mig3): default vs max clock, blocks 1-4

`INV_HOST=mig3 ./clock_study.sh` (commit f16ada2), one PCIe box (mig3, new machine). Problem pairs
(8, 4), (16, 8), (16, 4), (8, 2), union of NEAR_BEST + BY_PAIR splits (48/48/51/38), blocks
default / max / max / default, so 2 runs per split per condition. Default = `schedutil`, GPU clocks
reset; max = `performance` + GPU SM locked at 1410 MHz. All 740 configs `ok`. Data:
`logs/mig3_run17a/`. Scripts: `investigative_runs_results/scripts/run17_repeats.py`,
`run17_clocks.py` (argument: the export folder). Block 5 (stable pairs at max, once): (32,16) 58,
(32,8) 35, (16,2) 48, (32,4) 48 splits, all ok; stopped 04:55 UTC 11/25 during (32,2) (lease
end), so (32,2) at max goes to P2. Full data: `logs/mig3_run17c/` (supersedes `mig3_run17a/`).
Block 5 not analysed yet; the results below are blocks 1-4.

- **Clocks held.** Max blocks: SM 1410 MHz in every sample; CPU p10 1.79 GHz. Default blocks: CPU
  p10 1.49 GHz; the GPU still runs at 1410 MHz when busy (210 MHz only when idle), so the two
  conditions differ in the CPU governor, not the GPU clock.
- **The CPU governor causes the run-to-run variation** (same as run 6, new box):

  | Pair | Repeat diff, default: median / worst | Repeat diff, max: median / worst |
  |---|---|---|
  | (8, 4) | 1.41% / 23.9% | 0.18% / 1.23% |
  | (16, 8) | 0.72% / 19.3% | 0.22% / 0.95% |
  | (16, 4) | 0.60% / 4.1% | 0.24% / 0.76% |
  | (8, 2) | 0.88% / 5.3% | 0.24% / 0.86% |

  The big default differences go both ways (block 1 slower in some splits, block 4 in others):
  noise, not drift.
- **Cost of `schedutil`, best split vs best split:** (8, 4) +7.7%, (16, 8) +4.2%, (16, 4) +3.1%,
  (8, 2) +2.2%. Per split, median +2.6 to +7.2%; splits heavy on the 5GB slices up to +40%
  ([13, 8, 6, 5] at (8, 4) -28.5% at max; run 6 had 12-28%).
- **Winners at max** (mean of 2; gap to runner-up): (8, 4) [23, 6, 2, 1], 0.76%, just above the
  noise (run 6 on mig1/mig2: [24, 6, 1, 1]; here +0.9%); (16, 8) [22, 7, 2, 1] = run 6, tie with
  [23, 6, 2, 1] (0.04%); (16, 4) tie [19, 9, 3, 1] / [20, 9, 2, 1] (0.01%); (8, 2) [19, 9, 3, 1],
  0.24% ahead of [20, 9, 2, 1]. Both max repeats pick the same winner except the (16, 8) tie.
- **Winners under default:** repeats agree at (16, 4) and (8, 2), disagree at (8, 4) (each
  repeat's winner +6.5% / +7.7% in the other) and (16, 8) (+0.7% / +1.9%). Gaps between the top
  splits are 0.6-1.2% under both conditions; under default one run's noise is bigger than that.
- Not confirmed: run 10's "winners differ between `schedutil` and full clock at the 4-microbatch
  pairs". (16, 4)'s change is inside a tie; (8, 2) has the same winner.

## Mistral-7B (32,8): the frozen pick misses the 2% group (2026-11-28)

P3 Run B on mig5, main condition (steps 1-3 + the (8,2) 3rd run). The blind test passes as
pre-registered (8/9 in the 2% group, median regret 0.48%, worst 2.62%; `mig_pp/milp/SCORING.md`),
and (32,8) is the one pair outside the group: pick [20, 8, 3, 1] 55.00 s vs the best
[20, 9, 2, 1] 53.60 s, +2.62%, rank 9 / 146.

- **Not the thread pool.** 8 x 4096 = 32,768 values is not above the pool threshold, and the run is
  1 thread. (32,16), the pool-affected pair, passes (+1.61%).
- **Not the per-layer compute.** Measured layer-stack GPU time per microbatch
  (`decode_compute_mean_ms_rank*`) fitted over ~150 splits per pair matches the ILP's per-layer GPU
  term within 1% on every slice, at all 6 pairs checked (R^2 1.000).
- **What is mispriced: how extra work on one rank enters the decode step.** One-layer moves from
  the best, ms per decode step, measured vs ILP:

  | Move at (32,8) | Measured | ILP |
  |---|---|---|
  | rank 1 -> rank 2 (= the frozen pick) | +2.74 | -0.56 |
  | rank 1 -> rank 0 | +2.00 | -0.04 |
  | rank 0 -> rank 2 | +0.11 | -0.51 |

  The first move's 3.3 ms/step error over 512 steps (~1.7 s) is the whole miss. Same direction at
  every 4-microbatch pair: adding a layer to ranks 1-2 is under-priced. At 2 microbatches the
  under-priced move is adding to rank 0 (rank 1 -> 0: measured +0.5 to +1.2 ms/step, ILP -0.4 to
  -1.6), why the ILP leans rank-0 heavy there and the 2-microbatch regret grows with microbatch
  size (+0.48 / +1.10 / +1.61% at (8,4) / (16,8) / (32,16)).
- **Cause (sandbox, 2026-11-28): the ILP's CPU launch time is ~15% too high.** Its launch term is
  `layer_ops`' 40 kernels per layer x the CPU probe's 18.85 us per kernel = 0.754 ms per layer (every
  model). With it rank 0 looks CPU-bound (15.4 ms to launch a microbatch) and hands microbatch 2 to
  rank 1 only after launching microbatch 3 (publish one behind), at 61.7 ms; rank 1 then ends the step
  with two microbatches back to back, so taking a layer off rank 1 saves time twice and [20, 8, 3, 1]
  predicts 0.54 ms/step faster. In the runs rank 0's CPU is ahead of its GPU (T23 flush block 4.1 ms
  per send): microbatch 2 reaches rank 1 earlier, no backlog, and rank 2's extra layer is on the
  critical path.
- **Sandbox test** (frozen ILP, every `Lc` term x f; `wip/mistral7b_32_8_launch_sandbox.py`):

  | At (32,8) | f = 1.00 (frozen) | f = 0.85 |
  |---|---|---|
  | T23 per send, best, ranks 0/1/2 (measured 4.14 / 2.08 / 1.10 ms) | 1.77 / 3.24 / 1.01 | 4.11 / 1.98 / 1.08 |
  | T23, pick (measured 4.05 / 1.83 / 2.08 ms) | 1.77 / 2.74 / 1.54 | 4.11 / 1.76 / 2.04 |
  | 9 one-layer moves: mean error, sign right | 1.29 ms/step, 6/9 | 0.29 ms/step, 9/9 |
  | Picks in the measured list, 9 pairs | 8/9, worst 2.62% | measured best at all 9 |

  f = 0.75 is worse again (7/9). T25 (receiver waits) stays 1.5-3 ms under at every f; does not move
  picks. 0.85 x 0.754 = 0.64 ms per layer, close to the Vicuna events runs' 0.67 (`PROBES.md`, v6).
- **Why the probe is high: known since probe v6 (2026-11-16), never explained.** v6 refuted a cold
  start (2.5%); v7's harness-style timing (`launch_harness`, printed only) still gives 0.767 ms per
  layer. Untested difference: the probes launch into a shallow GPU queue (at mb 8 the GPU nearly
  keeps up; `harness_launch_us` synchronizes before every stack); the pipeline launches a microbatch
  or more ahead of a busy GPU. Longer contexts and 4 processes would make the pipeline slower, not
  faster.
- **Status: diagnosed, not applied** (user, 2026-11-28). f is fitted to these runs, not a constant;
  the frozen ILP stays for Qwen, Llama and the S freezes, S1's probes stay v7.1. Next: probe v7.2
  (`mig_pp/milp/PROBES.md`) measures launch with a deep GPU queue; ~0.65 ms per layer there would be a
  measured fix for a later, disclosed ILP version. Practical impact small (heuristics 8-51% off).
  Scripts: `wip/mistral7b_32_8_compute.py`, `_moves.py`, `_transport.py`, `_launch_sandbox.py`.

## SXM4 box mig-s-1: no CPU governor, and the ILP's clock mode (2026-11-29)

- **mig-s-1 exposes no cpufreq** (`setup.md`): `acpi-cpufreq` is built in but never binds, so no
  governor exists, sudo or not. The firmware manages P-states: measured with `/proc/cpuinfo` while
  loads ran, 100% busy cores 3092 MHz, a ~10% busy loop 2445 MHz, idle 2445 MHz (base). A lightly
  loaded core can run launches ~21% slower; under `schedutil` on mig1/mig2 the factor was 2.25x.
  oracle_v2's 80GB runs were on this same machine (user, 2026-11-29), so under the same behaviour.
- **Does the current model's clock mode handle a load-dependent clock?** Scored on Vicuna-7B, run 17's
  `schedutil` blocks 1 + 4 on mig3 (2 runs per split), the 4 pool-free problem pairs; model = repo's
  `graph_placement`, probe set mig4 (v7 + gap, clock model from v3's governor probe), live gap, no
  pool term. Validation only (scratchpad `sandbox/clock_mode_vicuna.py`):

  | Pair | Best | `clock="schedutil"` | `clock="fast"` |
  |---|---|---|---|
  | (8,4) | [23, 7, 1, 1] | [28, 2, 1, 1] +2.12% | [27, 3, 1, 1] +0.97% |
  | (16,8) | [22, 8, 1, 1] | [26, 4, 1, 1] +2.61% | [23, 6, 2, 1] +4.83% |
  | (16,4) | [20, 9, 2, 1] | [19, 9, 3, 1] +2.04% | [19, 9, 3, 1] +2.04% |
  | (8,2) | [19, 9, 3, 1] | [19, 9, 3, 1] 0.00% | 0.00% |
  | In the 2% group | | 1/4, median 2.08%, worst 2.61%, tau +0.54..+0.75 | 2/4, median 1.50%, worst 4.83%, tau +0.49..+0.64 |

  The clock mode improves the ranking and the worst case but not the picks; both miss at 2-4
  microbatches, where the CPU matters and where the launch base is ~15% high (Mistral (32,8) above).
  Caveats: 4 pairs, mig4 probes vs mig3 data, a clock model from mig1's probe.
- **Decision (user, 2026-11-29):** S keeps the frozen `clock="fast"` as primary; probe B on mig-s-1 at
  the handoff gives `clock="schedutil"` mode as a sensitivity result (`mig_pp/milp/SCORING.md`, "S1
  clock mode"). If S misses at 2-4 microbatch pairs, the named causes are the launch base (probe
  v7.2) and the firmware clock (probe B), neither fitted.

## Still open

- **Why the probes measure CPU launch ~15% above the pipeline** (0.75-0.77 vs 0.64-0.67 ms per
  layer): the cause of Mistral-7B's (32,8) miss. Probe v7.2 tests GPU queue depth.
- **Does "at 4-16 microbatches the microbatch count sets the clean winner" hold beyond Vicuna-7B
  on 20/10/5/5?** (At 2 microbatches batch size still matters, run 10.)
  - Run 10 is one model on one layout.
  - Planned: a paired diagnostic on the 80GB box when it is available.
    1. Repeat a few oracle_v2 configs as they were run, to check the box has not drifted.
    2. Run a clean pass over a few splits per model and pair: oracle_v2's top ~5, the clean-rule
       candidates and 1 slow split.
  - Priority: the 2-4 microbatch pairs and the pool-affected pairs.
- **Batch 64 is not validated (parked, 2026-11-14).** The graph ILP prints picks for the batch-64
  pairs, but nothing measures them on mig1/mig2. Batch 64 needs the 80GB box. Validate there,
  including the thread pool, which affects (64, 16) and (64, 32) for 7B models.
- **Does the thread pool reorder splits at the affected pairs?**
  - Single-node (32, 16): yes, measured both ways (run 8).
  - 80GB: yes, from comparing oracle_v2's pairs ("oracle_v2 80GB: the pool reorders splits too").
  - Cross-node: later.
  - Why the 80GB direction differs by model is open.
- **Cross-lane interference on cc@mig: measured, small (problem 7).** The lanes had separate CPU
  sets. The tail of configs with +5 ms/step or more grows 2-3x while another lane is at an affected
  pair, on either socket; the median does not move. What carries it across lanes is open.
- **Why one pooled copy costs ~6.5 ms: measured by probe v3 (2026-11-15).** One pooled copier next
  to a process launching back to back: 6.6 ms per copy. The same copy takes 27 us back to back
  alone, 0.25-0.36 ms after idle gaps, ~35-47 ms with 3-4 copiers at once (`mig_pp/milp/PROBES.md`).
  Why the pool is that slow next to one busy process is still open.
- **Run 4 (Qwen NCU with output head) is exported but not analysed** (`logs/mig{1,2}_run4`).
