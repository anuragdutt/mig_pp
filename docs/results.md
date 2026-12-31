# Results: how the ILP's picks were tested, and what they scored

Every number below comes from `results/score.py` on the measurements in `oracle_v2/`. The picks it
scores are in `results/picks/`, and `results/freeze.py` checks that the ILP still produces them. The
ILP itself is described in `docs/ilp.md`.

## The question

For a (batch, microbatch) pair on a MIG-partitioned A100, which layer split across the unequal
slices runs fastest? The ILP (`mig_pp/milp/graph_placement.py`, "v1") picks one split per pair from
probe measurements and theory alone. The test is how much slower that pick runs than the best split
that was actually measured.

## Definitions

- **Regret** = the pick's median `total_latency_ms` over its runs / the fastest measured split's median − 1.
  It is a lower bound, because the true best split can only be faster than the best one measured.
- **2% group**: the pick's regret is at most 2%.
- **Distribution columns**: "= 0" through "<= 10%" count the pairs at or below each regret level.
  p90 is nearest rank (the ceil(0.9 n)-th smallest).
- **Verified local optimum**: every distinct one-layer move of the best split, plus its rank 2 <-> 3 swap,
  was measured and is slower. Only moves that fit in memory (`memory_limits.MemoryModel`) and leave at
  least 1 layer per rank count.
- **Baselines**, scored the same way:
  - **GPipe ILP** (`mig_pp/milp/gpipe_placement.py`): the same inputs as v1, but GPipe's step law
    (fill + (N − 1) × slowest stage).
  - **Rules**, scaled to the model's layer count by largest remainder, ties to the lower rank:
    - even 1:1:1:1
    - GPC-proportional 3:2:1:1
    - memory-proportional 4:2:1:1
  - A baseline appears only where it was measured. Some don't fit in memory, and even and GPC were not
    run on the fresh pairs.

## Run condition

- **GPU:** SM clock locked in every run (1410 MHz on the PCIe card).
- **CPU threads:** `OMP_NUM_THREADS=1` per rank.
- **CPU frequency:**
  - PCIe box: `performance` governor.
  - SXM4 box (mig-s-1): no OS governor; the firmware manages the CPU clock (2445 MHz base,
    about 3092 MHz when busy).
- **Exceptions:** two Vicuna-7B sources ran with default threads. They are flagged in the
  `omp_threads` column of `oracle_v2/`.
- **Model assumptions:** the ILP models a constant CPU clock and no CPU thread pool. These are
  assumptions of the model, not a claim about every run (see `docs/ilp.md`).

## Search space

Every split puts at least 1 decoder layer on every slice, for both measured splits and ILP picks
(`min_last_rank_layers=1`). A last slice that holds only the output head is a different optimization
(head offloading). For the paper's limitations section: for large-vocabulary models such as Qwen2.5,
head offloading may lower latency at small microbatch counts. That is left to future work.

## The tests, in the order they were frozen

Picks are frozen (computed and recorded) before the data they are scored on is read. Each picks
file's docstring gives its freeze date.

| Test | Setup | Pairs | Pre-registered acceptance | v1 result |
|---|---|---|---|---|
| Vicuna-7B, development model (not a test) | PCIe 20/10/5/5 | 9 | none | 9 / 9 in the 2% group, median 0.00%, worst 1.61% |
| Mistral-7B, blind test (frozen 2026-11-26) | PCIe | 9 | >= 7 / 9 in the 2% group, median <= 1%, worst <= 3% | **PASS**: 8 / 9, median 0.48%, worst 2.62% |
| Qwen2.5-7B, held-out test (frozen 2026-11-30) | PCIe | 9 | same as Mistral-7B | **PASS**: 8 / 9, median 0.77%, worst 2.16% |
| Llama-2-7B (frozen 2026-12-02) | PCIe | 9 | same as Mistral-7B | **incomplete**: (32,4) never measured, so not scored as a test. 8 / 8 measured in the 2% group, median 0.15%, worst 1.07% |
| S1, 4 models (frozen 2026-11-29) | SXM4 40/20/10/10 | 56 | none pre-registered | 45 / 56 in the 2% group, median 0.73%, worst 4.91% |
| Fresh pairs, batch 24 / 48, never measured before (frozen 2026-12-02) | SXM4 | 24 | overall: >= 19 / 24 in the 2% group, median <= 1%, worst <= 3%; Qwen2.5-14B: >= 4 / 6, worst <= 3% | **FAIL on both criteria**: overall 20 / 24 and median 0.00% met, worst 4.30% failed; Qwen2.5-14B 2 / 6 and worst 4.30%, both failed |

Notes on independence:

- **Mistral-7B:** before its freeze, the best splits of an earlier Mistral-7B sweep run under other
  conditions had been seen. The picks follow mechanically from the frozen model and the probe set.
  No setting was chosen with Mistral-7B in mind.
- **Qwen2.5-7B:** not fully blind. A development check of the model under other conditions had
  already been scored.
- **Llama-2-7B:** has Vicuna-7B's shapes (Vicuna-7B is a Llama-2-7B fine-tune), so its picks are
  Vicuna-7B's. What is new is the measured surface of a different checkpoint.

**The fresh-pair criteria were sealed on 2026-12-13, before any S2 data existed.** v1 fails both: the
overall criterion on worst regret (4.30% > 3%), and the Qwen2.5-14B criterion on both counts (2 / 6 in
the 2% group, worst 4.30%). A later variant, v1.2, passed both criteria. v1.2 differed from v1 in three ways:
- the probe's gap fixes (dividing by the compute-kernel count, and measuring at more microbatch sizes)
- the queued kernel-boundary gap instead of the live one
- the CPU launch time measured inside the running benchmark pipeline, on Vicuna-13B at (16,4) on
  each GPU. Qwen2.5-14B's own pipeline launch time was recorded as a check only.

S1 was used to develop v1.2 (disclosed when it was registered). On S1 the queued gap alone made
Qwen2.5-14B worse; a lower launch time helped with either gap; v1.2 uses both. On 2026-12-28 the advisor rejected v1.2, because its launch
constant comes from the workload the picks are scored on. He also judged a single 2% threshold too
strict. **The paper's headline is therefore frozen v1, reported as full regret distributions.** No new
cutoff was chosen after seeing the data. The v1.2 record and the other versions tried along the way
(v1.1, controls, v2) are in the git history: tag `paper-v1-frozen` and commit `1a2d0d3`.

## Headline: frozen v1, full regret distributions

### Fresh pairs (24, never measured on any box before), A100-SXM4-80GB 40/20/10/10

| Method | Pairs measured | = 0 | <= 1% | <= 2% | <= 3% | <= 5% | <= 10% | Median | Mean | p90 | Worst |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **v1, all** | 24 / 24 | 13 | 18 | 20 | 21 | **24** | 24 | **0.00%** | 0.88% | 3.70% | **4.30%** |
| v1, Vicuna-13B | 6 / 6 | 5 | 5 | 6 | 6 | 6 | 6 | 0.00% | 0.20% | 1.18% | 1.18% |
| v1, Llama-2-13B | 6 / 6 | 5 | 5 | 6 | 6 | 6 | 6 | 0.00% | 0.21% | 1.26% | 1.26% |
| v1, Qwen2.5-14B | 6 / 6 | 0 | 2 | 2 | 3 | 6 | 6 | 3.35% | 2.70% | 4.30% | 4.30% |
| v1, Mistral-Small-24B | 6 / 6 | 3 | 6 | 6 | 6 | 6 | 6 | 0.34% | 0.41% | 0.97% | 0.97% |
| GPipe ILP | 24 / 24 | 0 | 4 | 10 | 13 | 20 | 24 | 2.86% | 3.34% | 5.57% | 8.86% |
| Memory 4:2:1:1 | 24 / 24 | 0 | 2 | 4 | 4 | 9 | 12 | 10.68% | 9.70% | 16.93% | 18.82% |

The best split is a verified local optimum at 21 / 24 pairs.

### S1 (56 pairs; Vicuna-13B, Llama-2-13B, Qwen2.5-14B, Mistral-Small-24B), A100-SXM4-80GB

| Method | Pairs measured | = 0 | <= 1% | <= 2% | <= 3% | <= 5% | <= 10% | Median | Mean | p90 | Worst |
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

The best split is a verified local optimum at 54 / 56 pairs.

### A100-PCIE-40GB 20/10/5/5: Mistral-7B (blind) + Qwen2.5-7B (held-out)

| Method | Pairs measured | = 0 | <= 1% | <= 2% | <= 3% | <= 5% | <= 10% | Median | Mean | p90 | Worst |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **v1, all** | 18 / 18 | 5 | 10 | 16 | **18** | 18 | 18 | 0.68% | 0.88% | 2.16% | 2.62% |
| v1, Mistral-7B | 9 / 9 | 2 | 5 | 8 | 9 | 9 | 9 | 0.48% | 0.86% | 2.62% | 2.62% |
| v1, Qwen2.5-7B | 9 / 9 | 3 | 5 | 8 | 9 | 9 | 9 | 0.77% | 0.90% | 2.16% | 2.16% |
| GPipe ILP | 18 / 18 | 1 | 3 | 4 | 4 | 10 | 15 | 4.75% | 5.97% | 11.32% | 12.26% |
| Memory 4:2:1:1 | 18 / 18 | 0 | 1 | 1 | 3 | 3 | 5 | 12.37% | 11.77% | 21.03% | 21.61% |
| GPC 3:2:1:1 | 9 / 18 | 0 | 0 | 0 | 0 | 1 | 3 | 10.72% | 12.89% | 23.30% | 23.30% |
| Even | 9 / 18 | 0 | 0 | 0 | 0 | 0 | 0 | 50.90% | 51.45% | 60.42% | 60.42% |

The best split is a verified local optimum at 18 / 18 pairs. Qwen2.5-7B's even and GPC splits don't
fit in memory: rank 3's 5GB slice sits beside a 152k-vocab head. They were never run and are reported
as predicted infeasible, not as measured OOMs.

Also on PCIe:
- **Vicuna-7B (development model):** 9 / 9 pairs, median 0.00%, worst 1.61%. The best split is a
  verified local optimum at 6 / 9 pairs.
- **Llama-2-7B (incomplete):** 8 / 9 pairs measured, median 0.15%, worst 1.07%. The best split is a
  verified local optimum at 0 / 8 pairs, because its one-layer moves were not measured.

## Reading

- **Frozen v1 is within 5% of the best measured split at every pair tested:** 24 / 24 fresh,
  56 / 56 S1, and 18 / 18 PCIe blind and held-out, 98 pairs in all. At 31 of them it picked the best
  measured split itself.
- **Outside Qwen2.5-14B,** v1 is within 2% at 59 / 60 SXM4 pairs. The miss is Vicuna-13B (8,2) at
  2.44%.
- **Qwen2.5-14B is the one model where v1 is systematically off** (median 2.79-3.35%, worst 4.91%).
  On S1:
  - At 2 microbatches the pick holds 5-7 more layers on rank 0 than the best measured split.
  - At 4-32 microbatches it holds 1-4 fewer.
  - At 16-32 microbatches the pick is one layer away from the best and costs 4.55-4.91%.
- **Against the simple heuristics**, compared on the pairs where each heuristic was measured, v1's
  median regret is far lower:

  | S1 | Pairs | v1 median | Heuristic median |
  |---|---|---|---|
  | Memory 4:2:1:1 | 56 | 0.73% | 12.04% |
  | GPC 3:2:1:1 | 42 | 0.80% | 20.44% |
  | Even | 10 | 0.45% | 53.28% |

  On the fresh pairs (all 24), v1's median is 0.00% against memory-proportional's 10.68%. v1's worst
  case (4.91%) is below the median of every one of those heuristics.
- **v1 also beats the GPipe-objective ILP**, which shares v1's inputs (S1 median 3.51%, worst 16.45%).
- **The predicted absolute latency** of v1's picks, against their measured medians, is not scored;
  what is scored is the pick. The ranges:

  | Setup | Range |
  |---|---|
  | PCIe Mistral-7B | -13.29% to -3.30% |
  | PCIe Qwen2.5-7B | -13.08% to -3.51% |
  | PCIe Vicuna-7B | -11.92% to -2.01% |
  | SXM4 S1 | -8.04% to +0.62% |
  | SXM4 fresh pairs | -3.91% to +0.95% |

  The largest under-predictions are at 2 microbatches.

## Caveats

- **Regret is a lower bound.** Some pairs' best splits are not verified local optima (counts above).
- **Repeats and noise (SXM4).** All SXM4 data comes from one machine, mig-s-1 (4 x A100-SXM4-80GB),
  under the same run condition. Every repeat of a split ran on the same GPU as its first run. S1
  (2026-11-29 to 11-30) and S2 (2026-12-14 to 12-15) are two separate sessions on that machine, about
  two weeks apart. S2 added 601 rows at S1 pairs, which are pooled with S1's rows (median over a
  split's runs). Spread of a split's runs (slowest / fastest - 1), per model:

  | Pairs | Splits with >= 2 runs | Median spread | Worst |
  |---|---|---|---|
  | S1 pairs (most repeats span S1 and S2) | 75-185 per model, 502 in all | 0.10-0.29% | 1.70% (Qwen2.5-14B) |
  | Fresh pairs (S2 run 1 vs S2 run 2) | 37-53 per model, 184 in all | 0.08-0.18% | 3.77% (Qwen2.5-14B (48,16) [32, 11, 4, 1], not a v1 pick) |

  Still on one run: the best measured split at 15 / 56 S1 pairs and 3 / 24 fresh pairs, and v1's pick
  at 11 / 56 and 1 / 24.
- **Even and GPC were not measured on the fresh pairs.**
- **Memory model.** The split space comes from `memory_limits.py`, whose two constants (context
  overhead 250 MiB, KV slack 1.10) were fitted to the ok/OOM outcome of a separate 938-config sweep.
  They are the only ILP constants fitted to end-to-end benchmark outcomes, and they never saw latency.
  - The v1 picks are unchanged for overhead 0-500 MiB at slack 1.00-1.10, and at slack 1.20 with overhead 0.
  - At slack 1.20 with overhead 250 or 500 MiB, one of 116 picks moves by one layer.
  - The local-optimum counts don't change under any of these settings.
  - Details: `memory_limits.py` docstring, `docs/ilp.md`.
- **41st kernel.** At four (slice, microbatch) points on the SXM4 probe sets, a library heuristic adds
  one compute kernel per layer. These are flash-decoding split-KV at mb 1 on the 40GB and 20GB slices,
  and a cuBLASLt split-K reduce at 40GB mb 4 and 20GB mb 16. The op list counts 40, so v1's
  kernel-boundary gap term is about 2.4% low at those points. Not modelled; see `docs/ilp.md`.
