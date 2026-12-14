# Qwen2.5-14B on SXM4: candidate probe changes

Working document, written 2026-12-12 before the S2 lease (Mon 12/14 2:55 pm - Tue 12/15 2:30 pm EST).
Lists every probe change we could make to close the Qwen2.5-14B gap, with the measured evidence for
each and what it would cost. **Nothing here is decided**; the ones we adopt get pre-registered in
`mig_pp/milp/SCORING.md` before the probe runs, and whatever the probe measures is then used
unconditionally (`memory: ilp-constants-never-fitted`).

Framing agreed with the user (2026-12-12): S1 is the data that found the miss, so it is **development
data** for any new version. A new version may be *checked* on S1 to decide whether to spend lease time
on a real test; that number is never a paper result. The paper reports the fresh-pair test (batch 24 /
48, never measured on any box) and says plainly that the probe points were added after seeing the S1
miss. One version per probe: not "try several and keep the best".

## What is wrong (measured, S1)

Frozen v1 on S1, 14 pairs per model:

| Model | In the 2% group | Median regret | Worst |
|---|---|---|---|
| Vicuna-13B | 13 / 14 | 0.63% | 2.44% |
| Llama-2-13B | 14 / 14 | 0.46% | 1.87% |
| Mistral-Small-24B | 14 / 14 | 0.26% | 1.33% |
| **Qwen2.5-14B** | **4 / 14** | **2.70%** | **4.80%** |

Qwen's picks are off by one layer at 4-32 microbatches (rank 0 one to three layers light) and by five to
seven layers at 2 microbatches (rank 0 heavy). Not an architecture modelling error: per-rank layer-stack
predictions are accurate on every rank, Qwen included.

### Fact 1: the 40GB slice's live gap jumps at microbatch 1, and only there

`gap_live_us_per_kernel` from the S1 probe sets (`probe_sets/mig-s-1-gpu*.json`):

| Slice | mb 1 | mb 8 | mb 32 |
|---|---|---|---|
| GPU 0, 40GB | 3.54 | 1.55 | 1.38 |
| GPU 1, 40GB | 3.55 | 1.52 | 1.31 |
| GPU 2, 40GB | 3.34 | 1.57 | 1.39 |
| GPU 3, 40GB | 3.08 | 1.44 | 1.17 |
| any GPU, 20GB | 1.23-1.41 | 1.11-1.31 | 1.13-1.39 |
| any GPU, 10GB | 1.18-1.31 | 1.13-1.22 | 1.13-1.34 |
| mig5 (PCIe), 20GB | 1.51 | 1.31 | 1.24 |

So: the jump is on the 40GB slice of every SXM4 GPU, on no smaller slice, and on no mig5 slice. v1
interpolates in log(mb) between 1, 8 and 32, so **microbatch sizes 2 and 4 sit on the steepest
unmeasured part of the curve** and rank 0 (the 40GB slice) is overpredicted by roughly 60 us per layer
there. mig5 has no such jump, which is consistent with Qwen2.5-7B passing on PCIe (8/9) while
Qwen2.5-14B fails on SXM4.

### Fact 2: Qwen runs closest to the CPU/GPU crossover at small microbatch sizes

Per decoder layer on GPU 0's 40GB slice, context 320, from the probe set and the model's op list
(`layer_ops.layer_us`; CPU launch = `launch_us` 21.47 us x 40 kernels = 858.8 us). GPU time **must
include the kernel-boundary gap**, which `graph_placement.py:245` adds to `gpu_seconds_per_layer`:

| Model | mb | GPU only | GPU + gap | CPU launch | Binds |
|---|---|---|---|---|---|
| Qwen2.5-14B | 2 | 765.6 | **880.7** | 858.8 | GPU, by 2.5% |
| Qwen2.5-14B | 4 | 777.6 | **866.1** | 858.8 | GPU, by 0.8% |
| Qwen2.5-14B | 8 | 807.3 | **869.2** | 858.8 | GPU, by 1.2% |
| Qwen2.5-14B | 16 | 877.9 | 936.4 | 858.8 | GPU, by 9% |
| Qwen2.5-14B | 32 | 1014.4 | 1069.4 | 858.8 | GPU, by 25% |
| Vicuna-13B | 2 | 890.3 | ~1005 | 858.8 | GPU, by ~17% |
| Mistral-Small-24B | 2 | 1461.7 | ~1577 | 858.8 | GPU, by ~84% |

**Correction (review, 2026-12-13):** an earlier version of this file compared *GPU without the gap*
against CPU launch and concluded Qwen is launch-bound. That was wrong: with the gap included Qwen is
GPU-bound at every microbatch size we run. The defensible claim is narrower and still explains the
sensitivity: at mb 4-8 Qwen's two sides are within ~1-3% of each other, where Vicuna-13B is ~17% and
Mistral-24B ~84% clear, so Qwen alone sits near the crossover and an error in **either** term can flip
which side binds and move the pick. Consistent with one layer costing Qwen 4.6-4.8% at 16-32
microbatches while costing the others under 1.5%.

### Fact 3: the probes measure CPU launch ~15% above what the pipeline shows

Open item in `problems.md`: probes give 0.75-0.77 ms per layer, the pipeline 0.64-0.67 ms. Probe v7.2
(deep GPU queue) was built to explain this and came back **inconclusive on mig-s-1**: its `deep_real`
method kept the queue deep in 0% of stacks, and `deep_sleep` showed no launch change (-0.0% to -0.1%).
On mig5 the same probe found ~15%.

**Correction (review, 2026-12-13): the 15% figure is from PCIe measurements.** Its magnitude has never
been established on SXM4, where the only probe that looked (v7.2) found nothing. Do not state it as a
property of mig-s-1.

### Fact 4 (diagnostic only, not evidence for adopting anything)

What-ifs run on S1 during the 12/01 investigation, **selection-contaminated, never to be presented as a
result**: the gap change alone moved nothing for Qwen; cutting launch by 10% gave 11/13; both together
12/12 with worst 0.41%. These numbers say only that the launch term is where the leverage is. They
cannot justify a correction, because the correction was chosen by the score.

## Bug found while reviewing this plan: the gap's divisor (fixed 2026-12-13, before S2)

`boundary_gap` measured total idle time over an 8-layer stack and divided by `kernels(stack,
copies=True)`, which counts Memcpy/Memset. `graph_placement` multiplies the result by the layer's
**compute**-kernel count from `layer_ops.layer_us` (40 for the probe's stack shape) -- note this is not
`constants["kernels_per_layer"]`, which the graph uses only for CPU launch; an earlier version of this
section said otherwise. The two conventions disagreed, and disagreed by a different amount at each
microbatch size, although the stack was identical:

| GPU 0, 40GB slice | mb 1 | mb 8 | mb 32 |
|---|---|---|---|
| probe kernels per layer (incl. copies) | 48 | 41 | 40 |
| measured idle per layer, us | 170.0 | 63.5 | 55.1 |
| what the ILP charged (gap x 40), us | 141.6 | 62.0 | 55.1 |
| error | **-17%** | -2% | 0% |

Same on all 4 GPUs; on the 20GB slice the mb-1 and mb-8 errors are -17% and -11%. **The error is
largest exactly where Qwen's misses are**: small microbatch sizes on rank 0 (the 40GB slice).

**Cause: measured, 2026-12-13 (third review).** This section first attributed the extra kernels to
allocator memsets at small microbatch sizes. That was wrong. The S1 validation traces do carry kernel
names -- in `~/Desktop/AP/logs/s1_probes/probes_s1_gpu*/constants_mig.json`, outside the repo, which an
earlier revision of this section wrongly said had not been exported. They show the real cause:

| GPU 0, decode ctx 320 | mb 1 | mb 8 | mb 32 |
|---|---|---|---|
| Vicuna-7B, 40GB: kernels (of which split-KV) | 41 (2) | 40 (0) | 40 (0) |
| Vicuna-7B, 20GB | 41 (2) | 40 (0) | 40 (0) |
| Vicuna-7B, 10GB | 40 (0) | 40 (0) | 40 (0) |

At microbatch 1 flash attention takes its **split-KV path**: `flash_fwd_splitkv_kernel` *and*
`flash_fwd_splitkv_combine_kernel`, two kernels where `layer_ops` models one, so the layer launches 41
instead of 40. At mb 8 and above it uses the single-kernel `flash_fwd_kernel`. Identical on all four
GPUs. So the count varies with **which kernels CUDA chooses at that microbatch size**, not with
allocator behaviour -- which is also why the 10GB slice's counts move in the other direction.

Two separable things follow. The **divisor fix** stands on arithmetic alone: the two counts differ and
the probe used the wrong convention, whatever picks the kernels. Separately, `layer_ops` **under-counts
the attention kernel by one at microbatch 1** on the slices that take the split-KV path, which touches
every model's GPU term at mb 1 and is a finding in its own right -- reported separately, **not** folded
into v1.1, since changing `layer_ops` to model the split is a composition change, not a probe change.
S2's `kernel_names` will confirm the same switch in the probe's own stack.

Two consequences:
1. The mb-1 "jump" in fact 1 is measured under a different counting convention from mb 32, so part of
   the curve v1 interpolates across is a counting artefact, not slice physics. Adding points at 2 / 4 /
   16 without fixing this would add more points to a mis-scaled curve.
2. A launch probe (candidate B) would have inherited the same mismatch, so this fix is a prerequisite
   for B being interpretable at all. It is also most of what candidate C was asking for.

**Fix:** `boundary_gap` now records both counts (`kernels` = compute only, the divisor;
`kernels_all` = including copies, for the record) and divides by the compute count. `kernel_us` still
includes copy time, since it is subtracted from the span, so a layer's internal copies stay out of the
gap. `probe_constants.gap_count_problems()` warns when a probe set's per-layer compute count disagrees
with `kernels_per_layer`, or when it predates this fix. The ILP is unchanged.
Tests: `tests/test_gap_count.py` (4 pass).

**Consequence for S2:** every existing gap value was measured under the old convention, so new probe
values are not comparable with the old ones at small microbatch sizes. v1 and v1.1 will therefore differ
by more than the added points, which makes the **control** (v1's rules on the new probe, gap read at
mb 1 / 8 / 32 only) necessary to separate the counting fix from the new points.

## Candidate probe changes

Ordered by how directly each follows from a measured fact. "Cost" is probe time on the box.

### A. Gap at the microbatch sizes we actually run  (evidence: fact 1; cost ~15 min; code done)

Measure `boundary_gap` at mb 1, 2, 4, 8, 16, 32 instead of 1, 8, 32, on every slice of all 4 GPUs.
Replaces interpolation across the jump with measurement.

- **Already in the code**: `PRIMITIVE_CONFIG["gap_mb"] = [1, 2, 4, 8, 16, 32]` (`measure_common.py`).
- **No ILP change**: the interpolation already runs over whatever points exist. Verified on the Mac:
  adding points at 2 / 4 / 16 carrying v1's own interpolated values leaves all 216 test predictions
  identical (scratchpad `gap_identity.py`). So any difference comes from measured values only.
- **Expected effect**: lowers rank 0's predicted per-layer time at 2-4 microbatches. By fact 4 this
  alone probably does not move Qwen's picks, but it is the one change that is unambiguously a
  measurement fix rather than a model change.
- **Risk**: none to the method. It may simply show the curve is as interpolated.

### B. Launch measured the way the pipeline launches  (evidence: facts 2 + 3; cost ~20 min; code to write)

**Protocol revised after review (2026-12-13).** Three objections to the first draft, all accepted:
rank 0 does not receive before every microbatch (its first two launches are back to back); a synthetic
`torch.cuda._sleep` does not reproduce the CPU state after a real handoff; and requiring each target
model's own layer as a *calibration* input would weaken the model-agnostic contribution. Revised: measure
reusable **synthetic** layer shapes, record CPU dispatch time, GPU execution span and the kernel count
(both conventions) under identical conditions, and use real Qwen layers for **validation only**.

v7.1 measures launch as a shallow timed stack; v7.2 tested a deliberately deep queue and was
inconclusive here. Neither reproduces a pipeline rank's state: a rank wakes from a receive, launches
one microbatch's full layer stack back to back, with its CPU at the pipeline's clock and pinning, while
other ranks' processes run on the same socket.

Proposed probe: for each slice and each microbatch size in {1, 2, 4, 8, 16, 32}, launch the model's
layer stack back to back N times, timing CPU-side launch per kernel, with
1. the process pinned as the harness pins a rank,
2. three sibling processes doing the same on the other slices (the real socket contention),
3. a sleep before each window, to arrive from an idle-ish state as after a receive,
4. both the generic probe layer and the model's own op list, to see whether the op mix matters.

Report launch us per kernel per case; adopt whatever it measures, no ratio applied by hand.

- **Expected effect**: this is where fact 2 says the leverage is. If pipeline-like launch is genuinely
  lower than 21.47 us, rank 0 stops being launch-bound at the margin and Qwen's picks move.
- **Risk**: it may show no difference (like v7.2), in which case the 15% mismatch stays unexplained and
  Qwen stays unfixed. Must be written and pre-registered before Monday or it is useless to us.
- **Honesty note**: B is also the change the contaminated what-if liked. That is a reason to keep its
  protocol strictly about reproducing pipeline conditions, with no tuning knob, and to pre-register it.

### C. Kernel count from the model's own layer, not the probe layer  (evidence: fact 2; cost 0, local)

**Largely done**: the counting bug above was the concrete form of this candidate. What remains is the
model-specific part below.

Both gap and launch are measured on a generic decode layer with Llama-7B shapes and 40 kernels, then
scaled by `kernels_per_layer`. Qwen2.5-14B is the only S-model with `bias: True` (q/k/v bias adds), so
its real kernel count may differ from 40. The op list already models it; what to check is whether
`layer_ops` and the probe agree for Qwen specifically.

- **Measured so far**: `layer_ops` reports 40 kernels per layer for Qwen-14B, Vicuna-13B and
  Mistral-24B alike at mb 2/4/8 on the 40GB slice. So no discrepancy is visible from the Mac.
- **Possible probe step**: count kernels of a real Qwen-14B decoder layer on the box (as probe v7.1
  item 1 did, which found 40 vs 35) and compare with the op list's 40.
- **Expected effect**: probably none, but it is cheap and it closes a stated limitation ("the gap and
  launch terms are measured on one generic layer and applied to every model").

### D. Gap measured with the model's own layer shapes  (evidence: fact 1 + the fact 1 anomaly; cost ~20 min)

The 40GB-slice jump at mb 1 is unexplained. If it is an artefact of the probe layer's shapes (Llama-7B
widths on a 3g.40gb slice) rather than a property of the slice, then measuring the gap with each model's
layer shapes would remove it instead of interpolating through it.

- **Expected effect**: either confirms the jump is a slice property (keep A) or shows it is
  shape-dependent (then the gap term should be parametric in shape, a bigger change).
- **Risk**: makes the gap term model-dependent. Still legitimate (it stays a generic primitive
  parametric in shape, as the constants rule allows), but it is a larger change than A and would need
  its own pre-registration and test. **Not for Monday.**

### E. Per-slice launch, not one launch number per box  (evidence: fact 1's slice asymmetry; cost included in B)

`launch_us` is one value per GPU (21.42-21.58 across the 4), while the gap is per slice and differs
sharply by slice. If launch also differs per slice (different NUMA distance, different sibling load),
rank 0's term is wrong in a way that only shows at the launch-bound edge, i.e. only for Qwen.

- **Expected effect**: unknown, untested. Cheap to fold into B by running B per slice.
- **Risk**: none; it is a finer measurement of the same primitive.

### F. Step-level fixed costs at 2 microbatches  (evidence: the 2-microbatch pattern; cost ~10 min)

At 2 microbatches Qwen's pick is 5-7 layers heavier on rank 0 than the best, a different failure shape
from the one-layer misses at 4+. With only 2 microbatches the step is dominated by the handoff structure
(FLUSH(k) after LAUNCH(k+1)), so `step_start_us`, handshake and token round trip matter proportionally
more. These are measured once per box, not per microbatch count.

- **Possible probe step**: measure handshake / ACK / step-start at each microbatch count rather than
  once, since queueing behaviour may differ when only 2 microbatches are in flight.
- **Expected effect**: could address the 2-microbatch misses specifically, which A and B may not.
- **Risk**: more terms to measure; weakest evidence of the set. Candidate for a later round.

### G. Nothing: report v1 as it stands  (cost 0)

Qwen2.5-14B's miss is diagnosed and reported honestly: 4/14 in the 2% group, and the ILP's pick is still
15% faster than memory-proportional and 5% faster than the GPipe ILP at those pairs. The paper reports
the mechanism (facts 1-3) as a stated limitation of the current constants.

- **Why this is a real option**: this is the last SXM4 allocation. Lease time spent on a fix that does
  not land is lease time not spent on the S1 repeats, which are what turn 45/56 from provisional into
  final. If the fix fails, we want the repeats done.

## What fits in the lease

23 h 35 min. Probe A + B + C + E together: ~1 h 15 min. S1 repeats (stages C/D): ~8-10 h. Fresh-pair
test (24 pairs, two runs): ~9 h. All three fit, but only if the tooling exists before Monday 2:55 pm.

Proposed order, with the user's gate:

1. **Probe** (A + B + C + E), ~1 h 15 min.
2. **Development check on S1**, minutes, automatic: compute v1.1's picks from the probe, compare with
   v1's, score on existing S1 data, notify. Development number, never a result.
3. **User's call**: promising -> fresh-pair test (~9 h) then S1 repeats with the rest; not promising ->
   all remaining time on the S1 repeats.
4. **Export**, Tue 1-2 pm EST.

"Promising" needs a number fixed before Monday. Proposal: v1.1 puts >= 8 of Qwen2.5-14B's 14 pairs in
the 2% group (from 4) without dropping another model below its current count; v1.1 picks that S1 never
measured are listed as unknown, not guessed.

## Recommendation

**Revised again (2026-12-13, after the second review).** For Monday: the **counting fix** (in the code)
plus **A** (gap at mb 1, 2, 4, 8, 16, 32), as one version, pre-registered before the probe runs, with
the **control** alongside so the counting fix and the new points can be told apart. **E is dropped from
this round**: the constants carry one `launch_us` per GPU, not per slice, so per-slice launch is a
plumbing change through `probe_constants` and `graph_placement`, not a probe-only change, and the sealed
S2 pre-registration describes a gap-only change. **B is deferred**: its revised protocol is not a one-day
job, and the counting fix had to land first for any launch number to be interpretable. **C** is largely
absorbed by the counting fix. **D** and **F** wait for a later round. **G stays the fallback.**

**Lease budget (corrected twice).** Stage C reconstructed from the actual S1 exports: GPU 0 247 configs /
13.39 h, GPU 1 229 / 12.79 h, GPU 2 192 / 11.06 h, GPU 3 177 / 13.57 h. Longest lane **13.57 h**, not the
8-10 h first written here. With probes ~1 h and a full fresh-pair test ~9 h the total is ~23.8 h against
~22 h available before a Tue 1 pm export, so **a full fresh-pair test and Stage C do not both fit**.

The first revision proposed moving the fresh-pair test to a PCIe lease. **That was wrong and is
withdrawn.** Qwen2.5-14B does not fit on PCIe 20/10/5/5 at all. Verified locally against `memory_limits.py`
(2026-12-13): the 5 GB slices hold 4,864 MiB, and Qwen-14B's last rank needs **5,230 MiB** for a single
decoder layer, so its last rank takes 0 layers at every batch and the model has no feasible split under
`min_last_rank_layers=1`. Mistral-24B is in the same position (5,150 MiB). Vicuna-13B and Llama-13B fit
at batch 8 but not batch 32 (max layers [19, 9, 4, 4] = 36 against L=40), and a PCIe run would validate the
PCIe probe set, not the SXM4 one where the miss is. **Qwen-14B is the model under test, so its test stays
on SXM4.**

Priority order for the lease, given that a decent first-draft paper by end of January is the goal and a
reviewer round can buy later GPU time: **probes + the S1 development check + a Qwen-14B-focused fresh-pair
test** (the reviewer sizes a reduced version at ~3.2 h on the busiest GPU, before deduplication), then
**Stage C with whatever time remains**. Stage C only sharpens an already-reportable provisional 45/56 and
can be reported partial with the noise caveat; the Qwen number cannot be got any other way. The reduced
fresh-pair test supports latency comparison between versions but gives weaker evidence about distance
from the true optimum, and the draft must say so.

## Open decisions for the user

1. Adopt the counting fix + A, with E dropped and B deferred, as recommended above?
2. The "promising" threshold above, or a different one?
3. OK to suspend the one-command-per-run rule inside each branch (each branch is a chain), given travel?
4. Travel window in exact times and time zone: Tue 1-2 pm EST (export) is the slot that cannot move.

## S2 probe, GPU 2 (Mon 2026-12-14): kernel count and the S1 development check

**Kernel count.** 14 of the 18 gap points (3 slices x mb 1, 2, 4, 8, 16, 32) ran 40 compute kernels per
layer, as the op list expects. 4 ran 41:

| Slice | mb | Attention kernel seen | Extra kernel |
|---|---|---|---|
| 40GB, 20GB | 1 | `flash_fwd_splitkv` + `_combine` | the known split-KV combine (see above) |
| 40GB | 4 | `flash_fwd_kernel` only | not split-KV; not identified yet |
| 20GB | 16 | `flash_fwd_kernel` only | not split-KV; not identified yet |

**Not modelled.** The probe divides the idle time by the counted 41 and the ILP multiplies by 40, so the
gap term is about 2.5% low at those 4 points. Dividing by 40 instead leaves all 6 fresh-pair picks of
control 2 and v1.1 unchanged. Open for a later version: count the extra kernel in `layer_ops`.

**S1 development check (indication only, not a paper number).** Versions computed from the S2 GPU 2
probe, scored on S1 stages A + B + repeat, 14 Qwen2.5-14B pairs. (8,4) ran on GPU 0 in S1, so its pick
here uses the wrong GPU's probe until GPU 0's is copied.

| Version | 2% group | 3% group | Median regret | Worst |
|---|---|---|---|---|
| frozen v1 | 4/14 | 10/14 | 2.70% | 4.80% |
| control 1 | 3/14 | 9/14 | 2.81% | 4.80% |
| control 2 | 4/14 | 10/14 | 2.70% | 4.80% |
| v1.1 | 4/14 | 10/14 | 2.70% | 4.80% |

v1.1 picks the same split as v1 at all 14 pairs: the divisor fix and the added gap points do not fix
Qwen2.5-14B on S1.
