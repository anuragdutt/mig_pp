# The ILP and its probes

`mig_pp/milp/graph_placement.py` (v1) picks the layer split: how many consecutive decoder layers each
MIG slice (one pipeline rank) holds. `mig_pp/milp/gpipe_placement.py` is the baseline. It has the same
inputs and only GPipe's step law. Results: `docs/results.md`.

## The rule everything here follows

**No constant comes from the benchmark results.** Every value the latency model uses either comes from
theory (the harness code, model shapes, NVIDIA's MIG documentation) or is measured by a separate probe.
- Probes measure generic primitives, not a specific model's layer. Fitting a line to a probe's own
  sweep is a hardware measurement.
- Benchmark CSVs and logs are only for validation and diagnosis.
- A correction must come from a probe or a mechanism, never from the validation data.
- Choosing between what-ifs by their score is also fitting.

The one exception is the memory model, described below.

## The model

Each step (one prefill, then `max_new_tokens` decode steps) is a graph of timed events per rank, built
from the harness's own program order:

- LAUNCH: queue the layers' kernels.
- FLUSH: wait for D2H, then pinned -> SHM memcpy, then the handshake.
- RECV: wait for the handshake, then SHM -> pinned, then H2D, then the ACK.

Ranks publish one behind, and a single CPU thread drives each rank. The step time is the longest path
through that graph. The MILP finds the split that minimizes the summed step times. It matches brute
force; the tests check this. The module docstring has the full event list and edges.

Inputs:
- **Model shapes:** `memory_limits.REFERENCE_SHAPES`.
- **Op list:** `mig_pp/milp/layer_ops.py` traces one decoder layer on the meta device and classifies
  every call as GEMM, attention, KV append, elementwise or copy.
- **Probe set:** `mig_pp/milp/probe_sets/<box>.json`, loaded by `hardware_constants.CONSTANTS`. It holds
  the per-slice GPU primitives and the box's CPU numbers.
- **Kernel-boundary gap** (`gap_mode="live"`): the GPU's idle time between consecutive kernels,
  measured per slice and interpolated in log(microbatch size). It is added once per kernel.

Frozen v1 config: the probe set of the GPU the pair runs on, `gap_mode="live"`, `seq_len=64`,
`max_new_tokens=512`, `samples=8`, `min_last_rank_layers=1`, exact MILP (`results/freeze.py`,
`frozen_config`).

Probe sets used for the paper:

| Set | Card | Probed |
|---|---|---|
| `mig5` | A100-PCIE-40GB, 20/10/5/5 | 2026-11-26, probe v7.1, performance governor, GPU locked, 1 thread |
| `mig-s-1-gpu0` to `gpu3` | A100-SXM4-80GB, 40/20/10/10, one set per GPU | 2026-11-29, probe v7.1, GPU locked, 1 thread, firmware-managed CPU clock |

### Assumptions and what is left out

- **CPU clock:** constant, with no governor ramping modelled.
- **Threads:** one CPU thread per rank, so there is no thread-pool term.
- **Not modelled:**
  - copy engines and PCIe shared between slices
  - CPU cores shared between lanes
  - cold start of each config
  - transport logging above `MIG_LOG_LEVEL=summary`
- **Contention between slices:** a probe measured each slice with a decode-like load on every other
  slice and saw factors of x1.00-1.03. The model therefore composes each slice alone.

## Probes

Run on the box, under the run condition, then exported:

| Script | Measures |
|---|---|
| `mig_pp/milp/measure_constants_cpu.py` | per-kernel launch time (also as the harness issues a stack of layers), host copies, gloo handshake / token round trip / barrier, token staging, step start |
| `mig_pp/milp/measure_constants_mig.py` | per MIG slice type: GEMM (decode, prefill, with bias), decode and prefill attention, KV append, small ops, device copies, D2H / H2D, all timed eagerly as the harness launches them; the kernel-boundary gap; one validation layer per model (a check only) |
| `mig_pp/milp/measure_common.py` | the shared probe code |
| `mig_pp/milp/probe_constants.py` | on the Mac: an exported probe folder -> `probe_sets/<box>.json` |

To probe a new box:
1. Run `measure_constants_cpu.py` (pinned to the GPU's NUMA CPUs) and `measure_constants_mig.py`.
   Each script's docstring gives the command.
2. Export the folder to the Mac.
3. Add it to `probe_constants.py`'s CONFIG and run it.
4. Name the set in an ILP config: `dict(hardware_constants.CONSTANTS["<box>"], gap_mode="live")`.

### The gate, and what shaped the probes

**Gate.** Before a probe set is used, one decoder layer's GPU time composed from the primitives must be
within 5% of the probe's measured validation layer at every point. The measured layer is a check only,
never an input; a miss is fixed in the op list or the probe. Result on `mig5`:
- Vicuna-7B: 36/36 points within 5% (median -1.0% to -1.4% per slice).
- Qwen2.5-7B: 35/36. The miss is the 20GB slice at decode mb 32, ctx 64, at -5.3%: Qwen's q/k/v
  projections have a bias, and cuBLAS then picks a different GEMM kernel.

The gate script (`check_layers.py`) is in the history.

**Method fixes found by the gate and by diagnosis.** Each one changed how a probe measures, never a number:

| Fix | Problem it solved |
|---|---|
| Steady-state, eager timing (one kernel at a time, profiler durations) instead of single cold calls or CUDA-graph replays | the boxes had disagreed 8-44% on primitives while their real layers agreed to 0-1% |
| Measured points used directly (GEMM by shape and rows; attention and KV append on the microbatch x context grid) | a fixed + size / rate line missed by up to 28% |
| Decode attention measured at 64k and 64k + 1 keys | one more key crosses a 64-key block |
| Small ops measured inside layer-order chains | — |
| Launch measured as `forward_through_layers` issues a stack of layers, back to back | — |
| **Kernel-boundary gap** (probe v7) | the harness's per-layer CUDA-event span includes the GPU's idle time between kernels, while a sum of profiler kernel durations leaves it out. The gap weighs most on the fastest slice, so leaving it out pushed layers onto rank 0 |
| Kernels per layer counted under `no_grad`, as every timed call runs (probe v7.1) | — |

With these fixes, 142 of 144 composed points came within 5%.

### Known open items

- **41st kernel.** At four (slice, mb) points on the SXM4 sets, a library heuristic adds one compute
  kernel per layer:
  - `flash_fwd_splitkv_kernel` + `flash_fwd_splitkv_combine_kernel` at mb 1 on the 40GB and 20GB slices
  - `cublasLt::splitKreduce_kernel` at 40GB mb 4 and 20GB mb 16

  The op list counts 40 and the probe divides the measured idle time by 41, so the gap term is about
  2.4% low at those points, and the extra kernel's own time is not modelled. `probe_constants.py`
  prints this as a WARNING per set. Fix for a later, disclosed version: count the extra kernel per
  (slice, mb) in `layer_ops`.
- **GEMMs with a bias** (Qwen2) compose about 5% low at large microbatches on the 20GB PCIe slice.
- **Qwen2.5-14B** is the model v1 misses most (`docs/results.md`). A variant, v1.2, fixed most of it
  (5 / 6 fresh pairs in the 2% group, worst 2.21%). It made two main changes together:
  - the queued kernel-boundary gap instead of the live one. The live gap contains part of the wait
    for launches, which the graph already charges.
  - the CPU launch time measured inside the running pipeline, on Vicuna-13B; Qwen2.5-14B's own value
    was a check only.

  It also carried the probe's gap fixes. On S1 the queued gap alone made Qwen2.5-14B worse, and a
  lower launch time helped with either gap. v1.2 is not used, because its launch constant comes from the workload (`docs/results.md`). The open fix is a
  probe that measures launch the way the pipeline issues it without running the benchmark, plus the
  queued gap.

## Memory model: the one fitted part

`memory_limits.MemoryModel` estimates each rank's peak memory as:

```
CTX + layers x W + KVF x layers x B x KVSEQ + ACT(mb)   (+ embed on rank 0, + lm_head on the last)
```

- **W (weights) and KV size** follow from the shapes. They match the measured layer profile in
  `mig_pp/profiles/poc_layer_memory.csv` exactly; a test checks this.
- **CTX = 250 MiB** (CUDA context and other per-process overhead) and **KVF = 1.10** (KV-cache slack)
  were **fitted to the ok/OOM outcome** of the 938 configs in `memory_calibration_vicuna_7b_9_28.csv`.
  That is an older Vicuna-7B sweep, separate from `oracle_v2/`. The model gets 933/938 right.

Where the model is used:
- the ILP's split space: `graph_placement.layer_bounds`, the most layers each slice may hold
- the neighbours that count for the local-optimum check in `results/score.py`

It never touches latency.

**Sensitivity** (2026-12-30, all 116 frozen pairs, CTX 0 / 250 / 500 MiB x KVF 1.00 / 1.10 / 1.20):
- Every v1 pick is unchanged except at KVF 1.20 with CTX 250 or 500. There, one pick (SXM4
  Vicuna-13B (64,32)) moves by one layer, because that slack rules out [27, 11, 1, 1], which ran
  without OOM.
- The local-optimum count (99/115 measured pairs) is unchanged under every combination.

**Clean replacement**, for when a box is available:
- **CTX** from a probe per slice: `torch.cuda.mem_get_info()` after CUDA initialization and one matmul.
- **KVF** from theory: during a KV append, `torch.cat` holds the old and the new tensor at once, plus
  the caching allocator's block rounding.
