# mig_pp — working notes

Pipeline-parallel inference benchmark: one model split across the MIG slices of one GPU, 4 ranks
(A100-PCIE-40GB: 20/10/5/5; A100-SXM4-80GB: 40/20/10/10), gloo process group, with a shared-memory
transport engine layered underneath `dist.isend`/`dist.irecv`. (The very first box, an
A100-SXM4-40GB with 3 slices, is noted below.)

## Ground rules

**The GPU box is remote and Claude cannot reach it.** No SSH, no execution, no
reading its files. Write code locally; the user copies it over, runs it, and pastes
back logs. Never offer to run anything on the box, never ask "should I run it or
will you" — the user runs it, always.

Corollary: make anything the user runs self-contained and one-shot. Every round trip
costs a copy-paste, so front-load diagnostics and make one run answer as many
questions as possible.

**Local torch is CPU-only and partial.** `.venv` has torch 2.14.0 (CPU build) but
no transformers/numpy/datasets/pandas; system `python3` has none of them. The
torch-free suites run on the Mac (see the parallel-runner section). For torch-level
checks, install the pinned transformers into the scratchpad, not the venv:
`.venv/bin/python -m pip install --target <scratch>/pylib transformers==5.14.1
safetensors==0.8.0 numpy tqdm`, then `PYTHONPATH=<scratch>/pylib` (in zsh write
`${LIB}:tests`, not `$LIB:tests` — `:t` is a zsh modifier). Anything needing
CUDA, MIG or gloo across slices still only runs on the box.

**Permission gate on benchmark edits.** A probe or test whose cases all pass is
required *before* modifying benchmark files. This was set after Claude patched
`benchmark_pipeline_microbatching.py` unasked; the patch was reverted and rebuilt
behind a gate.

**Staging/overhead measurements go to the logger only, never the results CSV.**
They are harness overhead, not a property of the configuration being swept.

**Stay on harness and experiment setup.** The user builds the predictive model. No
equation modelling unless explicitly asked.

**Never read the `oracle/` directory's data (user, 2026-11-28).** It comes from the old
harness, before the async ACK fix (`912e999`, 2026-09-24): receivers blocked until the
sender finished all its microbatches, so stages did not overlap. Its best splits (e.g.
Mistral-24B [30, 9, 1, 0] at every pair) say nothing about the current harness. Use
`oracle_v2/` (updated harness) and the current runs only.

## GPU form factor by setup

| Setup | Cards | Form factor |
|---|---|---|
| One-GPU 80GB sweeps (`cc@mig`) | 4 x A100-SXM4-80GB | SXM4 |
| Cross-node 40GB runs (`mig1` / `mig2`, one GPU per node at different IPs; branch `test/intra-gpu-setup-2-A100-40gb`) | 2 x A100-PCIE-40GB | PCIe |

**All 80GB runs were on SXM4 cards. All cross-node A100 40GB runs were on PCIe cards.**

Source for PCIe: the device names printed by the measurement runs in that branch's
`measurements.md`, and its `two_node_config.py`.

**A100-SXM4-40GB (named at the top of this file) was the early single-GPU development
box**, used for the first runs after the refactor (3-slice 20/10/10, e.g. the 12-config
sweep of 9/24). The 9/28 Vicuna-7B 40GB sweep (938 configs) also ran on this box. That
data can be ignored for now; this note stays so the card is on record.

## Current state and history

- **Current state: `current.md`, section "NOW".** Plan: `new-plan.md`. Boxes and exports: `setup.md`.
  Run conditions and their justification: `justification.md`. Scoring rules and pre-registrations:
  `mig_pp/milp/SCORING.md`. Probes: `mig_pp/milp/PROBES.md`. Results: `learnings.md`, `problems.md`.
- **Run condition (hard rule, 2026-11-26):** every run is `performance` governor + GPU clock locked +
  `OMP_NUM_THREADS=1`. A `schedutil` or default-thread run only with the user's explicit OK after a
  written justification. Details: `mig_pp/milp/SCORING.md`, "Which condition counts".
- **Working rules (2026-11-26):** plan every run, command and code change with the user and get an
  explicit OK first; one command per run, no chains or waiters unless the user asks; run scripts
  never export (export is a separate manual command); lease times are exact.
- Older state notes (2026-09-24 to 10-09: the gloo and ACK fixes, the parallel runner, the 80GB
  sweeps, the first MILP rewrite) and the old open items: `docs/archive/claude-history.md`.
- Old planning and investigation notes: `docs/archive/`.

## Things that cost time before

**nsys timelines show which kernels run and in what order, not timing between ranks.** Use raw
transport logs (T05/T13/T15 timestamps) and events data (`trace_bench.py` per-layer times) for that.
Evidence, 2026-11-12, single-node 40GB (32, 16), split [19, 9, 3, 1]: under nsys rank 0's microbatch
took ~37.8 ms vs ~23 ms untraced (other ranks barely changed), steps took ~158 ms vs ~111 ms, and the
4 ranks looked fully serialized; the raw-log run shows ~11 ms of real overlap between rank 0 and
rank 1. Tracing slows kernel launching, which delays the publish-one-behind handoff. Inferred from
comparing runs, not an A/B in one run.

**The box runs torch 2.14.0+cu130, not the `torch==2.13.0` pinned in
`requirements.txt:280`.** Reasoning from the stale pin produced a confidently wrong
conclusion: adversarial refuter agents claimed `ProcessGroupGloo` stages CUDA tensors
through pinned host buffers and voted the correct gloo diagnosis down 2/2. Claude
retracted a right answer because of it. The probe then proved the original diagnosis.
**Measurement beat both Claude's reasoning and the refuters'.** Check the box's actual
versions before reasoning from any pin.

**Probe ordering matters.** The first probe put the CUDA send second; its EFAULT tore
down the process group, so every later experiment reported "pre-barrier failed"
without executing — including the fix candidate, which therefore went untested. Put
fix candidates first and known-poisoners last, and say so in a comment.

**`dist.send` is synchronous.** Claude claimed the ACK send was "already async in the
direction that matters" — wrong, and it was the load-bearing argument. Also conflated
rank 0's ACK *receive* time (`[T11]`, 0.13ms) with rank 1's ACK *send* block, which
are different ranks and different directions.

**Recv buffers are not zeroed, and that is deliberate.** `prefill_recv_bufs` /
`decode_recv_bufs` are allocated with `torch.empty`, and the per-step
`buf.zero_()` loop over `decode_recv_bufs` was removed. Do not add either back.

Two independent reasons:

1. *Dead work.* The transport overwrites the whole buffer
   (`mig_transport_pipeline.py:575`, `tensor.copy_(staging.view(tensor.shape))`)
   and the only reader is after `handle.wait()`, so initial contents are never
   observed. `prefill_recv_bufs` never had the zeroing loop and has always run
   fine — same transport, same buffers, so the decode-side loop was provably
   doing nothing.
2. *Cross-stream write.* `zero_()` runs on the default stream; the transport's
   H2D runs on `recv_stream`, with no dependency between them. Independent
   streams are unordered, so a late zeroing could in principle land on top of a
   received activation. Silent: same kernels, same shapes, same timing — only
   the values would be wrong.

A code review flagged (2) as a live P1 bug and proposed per-receive readiness
events. `probe_recv_buf_race.py` measured it on the box instead:

| Case | Result | Reading |
|---|---|---|
| P6 | 64/64 zero event complete at H2D queue time | **Race unreachable at this workload's queue depths** |
| P7 | 16384/16384 elements clobbered under a deliberate flood | Hazard is genuine on this GPU, just never reached |

So the review was right that the dependency is missing and wrong that it was
firing; Claude was right that it was unreachable and wrong about why (it argued
the H2D would "queue behind" default-stream work — separate streams do not queue
behind each other). **Measurement beat both sides' reasoning, again.** Removal
was kept as cleanup, not as a correctness fix, and the sweep latencies from
before the change are therefore still valid.

This only holds while decode steps do not overlap. If successive steps are ever
allowed to run concurrently over the same buffers, the hazard becomes reachable
and the readiness event the review proposed is the right fix.

**`load_specific_weights` matched the final norm with `"norm.weight" in key`**,
which also matches `input_layernorm.weight` and `post_attention_layernorm.weight`.
On the last rank every decoder layernorm was copied into the final norm and then
`continue`d past the layer loader, so the per-layer norms were never loaded at
all. Fixed to `key.endswith("model.norm.weight")` (`helpers.py:81`). Output
fidelity only — shapes and kernels are unchanged, so it does not move latency.

**This is forward-only inference.** No backward pass. "1F1B" is the wrong vocabulary.

**`run_command` on Autoresearch uses `sh`, not `bash`** — redirections like `&>` fail
with `Syntax error: redirection unexpected`. Write a script file, then `bash file.sh`.

**`file_ticket` refs** only accept node/command/job/endpoint. A mission name in `refs`
is rejected as `bad ref`; put it in the body.

## Log tags

Transport logs are dense. Grep by tag rather than pasting whole files:

| Tag | Meaning |
|---|---|
| `T05` | isend posted |
| `T11` | ACK received, slot freed — remaining wait at drain, *not* downstream compute |
| `T14` | H2D queued |
| `T15` | H2D landed |
| `T16` | ACK sent |
| `T23`–`T27` | end-of-run summaries (D2H, H2D, handshake, ACK, slot spins) |
| `T28`/`T29` | verdict: no async sends / overlap working |

```bash
grep -E '\[T05\]|\[T11\]|\[T15\]|\[T16\]' transport-*.log | head -100
```

Note `T26`'s wording changed with the ACK fix: it used to be described as downstream
compute, which is no longer true now that receives are posted during `flush()`.

## Layout

| File | Role |
|---|---|
| `benchmark_pipeline_microbatching.py` | the sweep; gloo backend, 8-min timeout |
| `mig_transport_pipeline.py` | SHM engine; patches isend/irecv, leaves send/recv alone |
| `async_handle_send.py` / `async_handle_recv.py` | slot handles, handshake and ACK protocol |
| `token_exchange.py` | pinned CPU staging for `next_tokens` over gloo |
| `probe_gloo_send.py` | acceptance gate for the gloo fix (T1–T7) |
| `probe_recv_buf_race.py` | gate for the recv-buffer + norm fixes (P1–P7) |
| `tests/test_async_ack.py` | acceptance gate for the ACK fix — never run |
| `dcgm_mem_monitor.py` | DCGM memory sampling; GPU 0 only, not parallel-safe, mis-maps ranks (open item 5) |
| `nvml_mem_monitor.py` | same interface via NVML by MIG UUID; parallel-safe, no sudo |
| `run_parallel.sh` | bash manager: `discover check smoke start status stop` (+ `--detach`, `--resume`); `stop` only aborts early; one session per lane |
| `parallel_plan.py` | torch-free planner: validation, run dirs, report, smoke verdict |
| `parallel_config.py` | which models on which GPU (+ per-model batch overrides); the file you edit |
| `layer_limits.py` | per-layout, per-model layer caps (dictionary) + head-only-last-rank set |
| `memory_limits.py` | theoretical per-slice capacity per model/batch; `--validate` against a results CSV |
| `download_models.py` | fetches every MODELS entry into its configured path (`--check` = access/sizes/disk only) |
| `experiment_config.py` | job.json schema + the split enumeration (torch-free) |
| `model_family.py` | model_type -> classes, model path / weight-file discovery (torch-free at import) |
| `tests/test_run_parallel.py` | end-to-end: real planner + manager + stub benchmark on a fake 8-GPU box |
| `tests/test_model_family_torch.py` | loader + stage maths vs HF for llama/mistral/qwen2 (skips without transformers) |
| `mig_pp/milp/pulp_layer_placement.py` | MILP layer placement: per-step longest-path graph of the harness, memory-bound split space, `predict_ms`; plain functions, CONFIG in `main()`; PuLP only to solve |
| `mig_pp/milp/measure_constants.py` | probes for the MILP's empirical constants (`--mode full` / `--mode slice`, `--json`); copy the numbers into `DEFAULT_CONSTANTS` |
| `mig_pp/milp/validate.py` / `compare.py` | model vs a results CSV (Q1 accuracy, Q2 split choice per pair), hardcoded CONFIG; the user runs these |
| `tests/test_pulp_layer_placement.py` | graph vs closed forms and a program-order simulator, MILP vs brute force, bytes vs measure_constants |
