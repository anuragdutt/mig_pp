# mig_pp: layer placement for pipeline-parallel LLM inference on MIG slices

A single A100 is split into unequal MIG slices (20/10/5/5 GB on A100-PCIE-40GB, 40/20/10/10 GB on
A100-SXM4-80GB). One model runs across them as a 4-stage pipeline. The question is how many decoder
layers each slice should hold.

An ILP answers it. The ILP models the harness's own per-step event graph, and every latency constant
comes from probes or theory, never from benchmark results. Measured against the best split found by
sweeping, the frozen ILP (v1) is within 5% at every one of the 98 pairs tested, with a median regret
of 0.00-0.73% depending on the set. Its median is far below even, GPC- and memory-proportional splits,
and below a GPipe-objective ILP that uses the same inputs.

## Docs

| Doc | What it covers |
|---|---|
| [docs/harness.md](docs/harness.md) | the benchmark: transport, running a sweep on the box, run condition, outputs, building the oracle |
| [docs/ilp.md](docs/ilp.md) | the ILP, its probes and probe sets, assumptions, open items, the memory model's fitted constants |
| [docs/results.md](docs/results.md) | the tests, their pre-registrations, the headline regret distributions, caveats |
| [results/README.md](results/README.md) | how the paper's numbers are produced from `oracle_v2/` |

## Reproduce the paper's numbers (no GPU needed)

```bash
python3 results/score.py                                  # every regret table from oracle_v2/; standard library only
python3 -m venv .venv && .venv/bin/pip install PuLP==2.9.0
.venv/bin/python results/freeze.py                        # the ILPs reproduce every frozen pick
.venv/bin/python -m unittest discover -s tests -p 'test_results.py'   # both, against the published numbers
```

- **Use PuLP 2.9.0.** The frozen picks were verified with it.
- **The full test suite** (`-p 'test_*.py'`) also needs torch; a CPU build is enough.
  `tests/test_async_ack.py` imports it unconditionally and errors without it. The tests that need
  transformers (`test_layer_ops_torch`, `test_model_family_torch`) skip without it. For those, install
  `transformers==5.14.1 safetensors==0.8.0`.
- **`requirements.txt` is not needed for this.** It is a pip freeze of the development environment (PuLP
  pinned to 2.9.0). Its `torch==2.13.0` pin is stale; the box ran 2.14.0+cu130.

## Repo map

| Path | Role |
|---|---|
| `benchmark_pipeline_microbatching.py` | the benchmark: one process per rank on its MIG slice, gloo |
| `mig_transport_pipeline.py`, `async_handle_send.py`, `async_handle_recv.py` | shared-memory activation transport under `dist.isend` / `dist.irecv` |
| `token_exchange.py`, `helpers.py`, `model_family.py` | `next_tokens` over gloo; weight loading; model families (llama, mistral, qwen2) |
| `run_parallel.sh`, `parallel_plan.py`, `parallel_config.py`, `experiment_config.py` | sweep runner: one lane per GPU; the planner; the config you edit; the per-job schema |
| `layer_limits.py`, `memory_limits.py`, `memory_calibration_vicuna_7b_9_28.csv` | layer caps per layout; per-rank memory model and its calibration data |
| `nvml_mem_monitor.py` (`dcgm_mem_monitor.py` is legacy) | memory sampling per MIG slice |
| `download_models.py`, `setup_mig_flexible.sh`, `kill_mig.sh`, `collect_sysinfo.sh` | box setup |
| `done_configs.py`, `make_done.py` | configurations already measured, to skip |
| `test_transport_correctness.py`, `probe_gloo_send.py`, `probe_recv_buf_race.py` | harness gates, run on the box |
| `mig_pp/milp/` | the ILP (`graph_placement.py`), the GPipe baseline, op lists (`layer_ops.py`), probes, probe sets |
| `mig_pp/profiles/`, `mig_pp/profiling/` | measured per-layer memory of Vicuna-7B (checks the memory model's weight and KV sizes) |
| `oracle_v2/` | the measurements: one CSV per model, built by `build_oracle.py` |
| `results/` | frozen picks, the freeze check and the scorer |
| `tests/` | unit and end-to-end tests that run without a GPU |

## Caveats to know first

- **The memory model has two fitted constants.** They are context overhead 250 MiB and KV slack 1.10,
  fitted to the ok/OOM outcome of a separate sweep. They bound the ILP's split space. They are the
  only ILP constants fitted to end-to-end benchmark outcomes, and they never saw latency. The picks
  are insensitive to them over a wide range (`docs/ilp.md`).
- **Qwen2.5-14B** is the one model where v1 is systematically off: worst 4.91% regret, median
  2.8-3.4% (`docs/results.md`).
- **v1 failed both sealed fresh-pair criteria** (pre-registered 2026-12-13, before any fresh-pair data):

  | Criterion | Required | v1 |
  |---|---|---|
  | Overall: picks in the 2% group | >= 19 / 24 | 20 / 24 (met) |
  | Overall: median regret | <= 1% | 0.00% (met) |
  | Overall: worst regret | <= 3% | **4.30% (failed)** |
  | Qwen2.5-14B: picks in the 2% group | >= 4 / 6 | **2 / 6 (failed)** |
  | Qwen2.5-14B: worst regret | <= 3% | **4.30% (failed)** |

  The headline is reported as full regret distributions, by the advisor's decision of 2026-12-28.
  `docs/results.md` explains why, including the rejected variant that passed.
- **History.** Earlier ILP versions, run drivers and the full scoring record are in git: tag
  `paper-v1-frozen` and commit `1a2d0d3`.
