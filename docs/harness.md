# The benchmark harness

One model is split across the MIG slices of one A100, one pipeline rank per slice, and run as
forward-only inference: one prefill step, then `max_new_tokens` decode steps. The harness measures the
end-to-end latency of every (split, batch, microbatch) configuration. That latency is the ground truth
the ILP's picks are scored against (`docs/results.md`).

## Layouts

| Card | MIG slices, ranks 0-3 |
|---|---|
| A100-PCIE-40GB | 3g.20gb, 2g.10gb, 1g.5gb, 1g.5gb |
| A100-SXM4-80GB | 3g.40gb, 2g.20gb, 1g.10gb, 1g.10gb |

The largest slice is always rank 0.

## How one configuration runs

`benchmark_pipeline_microbatching.py` starts one process per rank, each pinned to its MIG slice
(`CUDA_VISIBLE_DEVICES=MIG-<uuid>`).
- **Weights:** each rank loads only its own block of consecutive decoder layers. Rank 0 also loads the
  embedding; the last rank loads the final norm and the lm_head.
- **Batching:** the batch is cut into `batch / microbatch` microbatches, which flow through the ranks.
- **Process group:** gloo, with an 8-minute timeout. A configuration whose ranks are still alive after
  1200 s is logged as `hang`.

**Activations do not go through gloo.** `mig_transport_pipeline.py` patches `dist.isend` /
`dist.irecv` with a shared-memory transport:

| Step | Who | What happens |
|---|---|---|
| D2H | sender | copy the activation into a pinned host buffer on a side stream |
| Memcpy into SHM | sender | copy it into a `/dev/shm` slot |
| Handshake | sender | a small gloo message saying the slot is full |
| Copy out | receiver | copy SHM -> pinned, then H2D on its own stream |
| ACK | receiver | a gloo ACK that frees the slot |

The slot handles and the handshake / ACK protocol are in `async_handle_send.py` and
`async_handle_recv.py`. `dist.send` / `dist.recv` are left alone. The last rank sends `next_tokens`
back to rank 0 through `token_exchange.py`: gloo is CPU-only, so the GPU tensor is staged through a
pinned host buffer first.

**Each rank publishes one behind.** It hands microbatch k-1 downstream only after microbatch k has
arrived from upstream, and receives are posted during `flush()`. This is what lets the stages overlap.
The ILP models exactly this program order (`docs/ilp.md`).

### Correctness notes (each was a real bug or a near miss)

- **Receive buffers are not zeroed, on purpose.** The transport overwrites the whole buffer, and the
  only reader runs after `handle.wait()`. A `zero_()` on the default stream would also race with the
  H2D on the receive stream. `probe_recv_buf_race.py` measured this: unreachable at this workload's
  queue depths, but a real hazard. If decode steps are ever allowed to overlap over the same buffers,
  add a readiness event per receive.
- **The final norm** is matched with `key.endswith("model.norm.weight")` (`helpers.py`). An earlier
  `"norm.weight" in key` also matched every decoder layer's layernorms.
- **`dist.send` is synchronous.** The ACK fix (receives posted during `flush()`, ACKs drained
  asynchronously) is what made stages overlap. Before it, receivers blocked until the sender had
  finished all its microbatches.
- **nsys timelines are not timing.** Tracing slows kernel launching, which delays the publish-one-behind
  handoff and makes ranks look serialized. For timing between ranks, use the transport log's
  timestamps.

## Running a sweep

Everything except the planner's own tests runs on the GPU box.

1. **MIG slices.**
   - **Scope warning.** `setup_mig_flexible.sh` and `kill_mig.sh` run `nvidia-smi mig -dci` and `-dgi`
     **without a GPU index**. That destroys the MIG instances on **every GPU** of the machine, including
     any another user or lane is using.
   - **Card limit.** `setup_mig_flexible.sh` offers only the A100-40GB profiles (1g.5gb to 7g.40gb).
   - **Use the scripts only** on a single-GPU A100-40GB box that nothing else is using.
   - **Otherwise**, create the slices per GPU by hand, for example on an A100-SXM4-80GB:
     ```bash
     sudo nvidia-smi -i <gpu> -mig 1                                   # once; may need a GPU reset
     sudo nvidia-smi mig -i <gpu> -lgip                                # check the profile names on this card
     sudo nvidia-smi mig -i <gpu> -cgi 3g.40gb,2g.20gb,1g.10gb,1g.10gb -C
     nvidia-smi -L                                                     # the MIG UUIDs for `discover`
     ```
     Tear down one GPU with `sudo nvidia-smi mig -i <gpu> -dci` and then `-dgi`. These commands are
     written from the nvidia-smi documentation and were not run as written for this repo; check
     `-lgip` on the box first.
2. **Models.** Set `MODEL_ROOT` in `parallel_config.py`, then run `python3 download_models.py`
   (`--check` checks access, sizes and disk space only).
3. **Config.**
   - Run `./run_parallel.sh discover`, paste its `GPUS` block into `parallel_config.py`, and set each
     lane's models.
   - Layer caps per layout and model are in `layer_limits.py`. Which splits fit in memory comes from
     `memory_limits.py`.
4. **Run condition**, set by hand before every run:
   ```bash
   # PCIe box: performance governor (the SXM4 box has no OS governor; its firmware manages the CPU clock)
   echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
   # every GPU: persistence mode on, SM clock locked at its maximum (1410 MHz on these cards)
   sudo nvidia-smi -i <gpu> -pm 1
   sudo nvidia-smi -i <gpu> -lgc <max>,<max>   # <max> from: nvidia-smi --query-gpu=clocks.max.sm --format=csv
   export OMP_NUM_THREADS=1
   ```
   Afterwards, reset with `sudo nvidia-smi -i <gpu> -rgc` and `-pm 0`, and restore the governor.
   `bash collect_sysinfo.sh` records the machine's hardware, driver and OS details for the paper. It is
   read-only.
5. **Check, smoke, start.**
   - `./run_parallel.sh check` validates the config and shows each job's sweep size.
   - `./run_parallel.sh smoke` runs one tiny config per job and gives a PASS / FAIL verdict.
   - `./run_parallel.sh start --detach` runs the full sweep: one lane per GPU, lanes side by side, and
     a lane's models one after another.
   - `status` shows progress. `stop` only aborts early; a finished run exits by itself.
   - `--resume RUN_DIR` skips jobs that are already ok.
6. **Export** the run directory (`runs/<run_id>/`) to the Mac.

Each job is planned by `parallel_plan.py`. A job gets its own directory, port, `/dev/shm` prefix and
`job.json`, which the benchmark reads through `MIG_EXP_CONFIG`. A lane is pinned to its GPU's NUMA CPUs.

### Outputs per job

| File | Content |
|---|---|
| `mig_benchmark_results.csv` | one row per configuration: split, batch, microbatch, `total_latency_ms`, status (`ok`, `OOM_rank<r>`, `hang`), per-rank peak and average memory, per-rank prefill time |
| `mig_step_latencies.csv` | per decode step, per rank |
| `mig_memory_trace.csv` | memory samples (`RUNNER.mem_monitor="nvml"`, per MIG UUID) |
| `logs/transport_<stamp>.log` | transport log; level set by `MIG_LOG_LEVEL` |

**Memory monitor.** Use `mem_monitor="nvml"`. `dcgm_mem_monitor.py` is legacy: it only sees GPU 0, is
not safe with parallel lanes, and mis-maps ranks.

**Transport log levels:**
- `MIG_LOG_LEVEL=summary` is the default in `parallel_config.py`: end-of-run summaries only (T22-T29).
- Unset gives per-microbatch INFO, several GB per sweep.
- `MIG_LOG_DEBUG=1` adds everything.

Useful tags:

| Tag | Meaning |
|---|---|
| `T05` | isend posted (D2H queued) |
| `T07` | flush: copy landed (block time = overlap metric) |
| `T11` | ACK received, slot freed |
| `T13` / `T15` | handshake received / H2D landed |
| `T23`-`T27` | end-of-run summaries (D2H, H2D, handshake, ACK, slot spins) |
| `T28` / `T29` | verdict: no async sends / overlap working |

### From runs to the oracle

1. `oracle_v2/build_oracle.py` reads the exported run folders and writes one CSV per model under
   `oracle_v2/intra_gpu/<card>/<layout>/<family>/<model>.csv`.
   - It keeps only the run condition used for the paper.
   - It adds the columns `box`, `gpu`, `run_id`, `stage` and `omp_threads`.
   - Each repeat of a split is its own row. Take the median of `total_latency_ms` over a split's `ok` rows.
2. `make_done.py` builds `done_configs.py` from result folders. With `RUNNER.skip_done=True`, the planner
   skips configurations already measured.

## Checks before trusting a new box or a harness change

| Script | Gate for |
|---|---|
| `test_transport_correctness.py` | the SHM transport: data integrity, handshake / ACK deadlock, slot exhaustion (seconds) |
| `probe_gloo_send.py` | `token_exchange`: the staged `next_tokens` exchange over gloo |
| `probe_recv_buf_race.py` | the receive-buffer and final-norm fixes |
| `tests/test_async_ack.py` | the ACK protocol (also runs on a CPU-only machine) |

Run the first three on the box. A probe or test whose cases all pass is required before changing the benchmark.

## Versions

- **The box runs torch 2.14.0+cu130.** `requirements.txt` pins `torch==2.13.0`; that pin is stale.
  Check the box's actual versions before reasoning from a pin.
- **transformers** 5.14.1.
- **PuLP:** only the ILP needs it, and only to solve. The frozen picks were reproduced with PuLP 2.9.0
  (`results/freeze.py`); `requirements.txt` pins that version.
