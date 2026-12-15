# Setup: reaching the boxes and exporting runs

## Hosts

The Mac cannot reach the GPU boxes directly. Go through `etracker2` (in the Mac's `~/.ssh/config`).

**Current rule (user, 2026-11-26):** the hop is always `etracker2` (fixed IP), and the current box is always
`chameleon-tacc1` in etracker2's `~/.ssh/config`. A new lease only changes that entry's `HostName` IP.

| Box | Alias on etracker2 | User / home | Repo |
|---|---|---|---|
| mig1 | `chameleon-tacc1` | `cc`, `/home/cc` | `~/mig_pp` |
| mig2 | `chameleon-tacc2` | `cc`, `/home/cc` | `~/mig_pp` |

### mig3: the one PCIe box from 2026-11-24 (P1 onward)

New machine (user, 2026-11-24). Called **mig3** in notes and exports, to keep its data apart from
mig1/mig2. `nvidia-smi` on 2026-11-24 04:14 (box clock):

| Item | Value |
|---|---|
| Hostname | `mig` (same name as the 80GB box `cc@mig`) |
| GPU | 1 x NVIDIA A100-PCIE-40GB, 40960 MiB, 250 W cap, UUID `GPU-c67a5fea-76ac-621c-6dd3-a5c9af607896` |
| Bus-Id | 00000000:97:00.0 |
| Driver / CUDA | 560.35.05 / 12.6 |
| At first look | MIG disabled, persistence off, ECC 0, 26 C, P0 32 W idle, no processes |
| MIG 20/10/5/5, created 2026-11-24 | 3g.20gb `MIG-6dd23494-...`, 2g.10gb `MIG-160ce58f-...`, 1g.5gb `MIG-029d8a35-...`, 1g.5gb `MIG-0fc29125-...` |
| CPU (2026-11-24) | AMD EPYC 7763, 2 sockets x 64 cores, 2 threads per core (256 CPUs) |
| NUMA | node0 CPUs 0-63,128-191; node1 CPUs 64-127,192-255; GPU on node 1 (local CPUs 64-127,192-255) |
| cpufreq | `acpi-cpufreq`, governor `schedutil`; `sudo -n` works |
| Not yet checked | boost on/off, torch / transformers versions (mig1/mig2: torch 2.14.1+cu126, transformers 5.18.0) |

- **Open:** its 4 MIG UUIDs are identical to `GPUS_40GB["mig2"]` (and mig2's run-10 `job.json`).
  mig1 and mig2 had different UUIDs with the same layout, so UUIDs depend on the card: this may be
  mig2's old card in a new lease. Not confirmed (mig2's GPU UUID and Bus-Id were never recorded).
  CPU, NUMA layout, GPU NUMA node, cpufreq driver and governor all match mig1/mig2 (2026-11-24).
  Until a drift comparison says otherwise, treat mig3 as a separate box.
- **Running scripts:** `INV_HOST=mig3` (its own `GPUS_40GB["mig3"]` entry; `clock_study.sh` accepts
  mig3). Logs, manifests and exports all say mig3.

mig3 was reached from etracker2 as `chameleon-tacc1` (P1, 2026-11-24/25).

### mig4: the P2 box from 2026-11-25

P2 lease (Wed 11/25 2:30 am - Thu 11/26 8:30 am), box handed over ~3 pm Wed. Called **mig4** (user,
2026-11-25) so P2's data stays apart from mig3's. `nvidia-smi` on 2026-11-25 20:09 (box clock):

| Item | Value |
|---|---|
| Hostname | `mig` (again) |
| GPU | 1 x NVIDIA A100-PCIE-40GB, 40960 MiB, 250 W cap, UUID `GPU-a5f865ba-aaba-0605-47f5-d6bddfe1453a` (not mig3's card) |
| Bus-Id | 00000000:97:00.0 (same as mig3) |
| Driver / CUDA | 560.35.05 / 12.6 (same as mig3) |
| At first look | MIG mode **enabled**, no MIG devices yet; persistence off, ECC 0, 28 C, P0 34 W idle, no processes |
| MIG 20/10/5/5, created 2026-11-25 (`sudo nvidia-smi mig -cgi 9,14,19,19 -C`) | 3g.20gb `MIG-2c8eaa9b-...`, 2g.10gb `MIG-67acbdb3-...`, 1g.5gb `MIG-9bd950cf-...`, 1g.5gb `MIG-39e3f166-...` (in `GPUS_40GB["mig4"]`) |
| CPU / NUMA / cpufreq | AMD EPYC 7763, 2 sockets; node0 0-63,128-191, node1 64-127,192-255; GPU on node 1; `acpi-cpufreq`, `schedutil`, boost 1; `sudo -n` works (all as mig3) |
| Alias on etracker2 | TBD |

- Same card type, driver, Bus-Id, hostname, CPU and cpufreq as mig3, but a **different card** (GPU
  UUID, MIG UUIDs). Treat as its own box until the drift oracle (`p2.sh` step 1) is compared with mig3's run 17.
- **Running scripts:** `INV_HOST=mig4` (needs its `GPUS_40GB["mig4"]` entry; `clock_study.sh`
  accepts mig4).

### mig5: the P3 box from 2026-11-26

P3 lease (Thu 11/26 9:15 am - Thu 12/3). Called **mig5** (user, 2026-11-26). `nvidia-smi` on
2026-11-26 15:31 (box clock):

| Item | Value |
|---|---|
| Hostname | `mig` (again) |
| GPU | 1 x NVIDIA A100-PCIE-40GB, 40960 MiB, 250 W cap, UUID `GPU-c67a5fea-76ac-621c-6dd3-a5c9af607896` (**the same card as mig3**) |
| Bus-Id | 00000000:97:00.0 (same as mig3, mig4) |
| Driver / CUDA | 560.35.05 / 12.6 |
| At first look | **MIG mode Disabled**; persistence off, ECC 0, 27 C, P0 32 W idle, no processes |
| MIG 20/10/5/5, created 2026-11-26 (`sudo nvidia-smi mig -cgi 9,14,19,19 -C`) | 3g.20gb `MIG-6dd23494-...`, 2g.10gb `MIG-160ce58f-...`, 1g.5gb `MIG-029d8a35-...`, 1g.5gb `MIG-0fc29125-...` (= mig3's; in `GPUS_40GB["mig5"]`) |
| CPU / NUMA / cpufreq | AMD EPYC 7763, 2 sockets; node0 0-63,128-191, node1 64-127,192-255; `acpi-cpufreq`, `schedutil`; `sudo -n` works (all as mig3/mig4) |
| Alias on etracker2 | `chameleon-tacc1` (user `cc`, `/home/cc`) |

- Same GPU UUID as mig3 (P1, run 17): the same physical card in a new lease. Kept as mig5 so P3's
  runs are labelled by session; comparisons with run 17 (mig3) are same-card.
- **Running scripts:** `INV_HOST=mig5` (needs its `GPUS_40GB["mig5"]` entry; `clock_study.sh` checks it).

### mig-s-1: the S1 box (4 x A100-SXM4-80GB, from 2026-11-29)

Called **mig-s-1** (user, 2026-11-29). Reached as `ssh a100` from etracker2 (user `cc`, `/home/cc`).
Box clock is UTC. Chameleon lease `7fff7934-ed0b-43ef-a79f-6fc8405b9413` (UTC): 2026-11-29T07:50 ->
2026-11-30T19:45, i.e. **Sun 11/29 2:50 am -> Mon 11/30 2:45 pm EST** (exact; the calendar said
2:45 am - 2:30 pm). Runs stop by Mon 11/30 2:00 pm EST (`--stop-at '2026-11-30 14:00'`).

First look, Sun 11/29 08:32 UTC:

| Item | Value |
|---|---|
| Hostname | `mig` (again) |
| GPUs | 4 x NVIDIA A100-SXM4-80GB, 500 W cap, max SM 1410 MHz, Bus-Id 01 / 41 / 81 / C1:00.0 |
| GPU UUIDs | 0 `GPU-0e5e4e47-9ac7-594c-1db8-f90103b256cd`, 1 `GPU-c3a832ea-443a-c78a-eb72-e2be2520b5e5`, 2 `GPU-7d4392e5-96fd-7c8d-5dd4-113663cc7278`, 3 `GPU-fe44d319-939f-d747-de55-6802405cad8d` |
| Driver / CUDA | 560.35.05 / 12.6 (torch must be the cu126 build) |
| At first look | MIG **Disabled** on all 4, persistence off, no processes |
| CPU | 2 x AMD EPYC 7763 (256 CPUs), **8 NUMA nodes**, 501 GB RAM, 1.6 TB free on / |
| cpufreq | **none**: `/sys/devices/system/cpu/cpu0/cpufreq/` does not exist (no driver, no governor) |
| Software | `sudo -n` works; python 3.10.12 without torch; no `~/mig_pp`, no `~/models`, no HF token; pgrep, taskset, tmux, curl present |
| MIG 40/20/10/10, created Sun 11/29 (`sudo nvidia-smi mig -i $g -cgi 9,14,19,19 -C` per GPU, after a reboot to apply MIG mode) | GPU 0: 3g.40gb `MIG-0cfc69bb-d780-5095-9656-be2b83fb379d`, 2g.20gb `MIG-f6677aed-01af-56f3-83f3-91e511d24e6c`, 1g.10gb `MIG-4035a060-869a-58e6-9794-21dcff020348` / `MIG-b2e8e895-ae5f-5e49-863d-35b4ad3bc0d5`; GPU 1: `MIG-3300dd9c-59a5-5978-866a-9a4b62713e56`, `MIG-0c88400e-21c0-5b39-a698-dd1230d974b7`, `MIG-18295ce0-0f18-520b-9ae0-1ff8980abd2c` / `MIG-b42afb91-2f72-526f-b908-b4f956ecc0e8`; GPU 2: `MIG-a1190fb5-b8a0-57aa-9ad0-58dd183cae3b`, `MIG-4b6fbb23-1c51-5293-b9b4-fd4964e7cded`, `MIG-b9edd97b-d54e-56da-b43a-e252908cd96f` / `MIG-8daa456f-0b2e-5d62-9608-c3d51797a857`; GPU 3: `MIG-13c176dc-1fb4-5e69-af95-14744f1a6dc1`, `MIG-c325e781-a6cc-5d8e-bf85-074ad7ede982`, `MIG-b22269c6-b770-5ecd-86a5-25c3901391ac` / `MIG-7da53c6b-6132-5d50-a1e3-f2c991b4ffd0` |

- `s1_config.py` reads these UUIDs from `nvidia-smi -L` at every plan (and checks SXM4 + the four
  profiles), so nothing is pasted into code; this table is the record.
- S2 is the same machine (all 4 GPU UUIDs match, checked Mon 2026-12-14; next section).
- MIG 40/20/10/10 on each GPU; lanes and lists: `new-plan.md`, "S runs".

### mig-s-1 again: the S2 lease (from 2026-12-14)

Lease **Mon 12/14 2:55 pm -> Tue 12/15 2:30 pm EST**. First login about Mon 12/14 5:14 pm EST
(22:14 UTC box clock); the VPN was down before that.

First look, Mon 12/14 (before any setup):

| Item | Value |
|---|---|
| GPUs | 4 x A100-SXM4-80GB, **all 4 GPU UUIDs the same as S1**, same Bus-Ids, max SM 1410 MHz, 500 W cap |
| Driver / CUDA | 560.35.05 / 12.6 (same as S1) |
| At first look | MIG Disabled (current and pending) on all 4, persistence off, ECC 0, 23-25 C, P0 56-58 W idle, no processes |
| CPU | 2 x AMD EPYC 7763 (256 CPUs), 8 NUMA nodes of 32 CPUs (node0 0-15,128-143 ... node7 112-127,240-255) |
| cpufreq | none, as in S1: every `s_study.sh` command needs `S_NO_CPUFREQ_OK=1` |
| CPU clock under load | not recorded at first look (S1: ~3000 MHz busy, 2400 MHz idle) |
| RAM / disk / shm | 501 GB / 1.6 TB free on `/` / 251 GB |
| Software | kernel 5.15.0-204-generic, python 3.10.12, `sudo -n` works |
| State | fresh image: no `~/mig_pp`, no `~/models` |
| MIG 40/20/10/10, created Mon 12/14 after the reboot | all 16 MIG UUIDs the same as S1's, GPU by GPU and in the same order (table above) |

Setup steps (same recipe as S1; versions as in S1):

1. MIG mode, then a reboot to apply it: `sudo nvidia-smi -mig 1; sudo reboot`
2. Slices: `for g in 0 1 2 3; do sudo nvidia-smi mig -i $g -cgi 9,14,19,19 -C; done; nvidia-smi -L`
3. Clone branch `test/second-set-runs-DEBUG-ones` (commit `b265a13`) into `~/mig_pp`; venv `.venv` with
   `torch==2.14.1` from the cu126 index, then `transformers==5.18.0 safetensors==0.8.0 numpy==2.1.3
   pandas==2.3.3 tqdm datasets nvidia-ml-py protobuf`
4. `hf auth login`, then `python3 download_models.py --only vicuna_13b llama_13b qwen_14b mistral_24b`
5. `S_NO_CPUFREQ_OK=1 ./s_study.sh smoke`, then `S_NO_CPUFREQ_OK=1 ./s_study.sh probes`

Results on the Mac live in `~/Desktop/AP/logs/<box>_run<N>/`.

#### S2 runs (written Tue 2026-12-15, after the lease)

The box clock is **UTC** (`s_study.log` and `investigation_runs.txt` times; EST = UTC - 5). Times below are
EST. All stages main condition (GPU locked 1410 MHz, no cpufreq, `OMP_NUM_THREADS=1`, `S_NO_CPUFREQ_OK=1`).

| Stage | Module | Start -> end (EST) | Run dir / manifest | Outcome |
|---|---|---|---|---|
| `smoke` | `s1_stageA_split_order` | Mon 12/14 5:28 -> 5:31 pm | `runs/20261214_222902_smoke` | every job ok |
| `probes` | (probe stage) | Mon 5:34 -> 6:18 pm | `probes_s1_gpu{0..3}`, `probes_s1_launch`, `probes_s1_cpu` | ok |
| `launch` | `s2_launch_split_order` (5 splits) | Mon 6:30 -> 6:37 pm | `runs/20261214_233024` | 8 / 8 jobs ok |
| `fresh24` (run 1) | `s2_fresh24_split_order` (322 splits) | Mon 6:56 pm -> Tue 12:13 am | `runs/20261214_235615` | 23 / 23 jobs ok |
| `run2` (run 2) | `s2_run2_split_order` (1,315 splits, commit `46bd8f5`) | Tue 12:40 am -> `--stop-at` 2:15 pm | `runs/20261215_054054` | 96 ok, 4 cut by the stop, 21 not started (all `s1rep`); exit 130 is the stop |

Mac exports (`~/Desktop/AP/logs/`):

| Export | Holds |
|---|---|
| `s2_probe_gpu2` | GPU 2's probe set, copied early for the v1.1 / v1.2 work (`probes_s1_gpu2`, `picks.json`) |
| `s2_launch` | smoke, all 4 probe sets, the launch run, `picks.json` |
| `s2_fresh24` | run 1 (+ the earlier stages' manifest lines) |
| `s2_run2` | run 2: confirm, moves, s1gap, s1rep |

Lease ended Tue 12/15 2:30 pm EST; the box is gone. Scoring: `SCORING.md`, "Result (scored Tue 2026-12-15,
S2 run 1 + run 2)"; scripts `wip/score_s2.py`, `wip/verify_s2_review.py`.

## Export a run

Each `./investigate.sh` invocation adds a `# run <time> <args>` line to `investigation_runs.txt`,
followed by one `step dir` line per step. Runs 1-2 predate these markers, so the first block is
run 3 (see "Runs so far").

**1. On each box** (set `BOX=mig1` on mig1, `BOX=mig2` on mig2). Packs the last block as `run5`
and the one before as `run4`; NCU profiles (`investigation_ncu/`) go with run 4. Change the names
to match the run numbers.

```bash
BOX=mig1; cd ~/mig_pp; B=$(grep -c '^# run' investigation_runs.txt); dirs() { awk -v want="$1" '/^# run/{b++; next} b==want{print $2}' investigation_runs.txt; }; tar czf ~/${BOX}_run4.tgz investigation_runs.txt investigation_ncu $(dirs $((B-1))) && tar czf ~/${BOX}_run5.tgz investigation_runs.txt $(dirs $B) && ls -lh ~/${BOX}_run[45].tgz
```

Check which blocks those are first: `grep '^# run' ~/mig_pp/investigation_runs.txt | tail -3`.

**One run only** (the last block, as run `N`; also prints the governor, which should read
`schedutil` afterwards). On each box:

```bash
BOX=mig1; N=7; cd ~/mig_pp; grep '^# run' investigation_runs.txt | tail -2; cat /sys/devices/system/cpu/cpu64/cpufreq/scaling_governor; B=$(grep -c '^# run' investigation_runs.txt); tar czf ~/${BOX}_run${N}.tgz investigation_runs.txt $(awk -v want=$B '/^# run/{b++; next} b==want{print $2}' investigation_runs.txt) && ls -lh ~/${BOX}_run${N}.tgz
```

On the Mac:

```bash
N=7; ssh etracker2 "scp chameleon-tacc1:/home/cc/mig1_run$N.tgz chameleon-tacc2:/home/cc/mig2_run$N.tgz ~/" && scp etracker2:"~/mig[12]_run$N.tgz" ~/Desktop/AP/logs/ && cd ~/Desktop/AP/logs && for f in mig1_run$N mig2_run$N; do mkdir -p $f && tar xzf $f.tgz -C $f; done
```

**2. On the Mac:**

```bash
ssh etracker2 'scp chameleon-tacc1:/home/cc/mig1_run4.tgz chameleon-tacc1:/home/cc/mig1_run5.tgz chameleon-tacc2:/home/cc/mig2_run4.tgz chameleon-tacc2:/home/cc/mig2_run5.tgz ~/' && scp etracker2:'~/mig[12]_run[45].tgz' ~/Desktop/AP/logs/ && cd ~/Desktop/AP/logs && for f in mig1_run4 mig1_run5 mig2_run4 mig2_run5; do mkdir -p $f && tar xzf $f.tgz -C $f; done
```

Note: every tarball carries the box's full `investigation_runs.txt`, so a run's copy lists folders
from other runs too. When reading it on the Mac, keep only entries whose folder exists.

An aborted start still adds a `# run` line, with no step lines after it (e.g. three on mig1 before
run 8). The one-run export takes the last block, so make sure the real run was started last.

## Runs so far (single-node Vicuna-7B / Qwen2.5-7B, MIG 20/10/5/5, mig1 + mig2)

| Run | What | `investigate.sh` args | On the Mac (`~/Desktop/AP/logs/`) | Write-up |
|---|---|---|---|---|
| 1 | Per pair: oracle, events, timelines, raw logs (NCU failed on permissions) | - | not copied | `investigative_runs_results/11-12-1.md` |
| 2 | Same, NCU working | - | `mig{1,2}_run2` | `11-12-2.md` |
| 3 | Deep: events + raw-log runs over every candidate split, Vicuna and Qwen | `--runs deep,deep_qwen` | `mig{1,2}_run3` | `11-12-3.md`, `learnings.md` |
| 4 | Qwen NCU with output head | `--runs qwen_ncu` | `mig{1,2}_run4` (`investigation_ncu/`) | not analysed |
| 5 | Noise repeats: (8, 4) and (16, 8), twice per box, oracles only | `--runs pairs --pairs "8,4;16,8;8,4;16,8" --pair-steps ""` | `mig{1,2}_run5` | `problems.md` |
| 6 | Run 5 + events, `performance` CPU governor | `--runs pairs --pairs "8,4;16,8;8,4;16,8" --pair-steps events` | `mig{1,2}_run6` | `problems.md`, "Run 6"; `learnings.md` 13 |
| 7 | `performance` governor, the other 7 pairs (dropped, not run) | mig1 `--runs pairs --pairs "32,2;32,16;8,2" --pair-steps events`; mig2 the same with `--pairs "16,2;16,4;32,4;32,8"` | - | `problems.md`, "Run 7" |
| 8 | (32, 16) with one CPU thread per rank (`OMP_NUM_THREADS=1`), `schedutil` | `--runs pairs --pairs "32,16" --pair-steps events,raw` | `mig{1,2}_run8` | `problems.md`, "Run 8"; `learnings.md` 14 |
| 9 | (32, 16) twice per box, default threads, `schedutil` (oracle_v2's conditions), oracles only | `--runs pairs --pairs "32,16;32,16" --pair-steps ""` | `mig{1,2}_run9` | `problems.md`, "Runs 9-10" |
| 10 | Clean: `OMP_NUM_THREADS=1` + `performance`, all 9 pairs twice per box | `--runs pairs --pairs` (the 9 pairs, listed twice) `--pair-steps events`; same chained command as run 9 | `mig{1,2}_run10` | `problems.md`, "Runs 9-10"; `learnings.md` winners table, 1, 2, 7, 13, 14 |
| 11 | Default repeats of the 4-microbatch pairs, twice per box | `--runs pairs --pairs "8,2;16,4;32,8;8,2;16,4;32,8" --pair-steps events` | `mig{1,2}_run11` | `problems.md`, "Run 11"; `learnings.md` 15, 16 |
| 12 | Near-best splits, part 1 (2-4 microbatch pairs), default conditions | `--runs near --pairs "8,4;16,8;32,16;8,2;16,4;32,8"` | `mig{1,2}_run12` | `problems.md`, "Runs 12-14"; `learnings.md` winners table, 17 |
| 13 | Near-best splits, part 2 (8-16 microbatch pairs) | `--runs near --pairs "16,2;32,4;32,2"` | `mig{1,2}_run13` | same |
| 14 | Default repeats of (16,2), (32,4), (32,2), twice per box, oracles only (chained after 13) | `--runs pairs --pairs "16,2;32,4;32,2;16,2;32,4;32,2" --pair-steps ""` | `mig{1,2}_run14` | same; `learnings.md` 16 |
| 15 | Near-best repeats of (32,16), (16,8), (16,4) (chained after probe v4, 2026-11-15) | `--runs near --pairs "32,16;16,8;16,4"` | - | - |
| 16 | **Mistral-7B, sealed until the ILP is frozen:** near-best splits, all 9 pairs (chained after 15) | `INV_MODEL=mistral_7b ./investigate.sh --runs near --pairs "8,4;16,8;32,16;8,2;16,4;32,8;16,2;32,4;32,2"` | - | - |
| 17 | Max clock (advisor, 2026-11-16): default vs max (`performance` + GPU SM clock locked at max) in alternating blocks. Both boxes run the same schedule. Problem pairs (8,4), (16,8), (16,4), (8,2) (NEAR_BEST + BY_PAIR splits): blocks default, max, max, default, so 2 runs per condition per box, 4 in all. Stable pairs (32,16), (32,8), (16,2), (32,4), (32,2) (NEAR_BEST): once per box, at max | `./clock_study.sh` (not `investigate.sh`): one `# run` line, steps `clock_blkNN_<condition>_bB_mbM`; logs `clock_study.log`, `clock_gpu.csv`, `clock_cpu.txt` | - | - |

The 2026-11-15 chain, per box (`download_models.py --only mistral_7b` first; the Mistral step skips
itself without the weights):

```bash
cd ~/mig_pp && git pull && git log --oneline -1 && echo "governor $(cat /sys/devices/system/cpu/cpu64/cpufreq/scaling_governor), OMP='$OMP_NUM_THREADS'" && { python3 download_models.py --only mistral_7b ; python3 mig_pp/milp/measure_constants_mig.py | tee constants_mig_v4.log ; ./investigate.sh --runs near --pairs "32,16;16,8;16,4" ; if [ -f ~/models/Mistral-7B-Instruct-v0.3/config.json ]; then INV_MODEL=mistral_7b ./investigate.sh --runs near --pairs "8,4;16,8;32,16;8,2;16,4;32,8;16,2;32,4;32,2"; else echo "no Mistral-7B weights: Mistral run skipped"; fi ; }
```

> **Historical (run 17, 2026-11-16): do not run this command now.** Today a bare `./clock_study.sh`
> selects the default preset, Mistral Run B step 1 (9 pairs x 136 splits, ~37 h). Current runs use
> a named preset, one command started by hand, after checking `git log --oneline -1` on the box:
> `INV_HOST=mig5 ./clock_study.sh <preset> --dry-run`, then without `--dry-run` (presets and order:
> `TO-DO.md`, "Runbook").

Run 17, per box, in a new tmux window (~27 h; `./clock_study.sh --dry-run` prints the schedule only).
It clears inherited `INV_*`, `MIG_*` and thread settings (logged), and stops before touching anything if a
CPU is not on `schedutil`, `sudo -n` fails, a run is going, or the GPU or CPU clock log is not writing.
It stops mid-run if the GPU lock or reset fails, and exits 1 if any oracle failed. On exit or Ctrl-C it
puts back `schedutil` and resets the GPU clocks; if that fails it prints `RESTORE FAILED` with the
commands to run by hand, and exits 1:

```bash
cd ~/mig_pp && git pull && git log --oneline -1 && ./clock_study.sh
```

Started 2026-11-16 22:07 UTC on both boxes (commit bd39771); **lost**, the machines were taken down
before it finished. TODO: rerun. The GPU lock works under MIG (driver
560.35.05): SM clock 1410 MHz at idle while locked, 210 MHz after the reset. Persistence mode was off
on both boxes; the script turns it on for the run and back off at the end.

Status, any time, from another tmux window:

```bash
cd ~/mig_pp && tail -2 clock_study.log && tail -1 clock_gpu.csv && cat /sys/devices/system/cpu/cpu64/cpufreq/scaling_governor
```

Export run 17 (its oracles plus the three clock logs):

```bash
BOX=mig1; N=17; cd ~/mig_pp; grep '^# run' investigation_runs.txt | tail -2; cat /sys/devices/system/cpu/cpu64/cpufreq/scaling_governor; B=$(grep -c '^# run' investigation_runs.txt); tar czf ~/${BOX}_run${N}.tgz investigation_runs.txt clock_study.log clock_gpu.csv clock_cpu.txt $(awk -v want=$B '/^# run/{b++; next} b==want{print $2}' investigation_runs.txt) && ls -lh ~/${BOX}_run${N}.tgz
```

## Probe runs

Hardware probes for the ILP (`mig_pp/milp/PROBES.md`): not `investigate.sh` runs, so they add no
`# run` line. They need the GPU slices free (no run going). On each box, after `git pull`:

```bash
cd ~/mig_pp && git log --oneline -1 && U=$(nvidia-smi -L | grep -o 'MIG-[^)]*' | head -1)
CUDA_VISIBLE_DEVICES=$U taskset -c 64-127,192-255 python3 mig_pp/milp/probe_cpu_interactions.py | tee probe_cpu_interactions_v3.log ; CUDA_VISIBLE_DEVICES=$U taskset -c 64-127,192-255 python3 mig_pp/milp/measure_constants_cpu.py | tee constants_cpu_v3.log ; python3 mig_pp/milp/measure_constants_mig.py | tee constants_mig_v3.log
```

Export (set `BOX`, and the version `V` in both the log names above and here); it packs only when
all three logs end with `wrote ...`, since an unfinished probe leaves the previous run's `.json`:

```bash
BOX=mig1; V=v3; cd ~/mig_pp && n=0; for f in probe_cpu_interactions_$V.log constants_cpu_$V.log constants_mig_$V.log; do l=$(tail -1 $f); echo "$f: $l"; case "$l" in wrote*) n=$((n+1));; esac; done; if [ $n -eq 3 ]; then tar czf ~/${BOX}_probes_$V.tgz probe_cpu_interactions_$V.log constants_cpu_$V.log constants_mig_$V.log probe_cpu_interactions.json constants_cpu.json constants_mig.json && ls -lh ~/${BOX}_probes_$V.tgz; else echo "NOT ALL DONE: wait"; fi
```

On the Mac (the Mac's `scp` expands `[12]` on the remote side but not `{...}`):

```bash
V=v3; ssh etracker2 "scp chameleon-tacc1:/home/cc/mig1_probes_$V.tgz chameleon-tacc2:/home/cc/mig2_probes_$V.tgz ~/" && scp etracker2:"~/mig[12]_probes_$V.tgz" ~/Desktop/AP/logs/ && cd ~/Desktop/AP/logs && for f in mig1_probes_$V mig2_probes_$V; do mkdir -p $f && tar xzf $f.tgz -C $f; done
```

| Probe run | Commit | On the Mac | Write-up |
|---|---|---|---|
| 1 (2026-11-14) | before `0136bcf` | `mig{1,2}_probes` | `PROBES.md` |
| v2 (2026-11-15) | `0136bcf` (`5006cd9` not pushed yet) | `mig{1,2}_probes_v2` | `PROBES.md` |
| v3 (2026-11-15) | `5006cd9` | `mig{1,2}_probes_v3` | `PROBES.md` |
| v4 (2026-11-15) | the extended MIG probe | `mig{1,2}_probes_v4` (+ v3's CPU files) | `PROBES.md` |
| v5 (2026-11-16) | eager kernel timing, chains, block-edge attention | `mig{1,2}_probes_v5` (+ v3's CPU files) | `PROBES.md` |
| v6 (pending) | CPU launch as a stack; slowdown with the other slices busy | `mig{1,2}_probes_v6` (+ v3's `probe_cpu_interactions.json`) | `PROBES.md` |

MIG probe only (v4, v5): run `python3 mig_pp/milp/measure_constants_mig.py | tee constants_mig_$V.log`
once no run is going, export `constants_mig_$V.log` + `constants_mig.json`, and copy v3's
`constants_cpu.json` and `probe_cpu_interactions.json` into the folder on the Mac.

## CPU governor

> **Historical (before 2026-11-26).** Every run now uses the main condition: `performance` +
> GPU clock locked + `OMP_NUM_THREADS=1` (hard rule; `mig_pp/milp/SCORING.md`, "Which condition
> counts"). `schedutil` / default threads only with the user's explicit OK after a written
> justification. Start each run by hand, one command, per the working rules in `CLAUDE.md`.

mig1 and mig2 boot with the `schedutil` governor, which sets the CPU clock that rank processes
launch kernels at (`problems.md`, "CPU clock"). All data up to run 5 and, as far as known, all of
oracle_v2 ran under it (the harness does not record the governor; cc@mig, the 80GB box, is
unknown). oracle_v2 cannot be re-run, so **any run meant to be compared with oracle_v2 stays on
`schedutil`**; `performance` is for diagnostic runs only (runs 6 and 10). Check before any run:

```bash
cat /sys/devices/system/cpu/cpu64/cpufreq/scaling_governor   # schedutil, unless a governor test is running
```

Put it back after a test: `echo schedutil | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null`

## CPU threads

> **Historical (before 2026-11-26).** Every run now uses the main condition: `performance` +
> GPU clock locked + `OMP_NUM_THREADS=1` (hard rule; `mig_pp/milp/SCORING.md`, "Which condition
> counts"). `schedutil` / default threads only with the user's explicit OK after a written
> justification. Start each run by hand, one command, per the working rules in `CLAUDE.md`.

The harness does not set `OMP_NUM_THREADS`, so each rank's PyTorch thread pool has one thread per
CPU the rank may use: 128 on mig1/mig2. oracle_v2 and every run except run 8 ran that way. Where a
microbatch has more than 32,768 elements (mb x hidden), the receive copy runs on the pool and adds
non-GPU time (`learnings.md` 14). **Runs meant to be compared with oracle_v2 leave
`OMP_NUM_THREADS` unset**; `OMP_NUM_THREADS=1` is for diagnostic runs only (runs 8 and 10). Check before
any run (should print an empty line):

```bash
echo $OMP_NUM_THREADS
```

Events runs record the pool size as `torch_threads` in `cpu_time_rank*.csv`. Oracle runs do not
record it.

## Analysis scripts

`investigative_runs_results/scripts/`, run from `~/Desktop/AP/logs` on the Mac (see each file's
header).
