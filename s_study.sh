#!/usr/bin/env bash
# s_study.sh -- the S runs on the 4-GPU SXM4 box under the main condition: every CPU on the
# performance governor, every GPU's SM clock locked at its max (persistence mode on, both read
# back), OMP_NUM_THREADS=1. One lane per GPU through `run_parallel.sh -c s1_config.py`; the stage
# picks the split module. One command per stage, started by hand in tmux; it never exports.
#
#   ./s_study.sh probes   probe v7.1 on each GPU in turn (CPU probe, then MIG probe on that GPU's
#                         slices) -> probes_s1_gpu<N>/ (~10 min per GPU); then on GPU 0's 3g slice
#                         probe v7.2 (launch, shallow vs deep queue) -> probes_s1_launch/ and the
#                         governor-response probe (probe_cpu_interactions.py) -> probes_s1_cpu/;
#                         no benchmark
#   ./s_study.sh smoke    one tiny config per lane (the front-loaded split, >= 1 layer per rank) + verdict
#   ./s_study.sh launch   S2: CPU launch time per layer inside the pipeline, trace_bench.py on
#                         s2_launch_split_order.py (~8 min); latencies not scored
#   ./s_study.sh stageA   S1 stage A: s1_stageA_split_order.py (~11-12 h per lane)
#   ./s_study.sh stageB   S1 stage B: s1_stageB_split_order.py (written at the Sunday handoff)
#   ./s_study.sh freshpair  S2: Qwen2.5-14B's 6 fresh pairs, s2_freshpair_split_order.py (s2_lists.py
#                         writes it; rebuild with --picks after the S2 probe or only v1 is measured)
#   ./s_study.sh fresh24  S2 run 1: the fresh pairs of all 4 models (s2_fresh24_lists.py), instead of
#                         the retired run1, which had fresh pairs for Qwen2.5-14B only
#   ./s_study.sh run2     S2 run 2: second runs of run 1's picks and 3% group (+ Mistral (24,2)'s first
#                         run), the unmeasured moves of the picks and of run 1's best, then S1's
#                         unmeasured gaps; s2_run2_split_order.py, which s2_run2_lists.py writes on the
#                         Mac from run 1's export (no module = the stage refuses to start)
#   ./s_study.sh confirm  S2: second run of the fresh pairs, s2_confirm_split_order.py
#                         (s2_confirm_lists.py writes it on the box from the freshpair export;
#                         SCORING.md requires it or the fresh-pair regrets rest on one run)
#   ./s_study.sh stageC   S2: second run of S1's 3% group, s1_stageC_split_order.py
#   options: --dry-run                  the planner's check and the plan; nothing is touched
#            --stop-at 'YYYY-MM-DD HH:MM'  US Eastern time: stop the lanes then (`run_parallel.sh
#                                       stop`), whatever is left; the box clock is UTC
#
# Before anything is touched it stops unless: the split module loads, the planner's check passes
# (4 GPUs in MIG 40/20/10/10, complete weights, valid splits), no run_parallel.sh is running, no
# process is on a GPU, sudo -n works, torch takes OMP_NUM_THREADS=1. Then the condition is set and
# read back. Logs: s_study.log (what this script prints), s_gpu.csv (every GPU every 1 s), s_cpu.txt
# (every CPU every 2 s), investigation_runs.txt ("# run" line, then "s1_<stage> <run dir>").
# On exit (done, error, Ctrl-C): governors back to what they were, GPU clocks reset, persistence
# back to what it was; RESTORE FAILED names any step that did not take, with the command to run by
# hand. Exit 0 only if every job finished ok (smoke: the verdict passed).
#
# No cpufreq (mig-s-1, 2026-11-29): the firmware manages the CPU clock and no governor exists; it
# stops unless started with S_NO_CPUFREQ_OK=1 (user's OK), then skips the governor step and logs the
# clock from /proc/cpuinfo. GPU lock and OMP_NUM_THREADS=1 are unchanged.
#
# Runs on bash 3.2 (the Mac tests) and 5 (the box). Tests: S_SYS (fake /sys), PATH (fake
# nvidia-smi, sudo), MIG_PARALLEL_* (run_parallel.sh's own test knobs), S_NOTIFY_TOPIC="" (no push).

set -u

REPO=$(cd -P "$(dirname "$0")" && pwd)
cd "$REPO" || exit 2
PYTHON="${PYTHON:-python3}"
SYS="${S_SYS:-/sys}"
NOTIFY_TOPIC="${S_NOTIFY_TOPIC-migpp-871bf4d064194bc2}"  # ntfy.sh topic (user's phone); "" = no push
CONFIG="s1_config.py"
THREADS=1

STAGE="" DRY=0 STOP_AT=""
while [ $# -gt 0 ]; do
    case "$1" in
        probes | smoke | launch | stageA | stageB | repeat | freshpair | fresh24 | run2 | confirm | stageC)
            [ -z "$STAGE" ] || { echo "s_study.sh: two stages ('$STAGE', '$1')" >&2; exit 2; }
            STAGE="$1" ;;
        --dry-run) DRY=1 ;;
        --stop-at) [ $# -ge 2 ] || { echo "s_study.sh: --stop-at needs 'YYYY-MM-DD HH:MM'" >&2; exit 2; }
            STOP_AT="$2"; shift ;;
        *) echo "s_study.sh: unknown argument '$1' (probes | smoke | launch | stageA | stageB | repeat | freshpair | fresh24 | run2 | confirm | stageC, --dry-run, --stop-at)" >&2; exit 2 ;;
    esac
    shift
done
case "$STAGE" in
    probes) MODULE="s1_stageA_split_order"; SMOKE=0; RP_CMD="" ;;  # the module only for the config's checks
    smoke) MODULE="s1_stageA_split_order"; SMOKE=1; RP_CMD=smoke ;;
    launch) MODULE="s2_launch_split_order"; SMOKE=0; RP_CMD=start  # S2: launch time per layer in the pipeline (v1.2)
        export MIG_PARALLEL_BENCH="${MIG_PARALLEL_BENCH:-$REPO/trace_bench.py}" ;;
    stageA) MODULE="s1_stageA_split_order"; SMOKE=0; RP_CMD=start ;;
    stageB) MODULE="s1_stageB_split_order"; SMOKE=0; RP_CMD=start ;;
    repeat) MODULE="s1_repeat_split_order"; SMOKE=0; RP_CMD=start ;;  # picks + measured bests again (11/30)
    freshpair) MODULE="s2_freshpair_split_order"; SMOKE=0; RP_CMD=start ;;  # S2: Qwen-14B's 6 fresh pairs (12/14)
    fresh24) MODULE="s2_fresh24_split_order"; SMOKE=0; RP_CMD=start ;;  # S2 run 1: the fresh pairs of all 4 models (12/14)
    run2) MODULE="s2_run2_split_order"; SMOKE=0; RP_CMD=start ;;  # S2 run 2 (12/15): s2_run2_lists.py writes it
    confirm) MODULE="s2_confirm_split_order"; SMOKE=0; RP_CMD=start ;;  # S2: second run of the fresh pairs (SCORING.md)
    stageC) MODULE="s1_stageC_split_order"; SMOKE=0; RP_CMD=start ;;  # S2: second run of S1's 3% group
    *) echo "s_study.sh: name a stage: probes | smoke | launch | stageA | stageB | repeat | freshpair | fresh24 | run2 | confirm | stageC" >&2; exit 2 ;;
esac
export S_SPLIT_MODULE="$MODULE" S_SMOKE="$SMOKE" OMP_NUM_THREADS="$THREADS"
RUNS_DIR="${MIG_PARALLEL_RUNS_DIR:-$REPO/runs}"
LOG="s_study.log"
[ "$DRY" = 1 ] && LOG=/dev/null
LOCK="${S_STUDY_LOCK:-/tmp/s_study.lock}"  # one s_study.sh at a time, from before the hardware is touched to after it is restored
OWN_LOCK=0
TOUCHED=0 LOGGERS="" STOPPER="" STOP_REASON="" INTERRUPTED=0 RUN_STARTED=0 STEP_WRITTEN=0 RC=1 PREV_LATEST=""
GOV_SAVE="" NGPU=0 GOV_TOUCHED=0
CPUINFO="${S_CPUINFO:-/proc/cpuinfo}"  # tests point this at a fake file
NO_CPUFREQ=0
[ -e "$SYS/devices/system/cpu/cpu0/cpufreq" ] || NO_CPUFREQ=1
SM_MAX=() PM_WAS=() LOCKED=()

say() {
    local line
    line="$(date '+%m-%d %H:%M:%S') [s_study] $*"
    printf '%s\n' "$line"
    printf '%s\n' "$line" >> "$LOG"
}
die() { STOP_REASON="$*"; say "STOP: $*"; exit 1; }
notify() { # one push to the phone; a failure is logged, never fatal
    [ -n "$NOTIFY_TOPIC" ] && [ "$DRY" = 0 ] || return 0
    curl -fsS --max-time 15 -H "Title: S1 $STAGE" -d "$1" "https://ntfy.sh/$NOTIFY_TOPIC" > /dev/null 2>&1 \
        || say "notification not sent (curl failed): $1"
}
governors() {
    if [ "$NO_CPUFREQ" = 1 ]; then echo "none (no cpufreq: firmware-managed clock)"; return; fi
    cat "$SYS"/devices/system/cpu/cpu*/cpufreq/scaling_governor | sort | uniq -c | xargs
}
cpu_mhz() { awk '/^cpu MHz/ { print int($4 / 100) * 100 }' "$CPUINFO" 2>/dev/null | sort -n | uniq -c | sort -rn | head -3 | xargs; }
gq() { nvidia-smi -i "$1" --query-gpu="$2" --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
gpu_line() { nvidia-smi -i "$1" --query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw --format=csv,noheader 2>&1 | head -1; }

real_latest() { "$PYTHON" -c 'import os, sys; p = sys.argv[1]; print(os.path.realpath(p) if os.path.exists(p) else "")' "$RUNS_DIR/latest"; }
record_step() { # the run dir this invocation's run_parallel.sh made, once, in the manifest
    local dir now
    [ "$RUN_STARTED" = 1 ] && [ "$STEP_WRITTEN" = 0 ] || return 0
    now=$(real_latest)
    if [ -z "$now" ] || [ "$now" = "$PREV_LATEST" ]; then  # the runner refused: runs/latest is an older run
        say "no new run directory: nothing recorded in the manifest"
        STEP_WRITTEN=1
        return 0
    fi
    dir=$("$PYTHON" -c 'import os, sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$now" "$REPO")
    echo "s1_$STAGE $dir" >> investigation_runs.txt
    STEP_WRITTEN=1
    say "manifest: s1_$STAGE $dir"
}

cleanup() {
    local rc=$? problems="" g gov n status
    [ "$rc" -ne 0 ] || rc=$RC
    # shellcheck disable=SC2086  # pid lists
    [ -z "$LOGGERS$STOPPER" ] || kill $LOGGERS $STOPPER 2>/dev/null
    record_step
    if [ "$TOUCHED" = 1 ] && [ "$GOV_TOUCHED" = 1 ]; then
        n=$(sort -u "$GOV_SAVE" | awk '{print $2}' | sort -u | wc -l | tr -d ' ')
        if [ "$n" = 1 ]; then  # every CPU had the same governor: one write
            gov=$(head -1 "$GOV_SAVE" | awk '{print $2}')
            echo "$gov" | sudo -n tee "$SYS"/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null 2>&1
        else
            while read -r f gov; do echo "$gov" | sudo -n tee "$f" > /dev/null 2>&1; done < "$GOV_SAVE"
        fi
        while read -r f gov; do
            [ "$(cat "$f" 2>/dev/null)" = "$gov" ] || { problems="$problems governors not restored (as saved in $GOV_SAVE);"; break; }
        done < "$GOV_SAVE"
    fi
    if [ "$TOUCHED" = 1 ]; then
        g=0
        while [ "$g" -lt "$NGPU" ]; do
            if [ "${LOCKED[$g]:-0}" = 1 ]; then
                sudo -n nvidia-smi -i "$g" -rgc > /dev/null 2>&1 || problems="$problems GPU $g clocks not reset (sudo nvidia-smi -i $g -rgc);"
            fi
            if [ -n "${PM_WAS[$g]:-}" ] && [ "${PM_WAS[$g]}" != Enabled ]; then
                sudo -n nvidia-smi -i "$g" -pm 0 > /dev/null 2>&1 || problems="$problems GPU $g persistence still on (sudo nvidia-smi -i $g -pm 0);"
            fi
            g=$((g + 1))
        done
        if [ -n "$problems" ]; then
            say "RESTORE FAILED, fix by hand before any other run:$problems governors now $(governors)"
            [ "$rc" -ne 0 ] || rc=1
        else
            say "restored: governors $(governors); GPU 0 (sm, max sm, temp, power) $(gpu_line 0)"
            rm -f "$GOV_SAVE"
        fi
    fi
    [ "$OWN_LOCK" = 0 ] || rm -rf "$LOCK"
    if [ "$INTERRUPTED" = 1 ]; then status="interrupted"
    elif [ -n "$STOP_REASON" ]; then status="STOPPED: $STOP_REASON"
    elif [ "$rc" = 0 ]; then status="done, every job ok"
    else status="finished with failures (exit $rc): ./run_parallel.sh status"
    fi
    [ -z "$problems" ] || status="$status; RESTORE FAILED:$problems"
    [ "$DRY" = 1 ] || say "$status"
    notify "$status"
    exit "$rc"
}
trap cleanup EXIT
trap 'INTERRUPTED=1; say "interrupted"; exit 130' INT TERM HUP

# --- checks that touch nothing --------------------------------------------
out=$("$PYTHON" -c 'import importlib, sys
m = importlib.import_module(sys.argv[1])
assert m.LANES and all(m.ALL[k] for k in m.LANES), "empty"
n = sum(len(m.PARTS[e[2]][e[0]][tuple(e[1])] if len(e) == 3 else m.ALL[e[0]][tuple(e[1])])
        for lane in m.LANE_JOBS[:len(m.LANES)] for e in lane)  # what the lanes will run
print(len(m.LANES), n)' "$MODULE" 2>&1) \
    || die "split module $MODULE does not load: $(echo "$out" | tail -1)"
# Run 2's module is built on the Mac from run 1's export. Refuse one the builder did not write (the
# retired combined plan's run 2 was a module of the same name) or one built from another run 1.
if [ "$STAGE" = run2 ]; then
    r2=$("$PYTHON" -c 'import importlib, os, sys
m = importlib.import_module("s2_run2_split_order")
assert getattr(m, "BUILT_BY", None) == "s2_run2_lists.py", "not written by s2_run2_lists.py (stale module): git pull"
runs = [l.split()[1] for l in open("investigation_runs.txt") if l.startswith("s1_fresh24 ")] if os.path.exists("investigation_runs.txt") else []
assert runs, "investigation_runs.txt has no s1_fresh24 run on this box"
assert m.RUN1 == os.path.basename(runs[-1].rstrip("/")), "built from run %s, this box ran %s: rebuild from this export" % (m.RUN1, runs[-1])
print("run 2 module built from run 1 = " + m.RUN1)' 2>&1) || die "run2: $(echo "$r2" | tail -1)"
    say "$r2"
fi
NGPU=${out%% *}
NSPLITS=${out##* }
if [ -n "$STOP_AT" ]; then
    out=$("$PYTHON" -c 'import sys, datetime as dt, zoneinfo
t = dt.datetime.strptime(sys.argv[1], "%Y-%m-%d %H:%M").replace(tzinfo=zoneinfo.ZoneInfo("America/New_York"))
s = int((t - dt.datetime.now(dt.timezone.utc)).total_seconds())
assert s > 0, "in the past"
print(int(t.timestamp()), t.astimezone(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))' "$STOP_AT" 2>&1) \
        || die "--stop-at '$STOP_AT': $(echo "$out" | tail -1) (want US Eastern 'YYYY-MM-DD HH:MM', in the future)"
    STOP_EPOCH=${out%% *}  # absolute: the delay is worked out right before the lanes start
    STOP_UTC=${out#* }
fi
say "stage $STAGE: $MODULE, $NGPU lanes, $NSPLITS splits$([ "$SMOKE" = 1 ] && echo ' (smoke: one tiny config per lane)')\
${STOP_AT:+; stops at $STOP_AT US Eastern = $STOP_UTC}"
out=$(./run_parallel.sh check -c "$CONFIG" 2>&1)
printf '%s\n' "$out" | sed 's/^/    /'
printf '%s\n' "$out" | tail -1 | grep -q '^check: OK' || die "the planner's check failed (above); nothing touched"
if [ "$STAGE" = probes ]; then
    g=0
    while [ "$g" -lt "$NGPU" ]; do  # earlier probe data is never overwritten
        [ ! -e "probes_s1_gpu$g" ] || die "probes_s1_gpu$g exists (earlier probe data); move it away first"
        g=$((g + 1))
    done
    for d in probes_s1_launch probes_s1_cpu; do
        [ ! -e "$d" ] || die "$d exists (earlier probe data); move it away first"
    done
    LAUNCH_MODELS=$("$PYTHON" -c 'import runpy
m = runpy.run_path("'"$CONFIG"'")["MODELS"]
print(",".join(k + "=" + m[k]["path"] for k in ("vicuna_13b", "mistral_24b")))' 2>&1) || die "no model paths for v7.2: $LAUNCH_MODELS"
    UUIDS=$("$PYTHON" -c 'import runpy
for g in runpy.run_path("'"$CONFIG"'")["GPUS"]: print(",".join(g["mig_uuids"]))' 2>&1) || die "no MIG UUIDs: $UUIDS"
fi
if [ "$NO_CPUFREQ" = 1 ]; then
    if [ "${S_NO_CPUFREQ_OK:-}" = 1 ]; then
        say "no cpufreq on this box: CPU clock firmware-managed, no governor set (S_NO_CPUFREQ_OK=1); clock now: $(cpu_mhz) (count MHz)"
    elif [ "$DRY" = 1 ]; then
        say "NOTE: no cpufreq on this box; the real run needs S_NO_CPUFREQ_OK=1"
    else
        die "no cpufreq on this box (firmware-managed CPU clock, no governor can be set): start with S_NO_CPUFREQ_OK=1 to run without one"
    fi
fi
if [ "$DRY" = 1 ]; then
    say "dry run: nothing touched"
    RC=0
    exit 0
fi
# The lock comes first: a second s_study.sh stops here, before it could touch (or restore) anything.
if ! mkdir "$LOCK" 2>/dev/null; then
    # No pid yet = another wrapper is between its mkdir and its pid write: occupied, never stale.
    pid=$(cat "$LOCK/pid" 2>/dev/null)
    [ -n "$pid" ] || die "another s_study.sh is starting (lock $LOCK has no pid yet); if none is, rm -r $LOCK"
    if kill -0 "$pid" 2>/dev/null; then die "another s_study.sh is running (pid $pid, lock $LOCK)"; fi
    rm -rf "$LOCK"
    mkdir "$LOCK" 2>/dev/null || die "cannot take the lock $LOCK"
    say "removed a stale lock (pid ${pid:-?} is gone)"
fi
echo $$ > "$LOCK/pid"
OWN_LOCK=1
if pgrep -f run_parallel.sh > /dev/null; then die "run_parallel.sh is already running"; fi
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c -E '^[0-9]+')
[ "$apps" -eq 0 ] || die "$apps processes are on the GPUs"
sudo -n true 2>/dev/null || die "sudo asks for a password (sudo -n failed)"
out=$("$PYTHON" -c 'import torch; print(torch.get_num_threads())' 2>&1 | tail -1)
[ "$out" = "$THREADS" ] || die "OMP_NUM_THREADS=$THREADS, but torch reports $out threads"
say "host $(hostname), commit $(git log --oneline -1 2>/dev/null); torch threads $out (OMP_NUM_THREADS=$THREADS)"
g=0
while [ "$g" -lt "$NGPU" ]; do
    say "GPU $g (name, driver, MIG, max sm, power limit, persistence): $(nvidia-smi -i "$g" \
--query-gpu=name,driver_version,mig.mode.current,clocks.max.sm,power.limit,persistence_mode --format=csv,noheader 2>&1 | head -1)"
    g=$((g + 1))
done
say "CPU: driver $(cat "$SYS"/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>/dev/null), boost \
$(cat "$SYS"/devices/system/cpu/cpufreq/boost 2>/dev/null || echo n/a), governors $(governors)"

# --- the condition ----------------------------------------------------------
TOUCHED=1
if [ "$NO_CPUFREQ" = 0 ]; then
    GOV_SAVE=$(mktemp "${TMPDIR:-/tmp}/s_study_governors.XXXXXX")
    for f in "$SYS"/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo "$f $(cat "$f")"; done > "$GOV_SAVE"
    GOV_TOUCHED=1
    echo performance | sudo -n tee "$SYS"/devices/system/cpu/cpu*/cpufreq/scaling_governor > /dev/null \
        || die "could not set the governor to performance"
    bad=$(grep -L -x performance "$SYS"/devices/system/cpu/cpu*/cpufreq/scaling_governor | wc -l | tr -d ' ')
    [ "$bad" -eq 0 ] || die "$bad CPUs did not take the performance governor"
fi
g=0
while [ "$g" -lt "$NGPU" ]; do
    PM_WAS[$g]=$(gq "$g" persistence_mode)
    if [ "${PM_WAS[$g]}" != Enabled ]; then
        # A clock lock only holds between benchmark processes with persistence mode on: read it back.
        sudo -n nvidia-smi -i "$g" -pm 1 > /dev/null 2>&1
        [ "$(gq "$g" persistence_mode)" = Enabled ] || die "GPU $g: persistence mode did not turn on"
    fi
    SM_MAX[$g]=$(gq "$g" clocks.max.sm)
    out=$(sudo -n nvidia-smi -i "$g" -lgc "${SM_MAX[$g]},${SM_MAX[$g]}" 2>&1) \
        || die "GPU $g: clock lock refused: $out"
    LOCKED[$g]=1
    sm=""
    for _ in 1 2 3 4 5; do  # a single read can come back [N/A]
        sm=$(gq "$g" clocks.sm)
        [ "$sm" = "${SM_MAX[$g]}" ] && break
        sleep 1
    done
    [ "$sm" = "${SM_MAX[$g]}" ] || die "GPU $g: lock set, but the SM clock reads '$sm' MHz, not ${SM_MAX[$g]}"
    g=$((g + 1))
done
g=0
while [ "$g" -lt "$NGPU" ]; do say "condition: GPU $g locked (sm, max sm, temp, power) $(gpu_line "$g")"; g=$((g + 1)); done
say "condition: governors $(governors); OMP_NUM_THREADS=$THREADS"

# --- logs -----------------------------------------------------------------
base="index,timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu"
q=""
for cand in "$base,clocks_event_reasons.active" "$base,clocks_throttle_reasons.active" "$base"; do
    nvidia-smi -i 0 --query-gpu="$cand" --format=csv,noheader 2>&1 | grep -q -E '[0-9]{4}/' && { q="$cand"; break; }
done
[ -n "$q" ] || die "nvidia-smi cannot report the GPU clocks"
touch s_gpu.csv s_cpu.txt
g0=$(wc -l < s_gpu.csv | tr -d ' ')  # both files append across stages: check only new lines
c0=$(wc -l < s_cpu.txt | tr -d ' ')
nvidia-smi --query-gpu="$q" --format=csv,nounits -l 1 >> s_gpu.csv 2>&1 &
LOGGERS="$!"
(
    cpus=""
    for d in "$SYS"/devices/system/cpu/cpu[0-9]*; do cpus="$cpus ${d##*cpu}"; done
    line="epoch_s"; for c in $cpus; do line="$line cpu$c"; done; echo "$line"
    while :; do
        line=$(date +%s)
        if [ "$NO_CPUFREQ" = 1 ]; then  # kHz from /proc/cpuinfo, matched by processor ID to the header
            line="$line$(awk -v list="$cpus" '/^processor/ { p = $3 } /^cpu MHz/ { f[p] = int($4 * 1000) }
                END { n = split(list, a, " "); for (i = 1; i <= n; i++) printf " %s", ((a[i] in f) ? f[a[i]] : "NA") }' "$CPUINFO")"
        else
            for c in $cpus; do f=NA; read -r f 2>/dev/null < "$SYS/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq"; line="$line $f"; done
        fi
        echo "$line"
        sleep 2
    done
) >> s_cpu.txt &
LOGGERS="$LOGGERS $!"
sleep 5
tail -n +$((g0 + 1)) s_gpu.csv | grep -q -E '[0-9]{4}/' || die "GPU clock log is not writing"
tail -n +$((c0 + 1)) s_cpu.txt | awk '$1 ~ /^[0-9]+$/ { for (i = 2; i <= NF; i++) if ($i ~ /^[0-9]+$/) ok = 1 } END { exit !ok }' \
    || die "CPU frequency log is not writing (scaling_cur_freq / $CPUINFO unreadable)"
say "logging: every GPU every 1 s -> s_gpu.csv ($q); every CPU every 2 s -> s_cpu.txt"

# --- probes: one GPU after the other, so no two probes share the CPUs ----------
if [ "$STAGE" = probes ]; then
    echo "# run $(date '+%Y-%m-%d %H:%M:%S') s_study.sh probes" >> investigation_runs.txt
    FAILED=""
    g=0
    for uuids in $UUIDS; do
        dir="probes_s1_gpu$g"
        mkdir "$dir" || die "could not create $dir"
        cpus=$("$PYTHON" -c 'import sys, parallel_plan as p; w = []; print(p._numa_cpus([int(sys.argv[1])], w).get(int(sys.argv[1])) or "")' "$g" 2>/dev/null)
        pin=()
        if [ -n "$cpus" ] && command -v taskset > /dev/null 2>&1; then pin=(taskset -c "$cpus"); fi
        say "probes GPU $g: CPU probe on ${uuids%%,*} (CPUs ${cpus:-unpinned}), then MIG probe on its 4 slices -> $dir"
        ( cd "$dir" && env CUDA_VISIBLE_DEVICES="${uuids%%,*}" ${pin[@]+"${pin[@]}"} "$PYTHON" ../mig_pp/milp/measure_constants_cpu.py ) \
            < /dev/null > "$dir/constants_cpu_v71.log" 2>&1 || FAILED="$FAILED gpu${g}_cpu"
        ( cd "$dir" && env MEASURE_MIG_GPU="$g" "$PYTHON" ../mig_pp/milp/measure_constants_mig.py ) \
            < /dev/null > "$dir/constants_mig_v71.log" 2>&1 || FAILED="$FAILED gpu${g}_mig"
        say "probes GPU $g: cpu $(tail -1 "$dir/constants_cpu_v71.log" | cut -c1-80); mig $(tail -1 "$dir/constants_mig_v71.log" | cut -c1-80)"
        echo "s1_probes_gpu$g $dir" >> investigation_runs.txt
        g=$((g + 1))
    done
    # one CPU-side pass, on GPU 0's 3g slice and NUMA CPUs: launch (v7.2), then the governor response
    first=$(echo "$UUIDS" | head -1); slice0=${first%%,*}
    cpus=$("$PYTHON" -c 'import parallel_plan as p; w = []; print(p._numa_cpus([0], w).get(0) or "")' 2>/dev/null)
    pin=()
    if [ -n "$cpus" ] && command -v taskset > /dev/null 2>&1; then pin=(taskset -c "$cpus"); fi
    mkdir probes_s1_launch probes_s1_cpu || die "could not create the CPU probe folders"
    say "probe v7.2 (launch, shallow vs deep queue) on $slice0, CPUs ${cpus:-unpinned}: $LAUNCH_MODELS -> probes_s1_launch"
    ( cd probes_s1_launch && env CUDA_VISIBLE_DEVICES="$slice0" LAUNCH_MODELS="$LAUNCH_MODELS" ${pin[@]+"${pin[@]}"} \
        "$PYTHON" ../mig_pp/milp/measure_launch_busy.py ) < /dev/null > probes_s1_launch/constants_launch_v72.log 2>&1 \
        || FAILED="$FAILED launch_v72"
    say "probe v7.2: $(grep -E 'us/layer' probes_s1_launch/constants_launch_v72.log | cut -c1-160 | tr '\n' ' ')"
    echo "s1_probes_launch probes_s1_launch" >> investigation_runs.txt
    say "governor-response probe (probe_cpu_interactions.py, ~12 min) on $slice0 -> probes_s1_cpu"
    ( cd probes_s1_cpu && env CUDA_VISIBLE_DEVICES="$slice0" ${pin[@]+"${pin[@]}"} \
        "$PYTHON" ../mig_pp/milp/probe_cpu_interactions.py ) < /dev/null > probes_s1_cpu/probe_cpu_interactions.log 2>&1 \
        || FAILED="$FAILED cpu_interactions"
    say "governor-response probe: $(tail -1 probes_s1_cpu/probe_cpu_interactions.log | cut -c1-120)"
    echo "s1_probes_cpu probes_s1_cpu" >> investigation_runs.txt
    [ -z "$FAILED" ] || die "probes failed:$FAILED (logs in probes_s1_*/)"
    RC=0
    say "probes done on $NGPU GPUs"
    exit 0
fi

# --- the run ----------------------------------------------------------------
echo "# run $(date '+%Y-%m-%d %H:%M:%S') s_study.sh $STAGE ($MODULE)" >> investigation_runs.txt
if [ -n "$STOP_AT" ]; then
    STOP_IN=$((STOP_EPOCH - $(date +%s)))
    [ "$STOP_IN" -gt 0 ] || die "--stop-at $STOP_AT passed during the setup; not starting"
    say "--stop-at: lanes stop in $((STOP_IN / 60)) min"
    ( sleep "$STOP_IN" && echo "$(date '+%m-%d %H:%M:%S') [s_study] --stop-at reached: stopping the lanes" \
        && ./run_parallel.sh stop ) >> "$LOG" 2>&1 &
    STOPPER=$!
fi
PREV_LATEST=$(real_latest)
RUN_STARTED=1
say "starting: ./run_parallel.sh $RP_CMD -c $CONFIG (S_SPLIT_MODULE=$MODULE, S_SMOKE=$SMOKE)"
./run_parallel.sh "$RP_CMD" -c "$CONFIG" < /dev/null
RC=$?
record_step
if [ "$NO_CPUFREQ" = 0 ]; then
    bad=$(grep -L -x performance "$SYS"/devices/system/cpu/cpu*/cpufreq/scaling_governor | wc -l | tr -d ' ')
    [ "$bad" -eq 0 ] || say "WARNING: $bad CPUs left the performance governor during the run (see s_cpu.txt)"
else
    say "CPU clock at the end: $(cpu_mhz) (count MHz; firmware-managed)"
fi
g=0
while [ "$g" -lt "$NGPU" ]; do
    sm=$(gq "$g" clocks.sm)
    [ "$sm" = "${SM_MAX[$g]}" ] || say "WARNING: GPU $g reads $sm MHz at the end, not ${SM_MAX[$g]} (see s_gpu.csv)"
    g=$((g + 1))
done
say "run_parallel.sh $RP_CMD exited $RC"
exit "$RC"
