#!/bin/bash
# Record every hardware / firmware / OS / driver / software detail of this machine, for the paper and
# for later questions nobody has asked yet. Read-only: no GPU work, no setting changed. No CUDA
# context: every Python probe runs with CUDA_VISIBLE_DEVICES="" and torch.utils.collect_env (which
# calls torch.cuda.init()) is not used, so it is safe beside a memory-sensitive run. No secrets: the
# environment is an allowlist, and every output file is scanned for tokens before packing. Each
# command gets its own file; a missing tool, a refused sudo, a missing or empty sysfs tree is recorded
# in INDEX.txt and the script carries on. Exit 1 if the archive could not be written completely.
#
#   bash collect_sysinfo.sh            -> ~/sysinfo_<host>_<UTC time>/ and ~/sysinfo_<host>_<UTC time>.tgz
#   PYTHON=/path/to/python bash collect_sysinfo.sh   if the runs used a PYTHON override (same variable)
#
# Without a git pull (e.g. while clock_study.sh runs, since bash reads it as it goes):
#   git fetch -q && git show origin/<branch>:collect_sysinfo.sh > ~/collect_sysinfo.sh && bash ~/collect_sysinfo.sh

HOST=$(hostname -s 2>/dev/null || hostname)
STAMP=$(date -u +%Y%m%d_%H%M%SZ)
OUT="$HOME/sysinfo_${HOST}_${STAMP}"
mkdir -p "$OUT" || { echo "cannot create $OUT" >&2; exit 1; }
INDEX="$OUT/INDEX.txt"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && git rev-parse --show-toplevel 2>/dev/null)
[ -n "$REPO" ] || REPO="$HOME/mig_pp"
PY="${PYTHON:-python3}"  # the same interpreter the run scripts use (they all take PYTHON, default python3)
TO=""
command -v timeout > /dev/null 2>&1 && TO="timeout 120"

echo "# sysinfo $HOST, started $(date -u '+%Y-%m-%d %H:%M:%S UTC') / $(date '+%Y-%m-%d %H:%M:%S %Z')" > "$INDEX"
echo "# file | exit code | command" >> "$INDEX"

run() {  # run <file> <command...>: stdout + stderr into $OUT/<file>
    local f="$1"; shift
    mkdir -p "$(dirname "$OUT/$f")"
    $TO "$@" > "$OUT/$f" 2>&1
    local rc=$?
    echo "$f | $rc | $*" >> "$INDEX"
}
sh_run() {  # sh_run <file> '<shell snippet>'
    local f="$1"; shift
    mkdir -p "$(dirname "$OUT/$f")"
    $TO bash -c "$1" > "$OUT/$f" 2>&1
    local rc=$?
    echo "$f | $rc | $1" >> "$INDEX"
}
dump_tree() {  # dump_tree <file> <dir> [find args]: every readable file under dir as "path: value"
    # INDEX: "missing" if dir does not exist; "empty" if it exists but no readable file was found;
    # otherwise find's own exit code (non-zero = some subtree could not be traversed), the file count,
    # and the traversal errors in <file>.find_errors.
    local f="$1" d="$2"; shift 2
    mkdir -p "$(dirname "$OUT/$f")"
    if [ ! -e "$d" ]; then
        echo "MISSING: $d does not exist" > "$OUT/$f"
        echo "$f | missing | find $d $*" >> "$INDEX"; return
    fi
    local list="$OUT/$f.files"
    $TO find "$d" "$@" -type f -readable > "$list" 2> "$OUT/$f.find_errors"
    local frc=$?
    sort -o "$list" "$list"
    local n; n=$(grep -c . "$list")
    while read -r p; do printf '%s: ' "$p"; head -c 4096 "$p" 2>/dev/null | tr '\n' ' '; echo; done < "$list" > "$OUT/$f"
    rm -f "$list"
    [ -s "$OUT/$f.find_errors" ] || rm -f "$OUT/$f.find_errors"
    if [ "$n" -eq 0 ]; then echo "EMPTY: no readable file under $d (find exit $frc)" >> "$OUT/$f"; frc=empty; fi
    echo "$f | $frc | find $d $* (files $n)" >> "$INDEX"
}

echo "collecting into $OUT ..."

# --- identity, time, uptime -------------------------------------------------------------------------
run  id/hostname.txt            hostname -f
run  id/uname.txt               uname -a
run  id/os_release.txt          cat /etc/os-release
run  id/lsb_release.txt         lsb_release -a
run  id/date.txt                date
run  id/timedatectl.txt         timedatectl
run  id/uptime.txt              uptime
run  id/who.txt                 who -b
run  id/virt.txt                systemd-detect-virt
run  id/hostnamectl.txt         hostnamectl
run  id/machine_id.txt          cat /etc/machine-id
run  id/kernel_cmdline.txt      cat /proc/cmdline
run  id/kernel_version.txt      cat /proc/version

# --- firmware / board / BIOS (dmidecode needs root) ------------------------------------------------
run  firmware/dmidecode_all.txt         sudo -n dmidecode
for t in bios system baseboard chassis processor memory cache slot; do
    run "firmware/dmidecode_$t.txt"     sudo -n dmidecode -t "$t"
done
dump_tree firmware/dmi_id.txt /sys/class/dmi/id -maxdepth 1
run  firmware/ipmi_fru.txt              sudo -n ipmitool fru
run  firmware/ipmi_sdr.txt              sudo -n ipmitool sdr elist
run  firmware/ipmi_mc_info.txt          sudo -n ipmitool mc info
run  firmware/ipmi_dcmi_power.txt       sudo -n ipmitool dcmi power reading
dump_tree firmware/acpi_platform.txt /sys/firmware/acpi -maxdepth 1
run  firmware/efi_vars_list.txt         ls /sys/firmware/efi/efivars
run  firmware/microcode.txt             sh -c "grep -m1 microcode /proc/cpuinfo; dmesg 2>/dev/null | grep -i microcode"

# --- CPU: model, topology, flags, frequency control, idle states, energy policy -------------------
run  cpu/lscpu.txt              lscpu
run  cpu/lscpu_extended.txt     lscpu -e=CPU,NODE,SOCKET,CORE,L1d,L1i,L2,L3,ONLINE,MAXMHZ,MINMHZ,MHZ
run  cpu/lscpu_caches.txt       lscpu -C
run  cpu/lscpu_json.txt         lscpu -J
run  cpu/cpuinfo.txt            cat /proc/cpuinfo
run  cpu/cpu_mhz_snapshot.txt   sh -c "grep MHz /proc/cpuinfo"
run  cpu/nproc.txt              nproc --all
run  cpu/lstopo.txt             lstopo-no-graphics --of console
run  cpu/hwloc_ls.txt           hwloc-ls
dump_tree cpu/sysfs_cpu_top.txt /sys/devices/system/cpu -maxdepth 1
dump_tree cpu/sysfs_cpufreq.txt /sys/devices/system/cpu/cpufreq
dump_tree cpu/sysfs_cpu0.txt /sys/devices/system/cpu/cpu0 -maxdepth 3
dump_tree cpu/sysfs_cpuidle_global.txt /sys/devices/system/cpu/cpuidle
dump_tree cpu/sysfs_cpuidle_states.txt /sys/devices/system/cpu -path '*/cpuidle/state*'
dump_tree cpu/sysfs_cpu_topology.txt /sys/devices/system/cpu -path '*/topology/*'
dump_tree cpu/sysfs_cpu_cache.txt /sys/devices/system/cpu/cpu0/cache
dump_tree cpu/sysfs_vulnerabilities.txt /sys/devices/system/cpu/vulnerabilities
dump_tree cpu/sysfs_intel_pstate.txt /sys/devices/system/cpu/intel_pstate
dump_tree cpu/sysfs_amd_pstate.txt /sys/devices/system/cpu/amd_pstate
run  cpu/cpupower_info.txt      cpupower frequency-info
run  cpu/cpupower_idle.txt      cpupower idle-info
run  cpu/cpupower_monitor.txt   sudo -n cpupower monitor
run  cpu/x86_energy_perf.txt    sudo -n x86_energy_perf_policy -r
run  cpu/turbostat_5s.txt       sudo -n turbostat --quiet --interval 5 --num_iterations 1
run  cpu/rdmsr_ppin.txt         sudo -n rdmsr -a 0x4f
run  cpu/irqbalance.txt         systemctl status irqbalance --no-pager
run  cpu/tuned.txt              tuned-adm active
dump_tree cpu/platform_profile.txt /sys/firmware/acpi -name 'platform_profile*'

# --- memory, NUMA, kernel memory settings ----------------------------------------------------------
run  mem/meminfo.txt            cat /proc/meminfo
run  mem/free.txt               free -h
run  mem/numactl_H.txt          numactl -H
run  mem/numactl_show.txt       numactl --show
run  mem/numastat.txt           numastat -m
run  mem/lsmem.txt              lsmem
dump_tree mem/sysfs_numa_nodes.txt /sys/devices/system/node -maxdepth 2 -name 'cpulist' -o -name 'distance' -o -name 'meminfo'
dump_tree mem/thp.txt /sys/kernel/mm/transparent_hugepage
dump_tree mem/hugepages.txt /sys/kernel/mm/hugepages
sh_run mem/vm_sysctls.txt 'for k in /proc/sys/vm/*; do printf "%s: " "$k"; cat "$k" 2>/dev/null | head -c 512 | tr "\n" " "; echo; done'
run  mem/numa_balancing.txt     cat /proc/sys/kernel/numa_balancing
run  mem/edac.txt               sh -c "grep -r . /sys/devices/system/edac/mc 2>/dev/null | head -400"

# --- PCI, devices, topology between GPUs, NICs and CPUs ---------------------------------------------
run  pci/lspci.txt              lspci
run  pci/lspci_tree.txt         lspci -tv
run  pci/lspci_vvv.txt          sudo -n lspci -vvv
run  pci/lspci_vvv_user.txt     lspci -vvv
run  pci/lspci_nvidia_vvv.txt   sh -c "sudo -n lspci -vvv -d 10de: 2>/dev/null || lspci -vvv -d 10de:"
run  pci/lspci_nn.txt           lspci -nn
run  pci/lshw.txt               sudo -n lshw
run  pci/lshw_short.txt         sudo -n lshw -short
run  pci/lsusb.txt              lsusb
sh_run pci/gpu_pci_numa.txt 'for d in /sys/bus/pci/devices/*; do v=$(cat $d/vendor 2>/dev/null); [ "$v" = 0x10de ] || continue; echo "$d numa_node=$(cat $d/numa_node) local_cpulist=$(cat $d/local_cpulist) link_speed=$(cat $d/current_link_speed 2>/dev/null) link_width=$(cat $d/current_link_width 2>/dev/null) max_speed=$(cat $d/max_link_speed 2>/dev/null) max_width=$(cat $d/max_link_width 2>/dev/null)"; done'

# --- NVIDIA: driver, every nvidia-smi query, MIG, topology, NVLink, clocks, power -----------------
run  gpu/nvidia_smi.txt                 nvidia-smi
run  gpu/nvidia_smi_L.txt               nvidia-smi -L
run  gpu/nvidia_smi_q.txt               nvidia-smi -q
run  gpu/nvidia_smi_q.xml               nvidia-smi -q -x
for d in MEMORY UTILIZATION ECC TEMPERATURE POWER CLOCK COMPUTE PIDS PERFORMANCE SUPPORTED_CLOCKS PAGE_RETIREMENT ACCOUNTING ENCODER_STATS SUPPORTED_GPU_TARGET_TEMP VOLTAGE FBC_STATS ROW_REMAPPER RESET_STATUS GSP_FIRMWARE_VERSION POWER_SMOOTHING POWER_PROFILES; do
    run "gpu/nvidia_smi_q_$d.txt"       nvidia-smi -q -d "$d"
done
run  gpu/topo_m.txt                     nvidia-smi topo -m
run  gpu/topo_p2p.txt                   nvidia-smi topo -p2p rwnap
run  gpu/nvlink_status.txt              nvidia-smi nvlink -s
run  gpu/nvlink_caps.txt                nvidia-smi nvlink -c
run  gpu/nvlink_errors.txt              nvidia-smi nvlink -e
run  gpu/mig_lgip.txt                   nvidia-smi mig -lgip
run  gpu/mig_lgipp.txt                  nvidia-smi mig -lgipp
run  gpu/mig_lgi.txt                    nvidia-smi mig -lgi
run  gpu/mig_lci.txt                    nvidia-smi mig -lci
run  gpu/mig_lcip.txt                   nvidia-smi mig -lcip
run  gpu/clocks_query.csv               nvidia-smi --query-gpu=index,name,serial,uuid,pci.bus_id,driver_version,vbios_version,inforom.img,persistence_mode,compute_mode,mig.mode.current,clocks.sm,clocks.max.sm,clocks.applications.graphics,clocks.default_applications.graphics,clocks.mem,clocks.max.mem,power.draw,power.limit,power.default_limit,power.min_limit,power.max_limit,enforced.power.limit,temperature.gpu,temperature.memory,pstate,clocks_throttle_reasons.active,ecc.mode.current,memory.total,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
run  gpu/help_query_gpu.txt             nvidia-smi --help-query-gpu
run  gpu/nvidia_smi_version.txt         nvidia-smi --version
run  gpu/proc_driver_version.txt        cat /proc/driver/nvidia/version
sh_run gpu/proc_driver_gpus.txt         'for f in /proc/driver/nvidia/gpus/*/information; do echo "== $f"; cat "$f"; done'
run  gpu/proc_driver_params.txt         cat /proc/driver/nvidia/params
run  gpu/modinfo_nvidia.txt             modinfo nvidia
run  gpu/nvidia_modprobe_conf.txt       sh -c "cat /etc/modprobe.d/*nvidia* 2>/dev/null"
run  gpu/persistenced.txt               systemctl status nvidia-persistenced --no-pager
run  gpu/fabricmanager.txt              systemctl status nvidia-fabricmanager --no-pager
run  gpu/dcgmi_discovery.txt            dcgmi discovery -l
run  gpu/nvcc_version.txt               nvcc --version
run  gpu/cuda_dirs.txt                  sh -c "ls -d /usr/local/cuda* 2>/dev/null; readlink -f /usr/local/cuda 2>/dev/null"
run  gpu/ldconfig_cuda.txt              sh -c "ldconfig -p | grep -Ei 'cuda|cudnn|nccl|nvidia|cublas'"
run  gpu/dmesg_nvidia.txt               sh -c "sudo -n dmesg 2>/dev/null | grep -Ei 'nvidia|nvrm|xid|mig' | tail -400 || dmesg | grep -Ei 'nvidia|nvrm|xid' | tail -400"

# --- storage and filesystems ------------------------------------------------------------------------
run  disk/lsblk.txt             lsblk -o NAME,SIZE,TYPE,MODEL,ROTA,TRAN,MOUNTPOINT,FSTYPE
run  disk/df.txt                df -hT
run  disk/mounts.txt            cat /proc/mounts
run  disk/nvme_list.txt         sudo -n nvme list
run  disk/smartctl_scan.txt     sudo -n smartctl --scan
for b in /sys/block/*; do  # entries are symlinks: follow each to its device directory
    [ -e "$b" ] || continue
    dump_tree "disk/sysfs_block_queue_$(basename "$b").txt" "$(readlink -f "$b")/queue" -maxdepth 2
done

# --- network ----------------------------------------------------------------------------------------
run  net/ip_addr.txt            ip addr
run  net/ip_link.txt            ip -s link
run  net/ip_route.txt           ip route
run  net/ibstat.txt             ibstat
run  net/ibv_devinfo.txt        ibv_devinfo
sh_run net/ethtool.txt          'for i in $(ls /sys/class/net); do echo "== $i"; ethtool $i 2>&1; ethtool -i $i 2>&1; done'

# --- kernel, modules, sysctls, limits, services, logs ----------------------------------------------
run  os/lsmod.txt               lsmod
run  os/sysctl_all.txt          sudo -n sysctl -a
run  os/sysctl_all_user.txt     sysctl -a
run  os/ulimit.txt              bash -c "ulimit -a"
run  os/limits_conf.txt         sh -c "cat /etc/security/limits.conf /etc/security/limits.d/* 2>/dev/null"
run  os/systemctl_running.txt   systemctl list-units --type=service --state=running --no-pager
run  os/cgroup.txt              cat /proc/self/cgroup
run  os/sched_features.txt      sh -c "cat /sys/kernel/debug/sched/features 2>/dev/null || sudo -n cat /sys/kernel/debug/sched/features"
dump_tree os/sysctl_kernel_sched.txt /proc/sys/kernel -maxdepth 1 -name 'sched*'
run  os/dmesg_tail.txt          sh -c "sudo -n dmesg -T 2>/dev/null | tail -2000 || dmesg | tail -2000"
run  os/journal_boot_kernel.txt sh -c "journalctl -k -b --no-pager 2>/dev/null | head -3000"
# environment: allowlist of run-relevant variables only (never tokens: HF_TOKEN etc. stay out)
sh_run os/env_allowlist.txt 'env | grep -E "^(OMP_|MKL_|KMP_|GOMP_|OPENBLAS_|CUDA_|NVIDIA_|NCCL_|TORCH_|PYTORCH_|MIG_|INV_|LD_LIBRARY_PATH=|PATH=|VIRTUAL_ENV=|CONDA_DEFAULT_ENV=|PYTHONPATH=|PYTHONHASHSEED=|HOME=|USER=|SHELL=|LANG=|LC_|TZ=|TMUX=|TERM=)" | grep -viE "(TOKEN|KEY|SECRET|PASS|AUTH|TOPIC|CRED)" | sort'

run  os/packages_dpkg.txt       sh -c "dpkg -l 2>/dev/null || rpm -qa 2>/dev/null"
run  os/apt_nvidia.txt          sh -c "dpkg -l 2>/dev/null | grep -Ei 'nvidia|cuda|libnccl|cudnn'"

# --- Python / torch / repo (versions only; torch never touches CUDA here) --------------------------
run  py/interpreter.txt         sh -c "echo PYTHON=${PYTHON:-unset, so python3}; command -v $PY; readlink -f \"\$(command -v $PY)\"; $PY -c 'import sys; print(sys.executable); print(sys.prefix)'"
run  py/python_version.txt      $PY -VV
run  py/which_python.txt        sh -c "which -a python3 python pip pip3; echo VIRTUAL_ENV=$VIRTUAL_ENV"
run  py/pip_freeze.txt          $PY -m pip freeze
run  py/pip_list.txt            $PY -m pip list
run  py/torch_info.txt          env CUDA_VISIBLE_DEVICES= $PY -c "import torch, sys; print('torch', torch.__version__); print('cuda build', torch.version.cuda); print('git', torch.version.git_version); print('threads', torch.get_num_threads(), 'interop', torch.get_num_interop_threads()); print(torch.__config__.show()); print(torch.__config__.parallel_info())"
run  py/libs_info.txt           env CUDA_VISIBLE_DEVICES= $PY -c "import importlib; [print(m, getattr(importlib.import_module(m), '__version__', '?')) for m in ('transformers','safetensors','numpy','pulp','accelerate','tokenizers','huggingface_hub')]"
run  repo/git_head.txt          git -C "$REPO" log --oneline -5
run  repo/git_status.txt        git -C "$REPO" status --short
run  repo/git_branch.txt        git -C "$REPO" branch -vv

# --- live state at collection time (what is running, where the clocks sit) --------------------------
run  live/ps.txt                ps -eo pid,ppid,psr,ni,pri,cls,rtprio,pcpu,pmem,etime,cmd --sort=-pcpu
run  live/nvidia_smi_apps.txt   nvidia-smi --query-compute-apps=pid,process_name,gpu_uuid,used_memory --format=csv
run  live/loadavg.txt           cat /proc/loadavg
run  live/vmstat.txt            vmstat 1 5
run  live/mpstat.txt            mpstat -P ALL 1 3
run  live/interrupts.txt        cat /proc/interrupts
run  live/softirqs.txt          cat /proc/softirqs
run  live/schedstat.txt         cat /proc/schedstat
run  live/pressure.txt          sh -c "for f in /proc/pressure/*; do echo \"== \$f\"; cat \$f; done"

# last guard against credentials in any captured output (process lists, logs, configs)
grep -rlE 'hf_[A-Za-z0-9]{20,}|(TOKEN|SECRET|PASSWORD|API_KEY)=[^ ]+' "$OUT" 2>/dev/null | while read -r f; do
    sed -E -i.bak 's/hf_[A-Za-z0-9]{20,}/hf_REDACTED/g; s/((TOKEN|SECRET|PASSWORD|API_KEY)=)[^ ]+/\1REDACTED/g' "$f" && rm -f "$f.bak"
    echo "redacted: ${f#$OUT/}" >> "$INDEX"
done
echo "# finished $(date -u '+%Y-%m-%d %H:%M:%S UTC')" >> "$INDEX"
ok=$(awk -F' \\| ' 'NR>2 && $2==0' "$INDEX" | wc -l)
bad=$(awk -F' \\| ' 'NR>2 && $2!=0 && $2!=""' "$INDEX" | wc -l)
if ! tar czf "$OUT.tgz.partial" -C "$(dirname "$OUT")" "$(basename "$OUT")"; then
    echo "ARCHIVE FAILED (disk full?): $OUT.tgz.partial is incomplete; the folder $OUT is intact" >&2
    exit 1
fi
if ! gzip -t "$OUT.tgz.partial"; then
    echo "ARCHIVE CORRUPT: $OUT.tgz.partial failed gzip -t; the folder $OUT is intact" >&2
    exit 1
fi
mv "$OUT.tgz.partial" "$OUT.tgz" || exit 1
echo "done: $ok commands ok, $bad failed, missing or not installed (see INDEX.txt)"
ls -lh "$OUT.tgz"
