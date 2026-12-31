"""
Build the oracle CSVs from the exported run folders (~/Desktop/AP/logs): every measured config of the
run condition used for the results (GPU SM clock locked at its maximum, OMP_NUM_THREADS as in the
omp_threads column), one CSV per model under <layout>/<family>/<model>.csv, one row per measured
run of a split. CPU clock: on the A100-PCIE-40GB boxes (mig3 / mig4 / mig5) the Linux cpufreq governor set to `performance`; on the
A100-SXM4-80GB box (mig-s-1) the OS exposes no cpufreq governor (CPU frequency is managed by the
platform firmware), so nothing is set there.

Columns: the benchmark's own (mig_benchmark_results.csv), then
  box          the machine the run was on (mig3 / mig4 / mig5: A100-PCIE-40GB; mig-s-1: A100-SXM4-80GB)
  gpu          GPU index on that box
  run_id       the run directory (runs/<run_id>) inside the export
  stage        which measurement pass the row comes from
  omp_threads  "1" (OMP_NUM_THREADS=1 per rank) or "default" (torch's default thread pool)

Repeats of a split are separate rows: take the median of total_latency_ms over a split's rows with
status "ok". Which runs are read is the SELECT list below: an export folder and a regex on the step
names of its investigation_runs.txt (manifests are cumulative, so a matched step's run directory may
be in an earlier export instead); every matched step must be found in one of the exports. A job directory without results is
listed (not started, or stopped before its first row); one with finished_at and no results stops
the build.

Edit CONFIG in main(), then:  python3 oracle_v2/build_oracle.py
"""

import csv
import glob
import json
import os
import re

# (export folder, step-name regex, stage, box, omp_threads)
SELECT = [
    # A100-PCIE-40GB, 20/10/5/5
    ("mig3_run17c", r"^clock_blk0[23]_max_b(8_mb4|16_mb8|16_mb4|8_mb2)$", "run17", "mig3", "default"),
    ("mig3_run17c", r"^clock_blk05_max_b(32_mb8|16_mb2|32_mb4)$", "run17", "mig3", "default"),
    ("mig4_p2_5_clock", r"^clock_blk01_max_b32_mb2$", "p2", "mig4", "default"),
    ("mig5_p3_runA", r"^clock_blk0[13]_max-t1_", "runA", "mig5", "1"),
    ("mig5_p3_vicuna_topup", r"^vicuna7b_vtop_clock_blk0[12]_max-t1_", "vicuna_topup", "mig5", "1"),
    ("mig5_p3_runB_step1", r"^mistral7b_clock_blk01_max-t1_", "runB_step1", "mig5", "1"),
    ("mig5_p3_runB_step2", r"^mistral7b_s2_clock_blk01_max-t1_", "runB_step2", "mig5", "1"),
    ("mig5_p3_runB_step3", r"^mistral7b_s3_clock_blk01_max-t1_", "runB_step3", "mig5", "1"),
    ("mig5_p3_runB_step3b", r"^mistral7b_s3b_clock_blk01_max-t1_", "runB_step3b", "mig5", "1"),
    ("mig5_p3_runB_post", r"^mistral7b_post_clock_blk01_max-t1_", "runB_post", "mig5", "1"),
    ("mig5_p3_qwen_step1", r"^qwen7b_s1_clock_blk01_max-t1_", "qwen_step1", "mig5", "1"),
    ("mig5_p3_qwen_step2", r"^qwen7b_s2_clock_blk01_max-t1_", "qwen_step2", "mig5", "1"),
    ("mig5_p3_qwen_step3", r"^qwen7b_s3_clock_blk01_max-t1_", "qwen_step3", "mig5", "1"),
    ("mig5_p3_llama_step1a", r"^llama7b_s1_clock_blk01_max-t1_", "llama_step1", "mig5", "1"),
    ("mig5_p3_llama_step1b", r"^llama7b_s1_clock_blk01_max-t1_", "llama_step1", "mig5", "1"),
    # A100-SXM4-80GB, 40/20/10/10
    ("s1_stageA", r"^s1_stageA$", "s1_stageA", "mig-s-1", "1"),
    ("s1_stageB", r"^s1_stageB$", "s1_stageB", "mig-s-1", "1"),
    ("s1_repeat", r"^s1_repeat$", "s1_repeat", "mig-s-1", "1"),
    ("s2_fresh24", r"^s1_fresh24$", "s2_fresh24", "mig-s-1", "1"),
    ("s2_run2", r"^s1_run2$", "s2_run2", "mig-s-1", "1"),
]

# model key -> (family folder, file name)
MODELS = {
    "vicuna_7b": ("vicuna", "vicuna_7b"), "mistral_7b": ("mistral", "mistral_7b"),
    "qwen_7b": ("qwen", "qwen_7b"), "llama_7b": ("llama", "llama_7b"),
    "vicuna_13b": ("vicuna", "vicuna_13b"), "llama_13b": ("llama", "llama_13b"),
    "qwen_14b": ("qwen", "qwen_14b"), "mistral_24b": ("mistral", "mistral_24b"),
}

EXTRA = ["box", "gpu", "run_id", "stage", "omp_threads"]


def manifest_steps(export_dir, pattern):
    """[(step, run dir)] of the manifest lines whose step matches pattern (comments skipped)."""
    out = []
    with open(os.path.join(export_dir, "investigation_runs.txt")) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2 and not line.startswith("#") and re.search(pattern, parts[0]):
                out.append((parts[0], parts[1]))
    return out


def layout_dir(slice_gb):
    card = "80gb" if slice_gb[0] == 40 else "40gb"
    return os.path.join("intra_gpu", card, "_".join(str(s) for s in slice_gb))


def collect(logs):
    """({output path: (header, [rows])}, [(stage, job dir, why skipped)]) over every SELECT entry;
    each job directory read once."""
    out, seen, read, missing, skipped = {}, set(), set(), {}, []
    for export, pattern, stage, box, threads in SELECT:
        export_dir = os.path.join(logs, export)
        steps = manifest_steps(export_dir, pattern)
        if not steps:
            raise SystemExit(f"{export}: no step matches {pattern}")
        for step, run_rel in steps:
            run_dir = os.path.join(export_dir, run_rel)
            run_id = os.path.basename(run_rel)
            if not os.path.isdir(run_dir):
                missing[(box, run_id)] = f"{export}: step {step}: {run_rel}"
                continue
            read.add((box, run_id))
            # glob skips the macOS "Icon" files: only gpu*/<job>/job.json
            for job_json in sorted(glob.glob(os.path.join(run_dir, "gpu*", "*", "job.json"))):
                job_dir = os.path.dirname(job_json)
                key = (box, run_id, os.path.relpath(job_dir, run_dir))
                results = os.path.join(job_dir, "mig_benchmark_results.csv")
                if key in seen:
                    continue
                seen.add(key)
                if not os.path.exists(results):
                    if os.path.exists(os.path.join(job_dir, "finished_at")):
                        raise SystemExit(f"{job_dir}: finished_at but no mig_benchmark_results.csv")
                    why = ("stopped before its first row" if os.path.exists(os.path.join(job_dir, "started_at"))
                           else "not started")
                    skipped.append((stage, os.path.relpath(job_dir, logs), why))
                    continue
                with open(job_json) as f:
                    job = json.load(f)
                model = job.get("model_key") or os.path.basename(job_dir).split("_", 1)[1]
                family, name = MODELS[model]
                path = os.path.join(layout_dir(job["slice_gb"]), family, name + ".csv")
                gpu = os.path.basename(os.path.dirname(job_dir))[len("gpu"):]
                with open(results) as f:
                    reader = csv.DictReader(f)
                    header, rows = out.setdefault(path, (list(reader.fieldnames), []))
                    if list(reader.fieldnames) != header:
                        raise SystemExit(f"{results}: columns differ from the other runs of {path}")
                    for r in reader:
                        r.update(box=box, gpu=gpu, run_id=run_id, stage=stage, omp_threads=threads)
                        rows.append(r)
    lost = [where for key, where in missing.items() if key not in read]
    if lost:
        raise SystemExit("run directories in no export:\n  " + "\n  ".join(lost))
    return out, skipped


def main():
    CONFIG = dict(
        logs=os.path.expanduser("~/Desktop/AP/logs"),
        out=os.path.dirname(os.path.abspath(__file__)),  # oracle_v2/
    )
    data, skipped = collect(CONFIG["logs"])
    for path, (header, rows) in sorted(data.items()):
        full = os.path.join(CONFIG["out"], path)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=header + EXTRA)
            w.writeheader()
            w.writerows(rows)
        ok = sum(r["status"] == "ok" for r in rows)
        pairs = len({(r["batch_size"], r["microbatch_size"]) for r in rows})
        print(f"{path}: {len(rows)} rows ({ok} ok), {pairs} pairs")
    print(f"\njob directories without results ({len(skipped)}):")
    for stage, job_dir, why in skipped:
        print(f"  {stage:12} {job_dir}  ({why})")


if __name__ == "__main__":
    main()
