"""
Probe v7.2 (written 2026-11-28; standalone, not part of the v7.1 CPU / MIG probes): CPU time to launch
a decode layer stack with a shallow vs a deep GPU queue. Question (problems.md, Mistral-7B (32,8)):
the probes measure 0.75-0.77 ms per layer, the pipeline runs at ~0.64-0.67; the probes launch while
the GPU nearly keeps up (shallow queue), the pipeline a microbatch or more ahead of a busy GPU.

Per model and context, c["layers"] distinct decoder layers (random weights, own cache), one decode
microbatch of c["mb"], timed as the harness calls them (forward_through_layers; one call / layers),
methods alternating per window:
  shallow     synchronize, then the timed stack: the queue is empty at the start (v7.1's harness way)
  deep_sleep  synchronize, a sleep kernel long enough to outlast the launches, then the timed stack:
              every launch goes into a non-empty queue (deep_ok: the sleep was still running when the
              CPU finished launching)
  deep_real   synchronize, the same stack once untimed, then the timed stack: the GPU works through
              real kernels while the CPU launches (as rank 0 a microbatch ahead; deep_ok likewise)
CPU wall time only. Nothing the ILP reads changes: it keeps launch_us from the v7.1 CPU probe.

Run on the box under the main condition through clock_study.sh --launch-probe (CUDA_VISIBLE_DEVICES =
one MIG slice, NUMA-pinned, performance + GPU locked + 1 thread); writes constants_launch_v72.json.
On a machine without CUDA it runs shallow and deep_real only (a smoke test).
"""

import json
import os
import statistics
import sys
import time

import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)),
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]
import measure_common as mc  # noqa: E402


def stack_us(c, model_path, ctx):
    """{method: dict(us_per_layer, us_per_kernel, cpu_khz_median, deep_ok, windows)} for one model and ctx."""
    cuda = torch.cuda.is_available()
    mc.DEVICE = "cuda" if cuda else "cpu"
    layers, rotary, hidden = mc.load_layers(model_path, c["layers"])
    n, mb = len(layers), c["mb"]
    cache = mc.stack_cache(layers, rotary, hidden, mb, ctx)
    ftl = mc.harness_forward()
    h = torch.randn(mb, 1, hidden, dtype=torch.float16, device=mc.DEVICE)
    emb = rotary(h, torch.full((mb, 1), ctx, dtype=torch.long, device=mc.DEVICE))

    def stack():
        if ftl is not None:
            ftl(layers, h, emb, None, cache)
        else:
            x = h
            for layer in layers:
                x = mc.layer_forward(layer, x, emb, cache)

    sync = torch.cuda.synchronize if cuda else (lambda: None)
    with torch.no_grad():
        kpl, _ = mc.kernels(lambda: mc.layer_forward(layers[0], h, emb, cache)) if cuda else (None, None)
        for _ in range(3):
            stack()
        sync()
        t0 = time.perf_counter()
        stack()
        launch_s = time.perf_counter() - t0
        sync()
    cycles = int(max(3 * launch_s, 0.005) * c["sm_mhz"] * 1e6)  # outlasts the launches ~3x
    methods = ["shallow", "deep_sleep", "deep_real"] if cuda else ["shallow", "deep_real"]
    rows = {m: [] for m in methods}
    with torch.no_grad():
        for w in range(c["windows"]):
            for m in methods:
                for _ in range(c["stacks"]):
                    sync()
                    marker = None
                    if m == "deep_sleep":
                        torch.cuda._sleep(cycles)
                    elif m == "deep_real":
                        stack()
                    if cuda and m != "shallow":
                        marker = torch.cuda.Event()
                        marker.record()  # completes when the GPU has worked through what was queued first
                    cpu = mc.current_cpu()
                    k0 = mc.cpu_khz(cpu)
                    t0 = time.perf_counter()
                    stack()
                    us = (time.perf_counter() - t0) / n * 1e6
                    deep_ok = (not marker.query()) if marker is not None else None
                    k1 = mc.cpu_khz(mc.current_cpu())
                    rows[m].append(dict(window=w, us_per_layer=us, deep_ok=deep_ok,
                                        cpu_khz=[k for k in (k0, k1) if k is not None]))
                sync()
    out = {}
    for m, rs in rows.items():
        us = statistics.median(r["us_per_layer"] for r in rs)
        khz = [k for r in rs for k in r["cpu_khz"]]
        ok = [r["deep_ok"] for r in rs if r["deep_ok"] is not None]
        out[m] = dict(us_per_layer=us, us_per_kernel=us / kpl if kpl else None,
                      cpu_khz_median=statistics.median(khz) if khz else None,
                      deep_ok=(sum(ok) / len(ok)) if ok else None, windows=rs)
    del layers, cache
    if cuda:
        torch.cuda.empty_cache()
    return out, kpl


def main(config=None):
    CONFIG = config or dict(
        # config.json only (random weights); Mistral's HF repo is gated: its local copy on the box
        models={"vicuna_7b": "lmsys/vicuna-7b-v1.5", "mistral_7b": "~/models/Mistral-7B-Instruct-v0.3"},
        ctxs=[64, 320],  # v7.1 timed ctx 64; a run's decode steps span 64-576
        layers=8,  # distinct layers in the stack (~0.4 GB each for 7B), as v7.1's harness_launch_us
        mb=8,
        windows=5,  # windows per method, methods alternating
        stacks=10,  # timed stacks per window and method
        sm_mhz=1410,  # sizes the sleep kernel (GPU locked at max under the main condition)
        json="constants_launch_v72.json",
    )
    c = CONFIG
    if os.environ.get("LAUNCH_MODELS"):  # "key=path,key=path" (s_study.sh probes: the S models' local configs)
        c = dict(c, models=dict(kv.split("=", 1) for kv in os.environ["LAUNCH_MODELS"].split(",")))
    host = mc.host_info()
    print("host: " + ", ".join(f"{k} {v}" for k, v in host.items()))
    res = {}
    for key, path in c["models"].items():
        for ctx in c["ctxs"]:
            r, kpl = stack_us(c, path, ctx)
            res[f"{key}_ctx{ctx}"] = dict(methods=r, kernels_per_layer=kpl, model=key, ctx=ctx)
            base = r["shallow"]["us_per_layer"]
            print(f"{key} ctx {ctx} ({kpl} kernels per layer): " + "; ".join(
                f"{m} {v['us_per_layer']:.1f} us/layer ({100 * (v['us_per_layer'] / base - 1):+.1f}% vs shallow"
                + (f", deep in {100 * v['deep_ok']:.0f}% of stacks" if v["deep_ok"] is not None else "") + ")"
                for m, v in r.items()), flush=True)
    with open(c["json"], "w") as f:
        json.dump(dict(host=host, config={k: v for k, v in c.items() if k != "json"}, results=res), f, indent=1)
    print(f"wrote {c['json']}")
    return res


if __name__ == "__main__":
    main()
