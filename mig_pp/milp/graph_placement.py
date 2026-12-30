"""
Some terms to know before reading this

RANK: one pipeline stage = one process on one MIG slice, holding a block of consecutive decoder layers.
SPLIT: how many layers each rank holds, e.g. [22, 11, 6, 6]. The MILP picks it.
MIG SLICE: a hardware partition of the A100: memory slices of 8 (capacity + bandwidth), compute (GPC) slices of 7.
MICROBATCH: the batch cut into batch // mb equal pieces that flow through the ranks in a pipeline.
PREFILL / DECODE: prefill runs the whole prompt once; decode then generates one token per step.
KV CACHE: keys/values of earlier tokens kept on the GPU so decode need not recompute them.
ACTIVATION: the tensor a rank hands to the next rank (hidden size per token).
PINNED / SHM: page-locked host buffer (fast GPU copies) / shared-memory slot the ranks exchange data through.
D2H / H2D: copy device (GPU) to host / host to device.
HANDSHAKE / ACK: gloo messages saying "data is in SHM" / "I have read it, slot is free".
EVENT / LONGEST PATH: each step is a graph of timed events; the step time is its longest chain.


MILP layer placement for the MIG pipeline: how many decoder layers each slice holds.

Edit CONFIG in main() and run:  python3 mig_pp/milp/graph_placement.py
Needs PuLP only to solve; predict_ms() is plain Python. Torch-free.

MODEL (read off the harness code, not fit to data)
--------------------------------------------------
A run is one prefill step and then MAX_NEW_TOKENS decode steps. Steps are serial:
rank 0 cannot embed step t+1 before the last rank's next_tokens arrive. Within a step
the N microbatches pipeline across the R ranks. Each rank is one CPU thread, in this
order per step:

    rank 0  :          for k: LAUNCH(k); FLUSH(k-1)     then FLUSH(N-1), drain ACKs
    middle  : for k: RECV(k); LAUNCH(k); FLUSH(k-1)     then FLUSH(N-1), drain ACKs
    last    : for k: RECV(k); LAUNCH(k)                 then send next_tokens

    LAUNCH(k): queue rotary/embed, the layers and the clone (last rank: norm, lm_head,
               argmax) on the GPU; isend queues the D2H copy on a side stream.
    FLUSH(k) : wait for D2H(k); pinned -> SHM memcpy; gloo handshake send.
    RECV(k)  : wait for handshake k; SHM -> pinned memcpy; H2D, wait; gloo ACK send.

Publishing is ONE BEHIND: FLUSH(k-1) runs after RECV(k), so a rank hands k-1 on only
once k has arrived from upstream. That is neither a serial chain nor GPipe.

As a longest path (t_v >= t_u + w), with A = CPU holds input k, F = GPU done with k,
X = D2H(k) landed, P = FLUSH(k) done (handshake k delivered to the next rank):

    A_0(0) >= STEP;  A_0(1) >= A_0(0) + Lc_0;  A_0(k) >= P_0(k-2)
    A_s(k) >= P_{s-1}(k) + RECV_s;  A_s(k) >= cpu_s(k) + RECV_s      (s >= 1)
    F_s(k) >= A_s(k) + Cg_s;  F_s(k) >= F_s(k-1) + Cg_s;  F_s(k) >= A_s(k) + Lc_s
    X_s(k) >= F_s(k) + D_s;   X_s(k) >= X_s(k-1) + D_s
    P_s(k) >= X_s(k) + M_s + HS;  P_s(k) >= A_s(k+1) + Lc_s + M_s + HS
    END >= F_last(N-1) + TOK;  END >= A_last(N-1) + Lc_last + TOK

    Cg_s = GPU time of one microbatch on rank s  = n_s * layer_s + fixed_s
    Lc_s = CPU time to queue it                  = n_s * KERNELS * launch + fixed
    D, M = D2H and pinned->SHM of one activation; RECV = SHM->pinned + H2D + ACK
    HS = handshake send; TOK = next_tokens exchange; STEP = position_ids sync

The last decode step has no token exchange: rank 0's window closes at the final barrier,
which does not wait for the last rank's queued GPU work (END >= A_last(N-1) + Lc + BARRIER).

n_s are the integer decisions; the MILP has one variable per event and one >= per edge,
so minimizing END is the longest path for any split. Decode is sampled at a few
contexts to keep it small; predict_ms() evaluates every step.

GPU TIME FROM PROBE PRIMITIVES (constants sets written by probe_constants.py, e.g. "mig5")
-----------------------------------------------------------------------------------------
Each slice's constants hold the probe's generic primitives (GEMM, attention, KV append,
elementwise, device copy, D2H / H2D, each fixed + size / rate), and layer_s and fixed_s are
composed from them: every kernel of the layer (layer_ops.layer_ops_from_shape: the model code's
ops written out from the shape; tests/test_layer_ops_torch.py checks them against the traced code)
at its primitive's time, and the same for the per-microbatch work outside the layers (rotary,
embed, clone, norm + lm_head + argmax). KERNELS and the launches outside the layers are those
lists' kernel counts. Nothing is measured or fitted per model.

KERNEL-BOUNDARY GAP (CONFIG constants["gap_mode"] = "live")
-----------------------------------------------------------
The GPU idles between consecutive kernels while the CPU launches them. The probe measures that
gap per kernel, launched as the pipeline does, at several microbatch sizes; it is interpolated in
log(microbatch size) and added once per kernel to the GPU time.

Left out: copy engines / PCIe shared between slices, CPU cores shared between lanes, cold start
of each config (fresh processes), and anything but MIG_LOG_LEVEL=summary.

Modelling assumptions (what the model takes as given, not a description of every run):
  - the CPU runs at a constant frequency: no governor ramping is modelled. The PCIe runs used the
    performance governor; on the SXM4 box the CPU frequency was firmware-managed (no OS governor).
  - every rank runs with OMP_NUM_THREADS=1, so no PyTorch CPU thread-pool term. Most runs used 1
    thread; run 17's max blocks and P2 used default threads (oracle_v2 column omp_threads).
The GPU clock was locked in every run.
"""

import math
import os
import sys
import warnings
from functools import lru_cache
import pulp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memory_limits  # noqa: E402
import hardware_constants  # noqa: E402
import layer_ops  # noqa: E402  (torch-free unless tracing)

warnings.filterwarnings("ignore", message=".*deprecated.*")

MEMORY_SLICES = hardware_constants.MEMORY_SLICES

# Matching harness setup
SWEEP_PAIRS = [(8, 4), (8, 2), (16, 8), (16, 4), (16, 2), (32, 16), (32, 8), (32, 4),
               (32, 2), (64, 32), (64, 16), (64, 8), (64, 4), (64, 2)]

GAP_MODES = (None, "live")  # no gap term / the probe's gap launched as the pipeline does


def check_slices(slice_gb, card):
    """Raises if the card has no MIG profile of one of these sizes."""
    bad = [g for g in slice_gb if g not in MEMORY_SLICES[card]]
    if bad:
        raise KeyError(f"no MIG profile of {bad} GB on {card}")


def boundary_gap_us(prims, microbatch_size):
    """The probe's live kernel-boundary gap in us per kernel, interpolated in log(microbatch size)
    between its measured microbatch sizes (clamped at the ends)."""
    pts = sorted((int(m), r["gap_live_us_per_kernel"]) for m, r in prims["boundary_gap"].items())
    x = math.log(max(pts[0][0], min(pts[-1][0], microbatch_size)))
    gap_us = pts[-1][1]
    for (m0, g0), (m1, g1) in zip(pts, pts[1:]):
        if math.log(m0) <= x <= math.log(m1):
            gap_us = g0 + (g1 - g0) * (x - math.log(m0)) / (math.log(m1) - math.log(m0))
            break
    return gap_us


def terms(model_shape, constants, microbatch_size, context_len, is_prefill, seq_len, rank_slices):
    """Durations of one step's events, in ms: term -> (ms per layer on that rank, fixed ms).

    rank_slices: per rank, the probe primitives of its MIG slice (constants["slices"][slice GB])."""

    NUM_OF_RANKS = len(rank_slices)
    HIDDEN_SIZE = model_shape["H"]

    MICROSECONDS_TO_SECONDS = 1e-6
    SECONDS_TO_MILLISECONDS = 1e3
    MICROSECONDS_TO_MILLISECONDS = 1e-3
    # handshake_ack_us is a round trip; one direction is half
    HANDSHAKE_ACK_HALF = 0.5

    kernel_launch_time_in_seconds = constants["launch_us"] * MICROSECONDS_TO_SECONDS
    handshake_time_one_way_in_seconds = constants["handshake_ack_us"] * HANDSHAKE_ACK_HALF * MICROSECONDS_TO_SECONDS

    # decode generates one token per sequence
    tokens = microbatch_size * (seq_len if is_prefill else 1)

    bytes_per_fp16_value = 2
    activation_bytes_to_next_rank = tokens * HIDDEN_SIZE * bytes_per_fp16_value

    gap_mode = constants.get("gap_mode")

    # event name -> (ms per layer, fixed ms)
    # fixed ms - cost for communication tasks
    # ms per layer - cost for computation
    output: dict[str, tuple[float, float]] = {}

    for rank in range(NUM_OF_RANKS):
        prims = rank_slices[rank]
        if "gemm_decode_rate" not in prims:
            raise KeyError(f"rank {rank}'s slice has no probe primitives (gemm_decode_rate): "
                           "use a constants set written by probe_constants.py")

        is_first_rank = rank == 0
        is_last_rank = rank == NUM_OF_RANKS - 1

        # every kernel of the layer, and of the work outside it, composed from this slice's generic
        # primitives (layer_ops). Nothing is measured or fitted per model.
        prefill_seq = seq_len if is_prefill else None
        layer_kernels = layer_ops.layer_ops_from_shape(model_shape, microbatch_size, context_len, prefill_seq)
        layer_us, _, kernels_per_layer, _ = layer_ops.layer_us(layer_kernels, prims, loaded=True)
        gpu_seconds_per_layer = layer_us * MICROSECONDS_TO_SECONDS

        # per microbatch outside the layers: rotary on every rank, embed on the first, the clone
        # before isend on all but the last, norm + lm_head + argmax on the last
        extras = layer_ops.extras_from_shape(model_shape, microbatch_size, context_len, prefill_seq)
        roles = (["rotary"] + ["embed"] * is_first_rank + ["clone"] * (not is_last_rank)
                 + ["head"] * is_last_rank)
        fixed_us = 0.0
        extra_kernel_launches = 0
        for role in roles:
            role_us, _, role_kernels, _ = layer_ops.layer_us(extras[role], prims, loaded=True)
            fixed_us += role_us
            extra_kernel_launches += role_kernels
        fixed = fixed_us * MICROSECONDS_TO_SECONDS

        # the GPU's idle gap between consecutive kernels, once per kernel (probe v7 on)
        if gap_mode == "live" and "boundary_gap" in prims:
            gap_us = boundary_gap_us(prims, microbatch_size)
            gpu_seconds_per_layer += kernels_per_layer * gap_us * MICROSECONDS_TO_SECONDS
            fixed += extra_kernel_launches * gap_us * MICROSECONDS_TO_SECONDS

        # the activation's copies off and onto this slice (pinned host buffer)
        d2h_seconds = (prims["d2h_fixed_us"]
                       + activation_bytes_to_next_rank / prims["d2h_rate"] * 1e6) * MICROSECONDS_TO_SECONDS
        h2d_seconds = (prims["h2d_fixed_us"]
                       + activation_bytes_to_next_rank / prims["h2d_rate"] * 1e6) * MICROSECONDS_TO_SECONDS

        cpu_calls_outside_layers = (extra_kernel_launches + constants["timing_event_calls"]
                                    + constants["send_queue_calls"] * (not is_last_rank))

        if not is_last_rank:
            output[f"D{rank}"] = (0.0, d2h_seconds * SECONDS_TO_MILLISECONDS)
            # M: CPU memcpy of the activation from the pinned host buffer into the shared-memory slot
            output[f"M{rank}"] = (0.0, activation_bytes_to_next_rank / constants["memcpy_bw"] * SECONDS_TO_MILLISECONDS)

        if rank > 0:
            recv = (activation_bytes_to_next_rank / constants["shm_to_pinned_bw"]
                    + h2d_seconds
                    + kernel_launch_time_in_seconds + handshake_time_one_way_in_seconds)
            output[f"RECV{rank}"] = (0.0, recv * SECONDS_TO_MILLISECONDS)

        # Cg = GPU compute of this rank: scales with the layers it holds, plus work done once per step
        output[f"Cg{rank}"] = (gpu_seconds_per_layer * SECONDS_TO_MILLISECONDS, fixed * SECONDS_TO_MILLISECONDS)

        # Lc = CPU time to launch this rank's kernels: per layer, plus the launches outside the layers
        output[f"Lc{rank}"] = (kernels_per_layer * kernel_launch_time_in_seconds * SECONDS_TO_MILLISECONDS,
                               cpu_calls_outside_layers * kernel_launch_time_in_seconds * SECONDS_TO_MILLISECONDS)

    # Events that exist once per step and do not depend on how many layers a rank holds,
    # so the per-layer slot is 0.0.

    # HS = the sender's half of the gloo handshake/ACK that tells the next rank the data is in SHM
    output["HS"] = (0.0, handshake_time_one_way_in_seconds * SECONDS_TO_MILLISECONDS)

    # TOK = next_tokens exchange from the last rank back to rank 0: gloo send/recv plus its D2H and H2D
    token_exchange_ms = (constants["tok_roundtrip_us"] + constants["token_staging_us"]) * MICROSECONDS_TO_MILLISECONDS
    output["TOK"] = (0.0, token_exchange_ms)

    # BARRIER = gloo barrier, once after prefill (the final decode step ends at the barrier inside END)
    output["BARRIER"] = (0.0, constants["barrier_us"] * MICROSECONDS_TO_MILLISECONDS)

    # STEP = position_ids sync at the start of a decode step (prefill has none)
    step_start_ms = 0.0 if is_prefill else constants["step_start_us"] * MICROSECONDS_TO_MILLISECONDS
    output["STEP"] = (0.0, step_start_ms)

    return output


def rank_of(term):
    """Cg3 -> 3, Lc0 -> 0; None for terms that do not scale with a layer count."""
    return int(term[2:]) if term[:2] in ("Cg", "Lc") else None


# ---------------------------------------------------------------------------
# one step as a longest-path graph
# ---------------------------------------------------------------------------
@lru_cache(maxsize=None)
def step_graph(num_ranks, num_microbatches, sink):
    """(edges, order): edges are (source, target, edge_terms) meaning
    t_target >= t_source + sum(edge_terms); order is a topological order of the nodes
    ('S' is time 0, 'END' is the step's end).
    Node tags: A = CPU holds input k, F = GPU done with k, X = D2H(k) landed,
    P = FLUSH(k) done (handshake k delivered to the next rank)."""
    edges = []

    def add_edge(source, target, *edge_terms):
        edges.append((source, target, edge_terms))

    for rank in range(num_ranks):
        is_last_rank = rank == num_ranks - 1
        cpu_launch_term, gpu_compute_term = f"Lc{rank}", f"Cg{rank}"
        for k in range(num_microbatches):
            cpu_node, gpu_node = ("A", rank, k), ("F", rank, k)
            if rank == 0:
                if k == 0:
                    add_edge("S", cpu_node, "STEP")
                elif k == 1:
                    add_edge(("A", 0, 0), cpu_node, cpu_launch_term)  # no FLUSH between LAUNCH(0) and LAUNCH(1)
                else:
                    add_edge(("P", 0, k - 2), cpu_node)  # LAUNCH(k) follows FLUSH(k-2)
            else:
                recv_term = f"RECV{rank}"
                add_edge(("P", rank - 1, k), cpu_node, recv_term)  # handshake k arrives, then memcpy + H2D + ACK
                if k == 0:
                    add_edge("S", cpu_node, recv_term)
                elif k == 1 or is_last_rank:
                    add_edge(("A", rank, k - 1), cpu_node, cpu_launch_term, recv_term)
                else:
                    add_edge(("P", rank, k - 2), cpu_node, recv_term)
            add_edge(cpu_node, gpu_node, gpu_compute_term)  # GPU computes k
            add_edge(cpu_node, gpu_node, cpu_launch_term)  # cannot finish before its last kernel is queued
            if k > 0:
                add_edge(("F", rank, k - 1), gpu_node, gpu_compute_term)  # in-order stream
            if is_last_rank:
                continue
            d2h_node, flush_node = ("X", rank, k), ("P", rank, k)
            add_edge(gpu_node, d2h_node, f"D{rank}")  # D2H waits for compute k
            if k > 0:
                add_edge(("X", rank, k - 1), d2h_node, f"D{rank}")
            add_edge(d2h_node, flush_node, f"M{rank}", "HS")  # FLUSH(k): wait for D2H, memcpy, handshake
            if k > 0:
                add_edge(("P", rank, k - 1), flush_node, f"M{rank}", "HS")  # flushes run in order
            if k < num_microbatches - 1:
                add_edge(("A", rank, k + 1), flush_node, cpu_launch_term, f"M{rank}", "HS")  # FLUSH(k) runs after LAUNCH(k+1)
            else:
                add_edge(cpu_node, flush_node, cpu_launch_term, f"M{rank}", "HS")
    last_cpu_node = ("A", num_ranks - 1, num_microbatches - 1)
    last_gpu_node = ("F", num_ranks - 1, num_microbatches - 1)
    if sink == "token":
        add_edge(last_gpu_node, "END", "TOK")  # the token D2H waits for the GPU
        add_edge(last_cpu_node, "END", f"Lc{num_ranks - 1}", "TOK")
    else:  # final decode step: straight to the barrier
        add_edge(last_cpu_node, "END", f"Lc{num_ranks - 1}", "BARRIER")

    phase = {"A": 0.0, "F": 0.3, "X": 0.6, "P": 2.5}
    nodes = {target for _, target, _ in edges}
    order = sorted(nodes, key=lambda node: (num_ranks, 0.0) if node == "END"
                   else (node[1], 2 * node[2] + phase[node[0]]))
    return tuple(edges), tuple(order)


@lru_cache(maxsize=None)
def _compiled(edges, order):
    """Per node in topological order, its (source, edge terms) predecessors."""
    predecessors = {}
    for source, target, edge_terms in edges:
        predecessors.setdefault(target, []).append((source, edge_terms))
    return tuple((node, tuple(predecessors[node])) for node in order)


def event_times(edges, order, term_ms):
    """Every event's earliest time (ms) given term_ms[term]: the schedule the program order runs,
    each event as soon as all its predecessors allow."""
    event_time = {"S": 0.0}
    for node, predecessors in _compiled(edges, order):
        event_time[node] = max(event_time[source] + sum(term_ms[term] for term in edge_terms)
                               for source, edge_terms in predecessors)
    return event_time


def longest_path(edges, order, term_ms):
    """Time of END given term_ms[term] in ms."""
    return event_times(edges, order, term_ms)["END"]


def step_groups(prompt_len, max_new_tokens, num_decode_samples):
    """(weight, context_len, is_prefill, sink) per step group. Decode step t sees
    prompt_len + t - 1 cached tokens. num_decode_samples=None keeps every step; else the
    max_new_tokens-1 regular decode steps become that many equal ranges, each at its
    midpoint context."""
    groups = [(1.0, prompt_len, True, "token")]
    regular_steps = list(range(1, max_new_tokens))
    if regular_steps:
        num_ranges = (len(regular_steps) if num_decode_samples is None
                      else min(num_decode_samples, len(regular_steps)))
        for j in range(num_ranges):
            first_step = regular_steps[len(regular_steps) * j // num_ranges]
            last_step = regular_steps[len(regular_steps) * (j + 1) // num_ranges - 1]
            groups.append((last_step - first_step + 1.0,
                           prompt_len + (first_step + last_step) / 2 - 1, False, "token"))
    groups.append((1.0, prompt_len + max_new_tokens - 1, False, "last"))
    return groups


def prepare(config, batch_size, microbatch_size, num_decode_samples):
    """Everything about a (batch, microbatch) pair that does not depend on the split."""
    check_slices(config["slice_gb"], config["card"])
    if config["constants"].get("gap_mode") not in GAP_MODES:
        raise ValueError(f"gap_mode must be one of {GAP_MODES}")
    if "clock" in config:  # the CPU clock model was removed; an ignored setting would mislead
        raise ValueError("config['clock'] is not supported: the model assumes a constant CPU frequency")

    model_shape = memory_limits.REFERENCE_SHAPES[config["model"]]

    num_microbatches = batch_size // microbatch_size

    groups = step_groups(config["seq_len"], config["max_new_tokens"], num_decode_samples)

    # probe primitives of each rank's slice (keyed by slice GB)
    rank_slices = [config["constants"]["slices"][gb] for gb in config["slice_gb"]]

    steps = []
    for weight, context_len, is_prefill, sink in groups:
        # weight = how many real steps this group stands for; sink = which event ends the step
        step_terms = terms(model_shape, config["constants"], microbatch_size, context_len, is_prefill,
                           config["seq_len"], rank_slices)

        graph = step_graph(len(rank_slices), num_microbatches, sink)

        steps.append((weight, step_terms, graph))
    return steps


def term_ms_for(layer_split, step_terms):
    """Every term of one step in ms for this split."""
    term_ms = {}
    for name, (per_layer_ms, fixed_ms) in step_terms.items():
        rank = rank_of(name)
        term_ms[name] = per_layer_ms * layer_split[rank] + fixed_ms if rank is not None else fixed_ms
    return term_ms


def evaluate(layer_split, steps, config):
    """Latency of a split in ms, summed over the prepared steps.

    The question the whole file answers: which layer split runs fastest? This function is
    the scorer. It takes one candidate layer_split (layers per rank, e.g. [22, 11, 6, 6])
    and the steps from prepare() (the durations and graph, which do not depend on the split)
    and returns the predicted latency of the full run in ms.

    For each step group it turns the per-layer and fixed durations into milliseconds for this
    split, takes the longest path through the graph for the step time, and adds it to the
    total weighted by how many real steps the group stands for.

    Callers: predict_ms (every step), brute_force (scores every split, to check the MILP).
    The MILP in optimize_placement builds the same sum as constraints so the solver finds
    the best split without scoring each one.
    """

    # Initial Overhead: the barrier after prefill (dist.barrier())
    total = config["constants"]["barrier_us"] * 1e-3

    for weight, step_terms, (edges, order) in steps:
        total += weight * longest_path(edges, order, term_ms_for(layer_split, step_terms))

    return total


def predict_ms(config, layer_split, batch_size, microbatch_size):
    """total_latency_ms the model predicts for a split, every decode step evaluated."""
    return evaluate(layer_split, prepare(config, batch_size, microbatch_size, None), config)


def layer_bounds(config, batch_size, microbatch_size):
    """(lower, upper) layers per rank: >= 1 on every rank but the last (config
    min_last_rank_layers on the last), at most what fits in the slice's memory."""

    model_shape = memory_limits.REFERENCE_SHAPES[config["model"]]
    num_ranks = len(config["slice_gb"])

    memory_model = memory_limits.MemoryModel(model_shape, config["seq_len"], config["max_new_tokens"])

    available_memory_per_rank_mib = memory_limits.slice_mibs(config["slice_gb"])

    upper_bounds_of_layers_per_rank = []
    for rank, cap_mib in enumerate(available_memory_per_rank_mib):
        fits = memory_model.max_layers_that_can_fit(rank, num_ranks, batch_size, microbatch_size, cap_mib)
        upper_bounds_of_layers_per_rank.append(min(model_shape["L"], fits))

    lower_bounds_of_layers_per_rank = [1] * (num_ranks - 1) + [config["min_last_rank_layers"]]

    if (any(lower_bound > upper_bound for lower_bound, upper_bound
            in zip(lower_bounds_of_layers_per_rank, upper_bounds_of_layers_per_rank))
            or not sum(lower_bounds_of_layers_per_rank) <= model_shape["L"] <= sum(upper_bounds_of_layers_per_rank)):
        raise ValueError(f"no split of {model_shape['L']} layers fits: "
                         f"{lower_bounds_of_layers_per_rank}..{upper_bounds_of_layers_per_rank}")

    return lower_bounds_of_layers_per_rank, upper_bounds_of_layers_per_rank


def all_splits(total_layers, lower, upper):
    """Every split of total_layers layers within the bounds."""
    splits = []

    def place_layers(rank, layers_so_far, layers_left):
        if rank == len(lower) - 1:
            if lower[rank] <= layers_left <= upper[rank]:
                splits.append(layers_so_far + [layers_left])
            return
        for layers in range(lower[rank], min(upper[rank], layers_left) + 1):
            place_layers(rank + 1, layers_so_far + [layers], layers_left - layers)

    place_layers(0, [], total_layers)
    return splits


def optimize_placement(config, batch_size, microbatch_size):
    """(split, objective_ms) minimizing latency at one (batch, microbatch) pair. The best
    split depends on microbatch_size: more microbatches shift it towards balanced stages."""

    model_shape = memory_limits.REFERENCE_SHAPES[config["model"]]
    lower, upper = layer_bounds(config, batch_size, microbatch_size)

    steps = prepare(config, batch_size, microbatch_size, config["samples"])
    num_ranks = len(lower)

    problem = pulp.LpProblem("layer_placement", pulp.LpMinimize)
    layers_on_rank = [pulp.LpVariable(f"n{rank}", lower[rank], upper[rank], "Integer")
                      for rank in range(num_ranks)]
    problem += pulp.lpSum(layers_on_rank) == model_shape["L"]

    objective = [config["constants"]["barrier_us"] * 1e-3]

    for group_index, (weight, step_terms, (edges, order)) in enumerate(steps):
        event_time = {node: pulp.LpVariable(f"t{group_index}_{i}", 0) for i, node in enumerate(order)}

        for source, target, edge_terms in edges:
            duration = sum(step_terms[term][1] for term in edge_terms)  # fixed part
            duration += pulp.lpSum(step_terms[term][0] * layers_on_rank[rank_of(term)]
                                   for term in edge_terms if rank_of(term) is not None)
            problem += event_time[target] >= duration + (event_time[source] if source != "S" else 0)

        objective.append(weight * event_time["END"])

    problem += pulp.lpSum(objective)

    problem.solve(pulp.PULP_CBC_CMD(msg=False))

    if pulp.LpStatus[problem.status] != "Optimal":
        raise RuntimeError(f"solver status {pulp.LpStatus[problem.status]}")

    return [int(round(variable.value())) for variable in layers_on_rank], pulp.value(problem.objective)


def brute_force(config, batch_size, microbatch_size):
    """(split, objective_ms, splits tried): the same objective over every split. The check
    that the MILP is exact."""
    lower, upper = layer_bounds(config, batch_size, microbatch_size)
    steps = prepare(config, batch_size, microbatch_size, config["samples"])
    splits = all_splits(memory_limits.REFERENCE_SHAPES[config["model"]]["L"], lower, upper)
    best = min(splits, key=lambda candidate: evaluate(candidate, steps, config))
    return best, evaluate(best, steps, config), len(splits)


# ---------------------------------------------------------------------------
def main():
    constants = {k: v for k, v in hardware_constants.CONSTANTS["mig5"].items()}
    constants["gap_mode"] = "live"
    CONFIG = dict(
        model="vicuna_7b",  # key of memory_limits.REFERENCE_SHAPES
        slice_gb=[20, 10, 5, 5],  # rank order
        card="A100-40GB",  # or "A100-80GB"
        pairs=SWEEP_PAIRS[:9],  # (batch, microbatch)
        seq_len=64,
        max_new_tokens=512,
        samples=8,  # decode contexts inside the MILP; predict_ms uses every step
        min_last_rank_layers=1,  # 0 allows a last rank with only norm + lm_head
        check=False,  # also run the brute force over every split (slow)
        constants=constants,  # a probe set (hardware_constants.py) + gap_mode
    )

    print(f"{CONFIG['model']} on {CONFIG['slice_gb']} ({CONFIG['card']})")

    for batch_size, microbatch_size in CONFIG["pairs"]:
        layer_split, _ = optimize_placement(CONFIG, batch_size, microbatch_size)

        line = (f"B{batch_size:<3d} mb{microbatch_size:<3d} N={batch_size // microbatch_size:<3d} -> {layer_split}  "
                f"predicted {predict_ms(CONFIG, layer_split, batch_size, microbatch_size) / 1000:8.2f} s")

        if CONFIG["check"]:
            best, _, tried = brute_force(CONFIG, batch_size, microbatch_size)
            line += f"  | brute force over {tried}: {best}"

        print(line)


if __name__ == "__main__":
    main()
