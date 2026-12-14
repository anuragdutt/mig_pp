"""S2 launch measurement (s_study.sh launch): CPU launch time per decoder layer inside the running
pipeline, with trace_bench.py's per-layer timing. Its latencies are never scored.

Vicuna-13B runs on every GPU: its number is the constant v1.2 uses (SCORING.md, "S2 v1.2"). GPUs 1-3
then run their own model at the same pair, as a check that launch does not depend on the model."""

LANES = ["vicuna_13b", "llama_13b", "qwen_14b", "mistral_24b"]

ALL = {
    "vicuna_13b": {(16, 4): [[20, 11, 5, 4]], (16, 8): [[20, 11, 5, 4]]},
    "llama_13b": {(16, 4): [[20, 11, 5, 4]]},
    "qwen_14b": {(16, 4): [[24, 13, 7, 4]]},
    "mistral_24b": {(16, 4): [[19, 11, 6, 4]]},
}

LANE_JOBS = [
    [("vicuna_13b", (16, 4)), ("vicuna_13b", (16, 8))],
    [("vicuna_13b", (16, 4)), ("llama_13b", (16, 4))],
    [("vicuna_13b", (16, 4)), ("qwen_14b", (16, 4))],
    [("vicuna_13b", (16, 4)), ("mistral_24b", (16, 4))],
]
