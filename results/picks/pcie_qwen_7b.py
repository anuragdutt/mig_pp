"""Qwen2.5-7B, A100-PCIE-40GB 20/10/5/5. Held-out test: frozen 2026-11-30 (probe set mig5), before any
of its measurements were read."""

SETUP = {'card': 'A100-PCIE-40GB', 'slice_gb': [20, 10, 5, 5], 'oracle': 'intra_gpu/40gb/20_10_5_5'}

# model -> (batch, microbatch) -> graph ILP v1 pick, GPipe ILP pick, probe set they were computed on
PICKS = {'qwen_7b': {(8, 4): {'graph': [21, 4, 2, 1], 'gpipe': [17, 9, 1, 1], 'probe_set': 'mig5'},
             (16, 8): {'graph': [21, 4, 2, 1], 'gpipe': [17, 9, 1, 1], 'probe_set': 'mig5'},
             (32, 16): {'graph': [21, 4, 2, 1], 'gpipe': [17, 9, 1, 1], 'probe_set': 'mig5'},
             (8, 2): {'graph': [16, 8, 3, 1], 'gpipe': [14, 8, 4, 2], 'probe_set': 'mig5'},
             (16, 4): {'graph': [16, 8, 3, 1], 'gpipe': [14, 8, 4, 2], 'probe_set': 'mig5'},
             (32, 8): {'graph': [16, 8, 3, 1], 'gpipe': [14, 8, 4, 2], 'probe_set': 'mig5'},
             (16, 2): {'graph': [15, 8, 4, 1], 'gpipe': [14, 8, 4, 2], 'probe_set': 'mig5'},
             (32, 4): {'graph': [15, 8, 4, 1], 'gpipe': [14, 8, 4, 2], 'probe_set': 'mig5'},
             (32, 2): {'graph': [14, 8, 4, 2], 'gpipe': [14, 8, 4, 2], 'probe_set': 'mig5'}}}
