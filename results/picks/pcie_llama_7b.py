"""Llama-2-7B, A100-PCIE-40GB 20/10/5/5. Frozen 2026-12-02 (probe set mig5), before any of its
measurements were read. INCOMPLETE: (32,4) was never measured, so this model is not scored as a test."""

SETUP = {'card': 'A100-PCIE-40GB', 'slice_gb': [20, 10, 5, 5], 'oracle': 'intra_gpu/40gb/20_10_5_5'}

# model -> (batch, microbatch) -> graph ILP v1 pick, GPipe ILP pick, probe set they were computed on
PICKS = {'llama_7b': {(8, 4): {'graph': [27, 3, 1, 1], 'gpipe': [20, 10, 1, 1], 'probe_set': 'mig5'},
              (16, 8): {'graph': [23, 6, 2, 1], 'gpipe': [20, 10, 1, 1], 'probe_set': 'mig5'},
              (32, 16): {'graph': [23, 6, 2, 1], 'gpipe': [20, 10, 1, 1], 'probe_set': 'mig5'},
              (8, 2): {'graph': [19, 9, 3, 1], 'gpipe': [18, 10, 3, 1], 'probe_set': 'mig5'},
              (16, 4): {'graph': [19, 9, 3, 1], 'gpipe': [16, 9, 3, 4], 'probe_set': 'mig5'},
              (32, 8): {'graph': [19, 9, 3, 1], 'gpipe': [18, 10, 1, 3], 'probe_set': 'mig5'},
              (16, 2): {'graph': [16, 9, 4, 3], 'gpipe': [16, 9, 3, 4], 'probe_set': 'mig5'},
              (32, 4): {'graph': [17, 9, 4, 2], 'gpipe': [16, 9, 3, 4], 'probe_set': 'mig5'},
              (32, 2): {'graph': [16, 9, 4, 3], 'gpipe': [16, 9, 4, 3], 'probe_set': 'mig5'}}}
