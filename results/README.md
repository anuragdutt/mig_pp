# results/

How the paper's numbers are produced from the measurements in `oracle_v2/`.

| File | What it is |
|---|---|
| `picks/*.py` | The frozen picks, as data: per model and (batch, microbatch) pair, the graph ILP (v1) pick, the GPipe ILP pick and the probe set they were computed on. Each file's docstring says when its picks were frozen, relative to when its measurements were read. |
| `freeze.py` | Recomputes every pick in `picks/` with the ILPs (`mig_pp/milp/`) and checks it is unchanged. Reads no measurement. Needs PuLP < 3. |
| `score.py` | Scores the picks against `oracle_v2/`: per pair, the regret of v1, the GPipe ILP and the rule baselines (even, GPC 3:2:1:1, memory 4:2:1:1); then the regret distributions and whether each pair's best split is a verified local optimum. Torch- and PuLP-free. |

| Picks file | Setup | Pairs | Role |
|---|---|---|---|
| `sxm4_s1.py` | A100-SXM4-80GB 40/20/10/10, 4 models | 56 | frozen before any S1 data |
| `sxm4_fresh.py` | same, batch 24 / 48 | 24 | pairs never measured before; frozen first |
| `pcie_mistral_7b.py` | A100-PCIE-40GB 20/10/5/5 | 9 | blind test |
| `pcie_qwen_7b.py` | same | 9 | held-out test |
| `pcie_vicuna_7b.py` | same | 9 | development model (not a test) |
| `pcie_llama_7b.py` | same | 9 (8 measured) | incomplete: (32,4) never measured; reported, not a test |

Caveat, memory model: the ILP's split space comes from `memory_limits.py`, whose two constants
(context overhead 250 MiB, KV slack 1.10) were fitted to the ok/OOM status of a separate 938-config
Vicuna-7B sweep (`memory_calibration_vicuna_7b_9_28.csv`), not measured by a probe. They are the only
ILP constants fitted to end-to-end benchmark outcomes (the latency constants come from theory or are
fitted to generic probe measurements), and they never saw latency. Every v1 pick is unchanged for
overhead 0-500 MiB at slack 1.00-1.10, and at slack 1.20 with overhead 0; at slack 1.20 with overhead
250 or 500 MiB one of 116 picks moves by a layer. The verified local-optimum count (99 / 115) does not
change under any of these. Details in the `memory_limits.py` docstring.

Regret = the pick's measured latency (median over its runs) / the fastest measured split's - 1. It is a lower
bound: the true best can only be faster.

Only frozen v1 and the GPipe ILP are kept here. The other ILP versions tested along the way (S2's
control 1 / control 2 / v1.1 / v1.2, S1's v2), their pick generators, the split lists and run drivers of
every measurement campaign, and the scorers that read the raw run exports are in the history:
tag `paper-v1-frozen` (the code the paper's picks came from) and commit `1a2d0d3` (the last commit with
all of them, after `oracle_v2/` was rebuilt). Their full record is `mig_pp/milp/SCORING.md` at those commits;
the tests, their pre-registrations and the headline tables are summarized in `docs/results.md`.

To re-measure a campaign, take its split lists and run drivers from that commit: the default sweep in
`parallel_config.py` / `layer_limits.py` is a template for new runs and does not cover every frozen pick.

```
.venv/bin/python results/score.py                          # every table
PYTHONPATH=<pulplib> .venv/bin/python results/freeze.py    # the picks reproduce
.venv/bin/python -m unittest tests/test_results.py -v      # both, against the published numbers
```
