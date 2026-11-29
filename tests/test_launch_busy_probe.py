"""Probe v7.2 (mig_pp/milp/measure_launch_busy.py), CPU smoke on a tiny Llama: the script runs end to
end, writes its JSON, and reports every method it can time without CUDA. Needs transformers
(skips without it); the CUDA parts (sleep kernel, events, kernel count) only run on the box.

    PYTHONPATH=<scratch>/pylib .venv/bin/python -m unittest tests/test_launch_busy_probe.py -v
"""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "mig_pp", "milp"), ROOT]

try:
    import transformers  # noqa: F401
    import measure_launch_busy as probe
except ImportError as e:
    probe, SKIP = None, str(e)


@unittest.skipIf(probe is None, "needs transformers")
class Smoke(unittest.TestCase):
    def test_tiny_llama_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = dict(model_type="llama", hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=4, vocab_size=128, max_position_embeddings=256,
                       rms_norm_eps=1e-6, torch_dtype="float16")
            os.makedirs(os.path.join(d, "tiny"))
            with open(os.path.join(d, "tiny", "config.json"), "w") as f:
                json.dump(cfg, f)
            out = os.path.join(d, "launch.json")
            res = probe.main(dict(models={"tiny": os.path.join(d, "tiny")}, ctxs=[16], layers=2, mb=2,
                                  windows=2, stacks=2, sm_mhz=1410, json=out))
            self.assertEqual(set(res), {"tiny_ctx16"})
            methods = res["tiny_ctx16"]["methods"]
            self.assertEqual(set(methods), {"shallow", "deep_real"})  # no CUDA: no sleep kernel
            for m in methods.values():
                self.assertGreater(m["us_per_layer"], 0)
                self.assertEqual(len(m["windows"]), 2 * 2)
            with open(out) as f:
                saved = json.load(f)
            self.assertIn("tiny_ctx16", saved["results"])


if __name__ == "__main__":
    unittest.main()
