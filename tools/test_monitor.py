# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""monitor.py: the terminal monitor draws this PC and its helpers from GET /metrics."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import monitor  # noqa: E402

GIB = 1 << 30


class Screen(unittest.TestCase):
    def test_this_pc_and_helpers(self):
        d = {"engine": {"model": "m"}, "live": {"state": "idle"},
             "hardware": {"cpu": 10, "ram_used": 16 * GIB, "ram_total": 32 * GIB,
                          "gpus": [{"index": 0, "name": "Card", "roles": ["text"], "util": 50,
                                    "mem_used": 8 * GIB, "mem_total": 16 * GIB, "temp": 60, "power": 200}]},
             "hardware_static": {"cpu_name": "Proc"},
             "helpers": [{"address": "10.0.0.2:5555", "local": False, "age_s": 1, "cpu_pct": 33.3,
                          "ram_used": 16 * GIB, "ram_total": 64 * GIB, "gpu_name": "Other", "gpu_util": 20},
                         {"address": "127.0.0.1:5556", "local": True, "age_s": 12, "cpu_pct": 3}]}
        s = monitor.screen(d, "here")
        self.assertIn("This PC  Proc", s)
        self.assertIn("GPU 0  Card  (text)", s)
        self.assertIn("8.0 / 16.0 GiB", s)
        self.assertIn("Helper PC  10.0.0.2:5555", s)
        self.assertIn("16.0 / 64.0 GiB", s)
        self.assertIn("This PC's other GPU  127.0.0.1:5556  (last reading 12 s ago)", s)
        self.assertNotIn("No helper", s)

    def test_speeds(self):
        idle = {"live": {"state": "idle"}, "totals": {"requests": 2, "output_tokens": 100, "decode_ms": 4000,
                                                       "prompt_tokens": 1100, "reused": 100, "prompt_ms": 2000}}
        self.assertEqual(monitor.speeds(idle), ["Decode   25.0 tok/s  (run average over 2 requests)",
                                                "Prefill  500 tok/s  (run average)"])
        busy = {"live": {"state": "generating", "tok_s": 40.04, "generated": 12, "prefill_tok_s_mean": 300}}
        self.assertEqual(monitor.speeds(busy), ["Decode   40.0 tok/s  (now)   12 tokens so far",
                                                "Prefill  300 tok/s  (this request)"])
        self.assertEqual(monitor.speeds({}), ["Decode   -", "Prefill  -"])

    def test_no_helpers_and_missing_fields(self):
        s = monitor.screen({"hardware": {}, "engine": {}, "live": {}}, "here")
        self.assertIn("No helper reports its load", s)
        self.assertEqual(monitor.bar(None, 4), "      ")
        self.assertEqual(monitor.bar(50, 4), "[##..]")


if __name__ == "__main__":
    unittest.main()
