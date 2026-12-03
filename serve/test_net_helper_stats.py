# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The helpers' load in GET /v1/status: the engine's INFO net_stats lines kept and listed (server.net_helper_stats).

    python -m unittest serve.test_net_helper_stats
"""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server  # noqa: E402


class HelperStats(unittest.TestCase):
    def test_a_line_is_kept_and_listed(self):
        eng = types.SimpleNamespace(info={})
        server.StrataEngine._net_stats(eng, '192.168.1.20:5555 {"cpu_pct": 41.5, "gpu_name": "RTX 4060", "vram_used": 7e9}')
        server.StrataEngine._net_stats(eng, '127.0.0.1:5601 {"gpu_util": 3}')
        server.StrataEngine._net_stats(eng, '192.168.1.21:5555 not json')
        rows = server.net_helper_stats(eng.info["net_stats"])
        self.assertEqual(["127.0.0.1:5601", "192.168.1.20:5555"], [r["address"] for r in rows])
        self.assertTrue(rows[0]["local"])
        self.assertFalse(rows[1]["local"])
        self.assertEqual(41.5, rows[1]["cpu_pct"])
        self.assertEqual("RTX 4060", rows[1]["gpu_name"])

    def test_an_old_reading_is_left_out(self):
        kept = {"192.168.1.20:5555": (100.0, {"cpu_pct": 1})}
        self.assertEqual(1, len(server.net_helper_stats(kept, now=120.0)))
        self.assertEqual([], server.net_helper_stats(kept, now=131.0))


if __name__ == "__main__":
    unittest.main()
