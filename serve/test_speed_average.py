# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""The run average of the speed cards (community patch: keinebenutzer/STRATA-average-patch, MIT, made against
v0.1.55 c62d5e3a; ported by hand).

serve/web/app.js (the Monitor tab's Decode and Prefill cards) and serve/web/monitor.js and monitor.html (the API
monitor page) show, when the server is idle, the token-weighted average of the run instead of the last request's
speed.  Live values stay live.  This file runs the browser code the way a page would (a few lines of node, no
browser, no network) and checks that what was added is display only.
"""
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"
NODE = shutil.which("node")


def run_node(source: str) -> object:
    done = subprocess.run([NODE or "node", "-e", source], capture_output=True, text=True, timeout=60, check=True)
    return json.loads(done.stdout)


def function_source(text: str, name: str) -> str:
    """One top-level function of a browser script, by its opening line to its closing brace in column 0."""
    start = text.index(f"function {name}(")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class MonitorTab(unittest.TestCase):
    """serve/web/app.js: avgSpeed token-weighted run average helper."""

    def avg(self, ms, tokens):
        source = function_source((WEB / "app.js").read_text(encoding="utf-8"), "avgSpeed")
        return run_node(f"{source}\nconsole.log(JSON.stringify(avgSpeed({json.dumps(ms)}, {json.dumps(tokens)})));")

    def test_token_weighted_run_average(self):
        self.assertAlmostEqual(self.avg(1000000.0, 40000), 40.0, places=6)
        self.assertAlmostEqual(self.avg(120000.0, 90000 - 5000), 85000 / 120.0, places=6)

    def test_without_totals_never_invents_zero(self):
        for ms, tokens in ((None, 100), (1000, None), (0, 100), (1000, 0), (-1, 10), ("100", 10)):
            self.assertIsNone(self.avg(ms, tokens), (ms, tokens))


@unittest.skipUnless(NODE, "node is needed to run the page's own code")
class MonitorPage(unittest.TestCase):
    def average(self, rows):
        source = function_source((WEB / "monitor.js").read_text(encoding="utf-8"), "averageDecodeSpeed")
        return run_node(f"{source}\nconsole.log(JSON.stringify(averageDecodeSpeed({json.dumps(rows)})));")

    def test_it_is_token_weighted_over_the_finished_requests(self):
        long_one = {"timings": {"predicted_n": 19511, "predicted_ms": 386000}}
        short_one = {"timings": {"predicted_n": 11, "predicted_ms": 410}}
        self.assertAlmostEqual(self.average([long_one, short_one]), (19511 + 11) / (386410 / 1000), places=6)
        self.assertGreater(self.average([long_one, short_one]), 50,
                           "a plain mean of the two (about 38) would let the short one count as much as the long one")

    def test_requests_without_timings_or_with_one_token_are_left_out(self):
        self.assertIsNone(self.average([]))
        self.assertIsNone(self.average([{}, {"timings": None}, {"timings": {"predicted_n": 1, "predicted_ms": 10}},
                                        {"timings": {"predicted_n": 5, "predicted_ms": 0}},
                                        {"timings": {"predicted_n": "9", "predicted_ms": 5}}]))
        self.assertEqual(self.average([{"timings": {"predicted_n": 100, "predicted_ms": 2000}}, {}]), 50)

    def test_the_card_says_what_it_shows(self):
        html = (WEB / "monitor.html").read_text(encoding="utf-8")
        self.assertIn("Average decode speed", html)
        self.assertIn("Run average", html)
        self.assertNotIn("Last decode speed", html)
        js = (WEB / "monitor.js").read_text(encoding="utf-8")
        self.assertIn('text("speed", speed(averageDecodeSpeed(records.filter(r => !active(r)))))', js)


class AddedCodeIsDisplayOnly(unittest.TestCase):
    """What the patch added reads numbers the page already has and writes text with textContent: no request, no eval,
    no markup, no address."""

    def test_nothing_but_arithmetic_and_text(self):
        pieces = [function_source((WEB / "app.js").read_text(encoding="utf-8"), "avgSpeed"),
                  function_source((WEB / "monitor.js").read_text(encoding="utf-8"), "averageDecodeSpeed")]
        forbidden = re.compile(r"\b(fetch|XMLHttpRequest|WebSocket|sendBeacon|eval|Function|import|require|innerHTML|"
                               r"insertAdjacentHTML|document\.write|subprocess|socket|urllib|requests|os\.system|"
                               r"open)\s*\(|https?://|\.src\s*=|new Image")
        for piece in pieces:
            self.assertIsNone(forbidden.search(piece), forbidden.search(piece) and forbidden.search(piece).group(0))
        self.assertIn("textContent", (WEB / "monitor.js").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
