# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""DeepSeek-V4.1's tool calls (serve/dsml.py): read whatever the cuts between deltas, and text that is none left alone.

    python serve/test_dsml.py
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve.dsml import DsmlOutputParser, DsmlTranslator  # noqa: E402
from serve.frontend import forced_call  # noqa: E402

TOOLS = [{"name": "memory_write", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}},
         {"name": "days", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}]
CALL = ('<｜DSML｜ calls>\n<｜DSML｜ invoke name="memory_write">\n<｜DSML｜ parameter name="text" string="true">'
        'a < b, 123</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name="days">\n'
        '<｜DSML｜ parameter name="n" string="false">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>')


def read(text: str, step: int, thinking: bool = False, stream: bool = False):
    p = DsmlOutputParser(thinking=thinking, tools=TOOLS, stream_tools=stream)
    evs = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])] + p.finish("stop")
    return ("".join(e.text or "" for e in evs if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])


class Dsml(unittest.TestCase):
    def test_calls_at_every_cut(self):
        for step in (1, 2, 3, 7, 1000):
            for thinking in (False, True):
                for stream in (False, True):
                    text, calls = read(("hm</think>" if thinking else "") + "Sure.\n\n" + CALL, step, thinking, stream)
                    self.assertEqual(calls, [("memory_write", {"text": "a < b, 123"}), ("days", {"n": 3})])
                    self.assertEqual(text.strip(), "Sure.")

    def test_streamed_arguments_are_the_calls(self):
        call = CALL.replace('name="text"', 'name="other"').replace("a < b, 123", "123")   # one the tool does not declare
        for step in (1, 4, 1000):
            p = DsmlOutputParser(thinking=False, tools=TOOLS, stream_tools=True)
            evs = [e for i in range(0, len(call), step) for e in p.feed(call[i:i + step])] + p.finish("stop")
            parts: dict = {}
            for e in evs:
                if e.kind == "tool_args":
                    parts[e.call.name] = parts.get(e.call.name, "") + e.text
            self.assertEqual({k: json.loads(v) for k, v in parts.items()}, {"memory_write": {"other": "123"}, "days": {"n": 3}})

    def test_other_text_is_untouched(self):
        for text in ("x <div> 1 < 2 </p>", "ends in <", "<｜DSML｜ unknown>", "no closing <｜DSML｜ inv"):
            for step in (1, 5, 1000):
                t = DsmlTranslator()
                self.assertEqual("".join(t.feed(text[i:i + step]) for i in range(0, len(text), step)) + t.flush(), text)

    def test_a_forced_call_opens_in_the_models_spelling(self):
        named = forced_call({"type": "function", "function": {"name": "days"}}, TOOLS, "dsml")
        self.assertEqual(named, '<｜DSML｜ calls>\n<｜DSML｜ invoke name="days">\n')
        self.assertEqual(forced_call("required", TOOLS, "dsml"), "<｜DSML｜ calls>\n")


if __name__ == "__main__":
    unittest.main()
