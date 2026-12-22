# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Muse Glimmer's messages (serve/atem.py): the reasoning, the answer and the calls, whatever the cuts between deltas.

    python serve/test_atem.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from serve import atem  # noqa: E402
from serve.frontend import ChatTemplate, forced_call  # noqa: E402
from serve.structured import answer_grammar, answer_opening  # noqa: E402

TOOLS = [{"name": "write", "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}},
         {"name": "days", "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}]
WRITE = (' to=write<|message|><atem:function_calls>\n<atem:invoke name="write">\n<atem:parameter name="text">a < b\n'
         '<b>123</b></atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
DAYS = (' to=days<|message|><atem:function_calls>\n<atem:invoke name="days">\n<atem:parameter name="n">3'
        '</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')
NEXT = "<|eom|><|start|>assistant"
TURN = " to=self<|message|>hm <atem:invoke" + NEXT + " to=commentary<|message|>Sure." + NEXT + WRITE + NEXT + DAYS


def read(text: str, step: int, stream: bool = True, thinking: bool = True):
    p = atem.AtemOutputParser(thinking=thinking, tools=TOOLS, stream_tools=stream)
    evs = [e for i in range(0, len(text), step) for e in p.feed(text[i:i + step])] + p.finish("stop")
    return evs, {k: "".join(e.text or "" for e in evs if e.kind == k) for k in ("reasoning", "content")}


class Atem(unittest.TestCase):
    def test_a_turn_at_every_cut(self):
        for step in (1, 2, 3, 7, 1000):
            for stream in (False, True):
                evs, said = read(TURN, step, stream)
                self.assertEqual(said["reasoning"], "hm <atem:invoke")
                self.assertEqual(said["content"].strip(), "Sure.")
                self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                                 [("write", {"text": "a < b\n<b>123</b>"}), ("days", {"n": 3})])
                if stream:
                    args: dict = {}
                    for e in evs:
                        if e.kind == "tool_args":
                            args[e.call.name] = args.get(e.call.name, "") + e.text
                    self.assertEqual({k: json.loads(v) for k, v in args.items()},
                                     {"write": {"text": "a < b\n<b>123</b>"}, "days": {"n": 3}})

    def test_an_answer_keeps_its_text(self):
        for step in (1, 5, 1000):
            evs, said = read(" to=user<|message|>write <atem:invoke name=\"x\"> and 1 < 2 <|e", step, thinking=False)
            self.assertEqual(said, {"reasoning": "", "content": "write <atem:invoke name=\"x\"> and 1 < 2 <|e"})
            self.assertFalse([e for e in evs if e.kind == "tool_call"])

    def test_headers(self):
        for text, want in ((' to="self"<|message|>think<|eom|> to="user"<|message|>hi<|eot|>', ("think", "hi")),
                           ("assistant to=user<|message|>hi<|eot|>", ("", "hi")),
                           ("<|eom|> to=user<|message|>hi<|eom|><|eot|>", ("", "hi")),
                           ("to be or not<|eot|>", ("", "to be or not")), ("assistants help", ("", "assistants help"))):
            for step in (1, 2, 3, 7, 1000):
                _, said = read(text, step)
                self.assertEqual((said["reasoning"], said["content"]), want, (text, step))

    def test_a_tag_inside_a_value_is_its_text(self):
        for value in ('see <atem:invoke name="days">', "a </atem:parameter> b", "a </atem:invoke> b",
                      "a </tool_call> b",
                      'x <atem:parameter name="n">9</atem:parameter>', "true", '{"a": 1}'):
            text = (' to=write<|message|><atem:function_calls><atem:invoke name="write"><atem:parameter name="text">'
                    + value + "</atem:parameter></atem:invoke></atem:function_calls><|eot|>")
            for step in (1, 2, 3, 7, 1000):
                evs, said = read(text, step)
                self.assertEqual([(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"],
                                 [("write", {"text": value})], (value, step))
                self.assertEqual(said["content"].strip(), "", (value, step))

    def test_closing_the_thinking_and_a_forced_call(self):
        p = atem.AtemOutputParser(thinking=True, tools=TOOLS, stream_tools=True)
        p.feed(" to=self<|message|>long")
        self.assertEqual(p.state, "reasoning")
        self.assertEqual([(e.kind, e.text) for e in p.feed(atem.ANSWER + "yes") + p.finish("stop")], [("content", "yes")])
        force = forced_call({"type": "function", "function": {"name": "days"}}, TOOLS, "atem")
        p = atem.AtemOutputParser(thinking=True, tools=TOOLS, stream_tools=True)
        p.feed(" to=self<|message|>long<|eom|>")
        self.assertEqual((p.state, p.reopen()), ("content", "<|start|>assistant"))
        evs = p.feed(p.reopen() + force + '<atem:parameter name="n">4</atem:parameter>\n</atem:invoke>\n'
                     '</atem:function_calls>') + p.finish("stop")
        self.assertEqual([e.call.arguments for e in evs if e.kind == "tool_call"], [{"n": 4}])
        self.assertEqual(forced_call("required", TOOLS, "atem"), " to=")

    def test_the_template(self):
        source = ('{#<atem:invoke to=self#}{% for m in messages %}{{ m.role }} {{ m.name }} {{ m.content }};{% endfor %}'
                  '{{ reasoning_effort }}<|start|>assistant')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "t.jinja"
            path.write_text(source, encoding="utf-8")
            t = ChatTemplate(path)
        self.assertEqual(t.call_form, "atem")
        calls = [{"function": {"name": n, "arguments": {}}} for n in ("write", "days")]
        out = t.render([{"role": "assistant", "content": "", "tool_calls": calls}, {"role": "tool", "content": "1"},
                        {"role": "tool", "content": "2"}], enable_thinking=False)
        self.assertIn("tool write 1;tool days 2;low<|start|>assistant to=self<|message|><|eom|><|start|>assistant", out)
        self.assertIn("xhigh", t.render([{"role": "user", "content": "x"}], reasoning_effort="max"))


class AnswerOpening(unittest.TestCase):
    """An answer held to a schema: the server writes its header, the grammar is the JSON's alone."""

    def test_opening(self):
        fmt = {"type": "json_object"}
        self.assertEqual(answer_opening(fmt, None, "atem"), atem.TO_USER)
        self.assertIsNone(answer_opening(fmt, [{"name": "f"}], "atem"))
        self.assertIsNone(answer_opening(fmt, None, "qwen"))
        self.assertIsNone(answer_opening({"type": "text"}, None, "atem"))
        for thinking in (False, True):
            self.assertEqual(answer_grammar(fmt, thinking, "atem")["kind"], "json_schema")
        self.assertEqual(answer_grammar(fmt, True)["kind"], "structural_tag")

    def test_read(self):
        p = atem.AtemOutputParser(thinking=False, tools=None)
        out = p.feed(atem.TO_USER) + p.feed('{"a": 1}') + p.finish("stop")
        self.assertEqual("".join(e.text for e in out if e.kind == "content"), '{"a": 1}')


if __name__ == "__main__":
    unittest.main()
