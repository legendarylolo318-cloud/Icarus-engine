# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/dsml.py - DeepSeek-V4.1's tool-call text (DSML) for the server.

DeepSeek-V4.1 writes a tool call as (the model's own chat template, the same bytes as DeepSeek's encoding.py)

    <｜DSML｜ calls>
    <｜DSML｜ invoke name="get_weather">
    <｜DSML｜ parameter name="city" string="true">Zagreb</｜DSML｜ parameter>
    <｜DSML｜ parameter name="days" string="false">3</｜DSML｜ parameter>
    </｜DSML｜ invoke>
    </｜DSML｜ calls>

`｜DSML｜` is one token (id 128825, a user-defined one, so it is also text when a request is tokenized).  String
values are written as they are; every other type is JSON (string="false").

The server's OutputParser (serve/frontend.py) reads the Qwen form `<tool_call><function=NAME><parameter=P>...`, with
its streaming of tool arguments, its calls inside the thinking and its recovery rules.  DsmlTranslator rewrites the
DSML text into that form as it streams (holding back only a tag that is still arriving), and DsmlOutputParser is the
OutputParser behind it.  So the OpenAI and Anthropic paths, tool_choice, streaming arguments and the thinking/answer
split behave for DeepSeek as they do for the other families, and there is one place that knows the DSML spelling.
"""
from __future__ import annotations

import re

from serve.frontend import Event, OutputParser

DSML = "｜DSML｜"
_OPEN = "<" + DSML
_CLOSE = "</" + DSML
_TAG_MAX = 600                  # a tag (a tool name, a parameter name) longer than this is text, not held any further

_CALLS = re.compile(r"<｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_CALLS_END = re.compile(r"</｜DSML｜\s*(?:tool_|function_)?calls\s*>")
_INVOKE = re.compile(r'<｜DSML｜\s*invoke\s+name\s*=\s*"([^"]*)"\s*>')
_INVOKE_END = re.compile(r"</｜DSML｜\s*invoke\s*>")
_PARAM = re.compile(r'<｜DSML｜\s*parameter\s+name\s*=\s*"([^"]*)"(?:\s+string\s*=\s*"(true|false)")?\s*>')
_PARAM_END = re.compile(r"</｜DSML｜\s*parameter\s*>")
# a tag cut short is held while it can still become one of those: "<", "<｜DS", '<｜DSML｜ invoke name="get_we'
_PARTIAL = re.compile(r"^</?(?:｜(?:D(?:S(?:M(?:L(?:｜[^<>]*)?)?)?)?)?)?$")


class DsmlTranslator:
    """DSML text -> the Qwen tool-call text, a delta at a time.  Text outside a call passes through unchanged.

    on_param(tool, name, is_string) is called when a parameter tag is read, before its text is returned, so the parser
    behind it can treat a string="true" value as the string it is."""

    # the spelling (serve/atem.py has another's)
    OPEN, CLOSE = _OPEN, _CLOSE
    CALLS, CALLS_END, INVOKE, INVOKE_END = _CALLS, _CALLS_END, _INVOKE, _INVOKE_END
    PARAM, PARAM_END, PARTIAL = _PARAM, _PARAM_END, _PARTIAL
    name_of = staticmethod(str)    # a tag's name attribute -> the name

    def __init__(self, on_param=None):
        self.buf = ""
        self.state = "text"        # text | calls (inside the block) | invoke | param (inside a value)
        self.tool = None
        self.on_param = on_param

    @property
    def held(self) -> str:
        """Text held back because it may be the start of a tag."""
        return self.buf

    def feed(self, delta: str) -> str:
        self.buf += delta
        return self._run(final=False)

    def flush(self) -> str:
        """The end of the output: whatever is held is text."""
        return self._run(final=True)

    # ------------------------------------------------------------------------------------------------
    def _run(self, final: bool) -> str:
        out: list[str] = []
        while self.buf:
            lt = self.buf.find("<")
            if lt < 0:
                self._text(self.buf, out)
                self.buf = ""
                break
            if lt:
                self._text(self.buf[:lt], out)
                self.buf = self.buf[lt:]
            tag = self._tag(out)
            if tag == "wait":
                if final:
                    self._text(self.buf, out)
                    self.buf = ""
                break
            if tag is None:                     # an ordinary '<'
                self._text("<", out)
                self.buf = self.buf[1:]
        return "".join(out)

    def _text(self, text: str, out: list[str]) -> None:
        if self.state in ("calls", "invoke"):
            if text.strip() == "":
                return                          # the layout between tags
            # stray text inside the block: it is shown as text, and the block goes on
        out.append(text)

    def _tag(self, outl: list[str]):
        """Handle the tag at the start of self.buf.  Returns True (a tag was consumed), "wait" (it may still become
        one) or None (it is not one)."""
        s = self.buf
        gt = s.find(">")
        if gt < 0:
            return "wait" if len(s) <= _TAG_MAX and self.PARTIAL.match(s) is not None else None
        head = s[:gt + 1]
        if not (head.startswith(self.OPEN) or head.startswith(self.CLOSE)):
            return None
        out = outl.append
        m = self.PARAM_END.fullmatch(head)
        if m:
            if self.state == "param":
                self.buf = s[gt + 1:]
                self.state = "invoke"
                out("\n</parameter>\n")
                return True
            return None
        m = self.INVOKE_END.fullmatch(head) or self.CALLS_END.fullmatch(head)
        if m:
            closing_invoke = bool(self.INVOKE_END.fullmatch(head))
            if self.state == "param":           # the value's closing tag was left out
                out("\n</parameter>\n")
                self.state = "invoke"
            if closing_invoke and self.state == "invoke":
                self.buf = s[gt + 1:]
                self.state = "calls"
                out("</function>\n</tool_call>\n")
                return True
            if not closing_invoke and self.state in ("calls", "invoke"):
                if self.state == "invoke":
                    out("</function>\n</tool_call>\n")
                self.buf = s[gt + 1:]
                self.state = "text"
                return True
            return None
        if self.state == "param":
            return None                         # inside a value only a closing tag means anything
        m = self.CALLS.fullmatch(head)
        if m:
            self.buf = s[gt + 1:]
            self.state = "calls"
            return True
        m = self.INVOKE.fullmatch(head)
        if m:
            if self.state == "invoke":          # the previous call's closing tag was left out
                out("</function>\n</tool_call>\n")
            self.buf = s[gt + 1:]
            self.state, self.tool = "invoke", self.name_of(m.group(1))
            out(f"<tool_call>\n<function={self.tool}>\n")
            return True
        m = self.PARAM.fullmatch(head)
        if m and self.state in ("calls", "invoke"):
            self.buf = s[gt + 1:]
            self.state = "param"
            if self.on_param is not None:
                self.on_param(self.tool, self.name_of(m.group(1)), m.group(2) != "false")
            out(f"<parameter={self.name_of(m.group(1))}>\n")
            return True
        return None


class DsmlOutputParser(OutputParser):
    """OutputParser for DeepSeek-V4.1: the model's DSML calls are read as the template-form calls they are."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.dsml = DsmlTranslator(self._on_param)

    def _on_param(self, tool, name, is_string) -> None:
        """string="true" for a parameter the tool does not declare: a string whatever it looks like ("123", "true").
        A declared one keeps its schema."""
        spec = self.schemas.get(tool)
        if not is_string or not isinstance(spec, dict):
            return
        params = dict(spec.get("parameters") or {})
        props = dict(params.get("properties") or {})
        if name in props:
            return
        props[name] = {"type": "string"}
        params["properties"] = props
        self.schemas[tool] = {**spec, "parameters": params}
        if self.scall is not None and self.scall.name == tool:   # the call being streamed has read its schema already
            self.sprops = {**self.sprops, name: props[name]}

    def feed(self, delta: str) -> list[Event]:
        return super().feed(self.dsml.feed(delta))

    def finish(self, reason: str | None = None) -> list[Event]:
        return super().feed(self.dsml.flush()) + super().finish(reason)


def to_call_form(text: str) -> str:
    """Finished DSML text in the Qwen form (the template's probe, ChatTemplate._detect_caps)."""
    t = DsmlTranslator()
    return t.feed(text) + t.flush()
