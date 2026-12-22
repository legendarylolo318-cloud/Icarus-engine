# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/atem.py - Muse Glimmer's replies for the server.

After the generation prompt (`<|start|>assistant`) the model writes messages, each to a recipient:

     to=self<|message|>the reasoning<|eom|><|start|>assistant to=commentary<|message|>a word before a call<|eom|>
    <|start|>assistant to=get_weather<|message|><atem:function_calls>
    <atem:invoke name="get_weather">
    <atem:parameter name="city">Zagreb</atem:parameter>
    </atem:invoke>
    </atem:function_calls><|eot|>

`<|eom|>` ends a message and the turn goes on; `<|eot|>` ends the turn.  A message to `self` is the reasoning, one to
`user` or `commentary` the answer, any other a tool's call, one a message.

AtemOutputParser is the server's OutputParser (serve/frontend.py) behind a reader of the messages: the reasoning is
told apart by its recipient, and a call's text is rewritten into the Qwen form OutputParser reads (DsmlTranslator with
this spelling), so streamed arguments, tool_choice and the recovery rules are those of the other families.
"""
from __future__ import annotations

import html
import re

from serve.dsml import DsmlTranslator
from serve.frontend import Event, OutputParser

START = "<|start|>assistant"
MESSAGE = "<|message|>"
EOM = "<|eom|>"
ENDS = (EOM, "<|eot|>")
NO_THINKING = " to=self" + MESSAGE + EOM + START       # after the generation prompt: an empty reasoning
TO_USER = " to=user" + MESSAGE                          # the answer's header, which the server writes before a grammar
ANSWER = EOM + START + TO_USER                                     # from inside the reasoning to the answer
_TO = re.compile(r'to="?([^"\s<]+)')
_LEAD = re.compile(r"(?:\s*(?:<\|eom\|>|<\|eot\|>|<\|start\|>))*\s*(?:assistant)?\s*")


def _header(text: str) -> bool:
    """Whether `text` is a message's header, or can still become one."""
    rest = text[_LEAD.match(text).end():]
    return not rest or rest.startswith(("to=", MESSAGE)) or \
        any(tag.startswith(rest) for tag in ("to=", "assistant", "<|start|>", MESSAGE, *ENDS))


class AtemTranslator(DsmlTranslator):
    """`<atem:function_calls>` text -> the Qwen tool-call text."""
    OPEN, CLOSE = "<atem:", "</atem:"
    CALLS = re.compile(r"<atem:function_calls\s*>")
    CALLS_END = re.compile(r"</atem:function_calls\s*>")
    INVOKE = re.compile(r'<atem:invoke\s+name\s*=\s*"([^"]*)"\s*>')
    INVOKE_END = re.compile(r"</atem:invoke\s*>")
    PARAM = re.compile(r'<atem:parameter\s+name\s*=\s*"([^"]*)"(?:\s+string\s*=\s*"(true|false)")?\s*>')
    PARAM_END = re.compile(r"</atem:parameter\s*>")
    PARTIAL = re.compile(r"^</?(?:a(?:t(?:e(?:m(?::[^<>]*)?)?)?)?)?$")
    name_of = staticmethod(html.unescape)
    last = False               # flush: nothing follows what is held

    def flush(self) -> str:
        self.last = True
        return super().flush()

    def _tag(self, outl: list[str]):
        """A closing tag inside a value ends it only where the call goes on after it; else it is the value's text."""
        if self.state == "param":
            head = self.buf[:self.buf.find(">") + 1]
            after = (self.INVOKE, self.CALLS_END)
            if self.PARAM_END.fullmatch(head):
                after = (self.PARAM, self.INVOKE_END, *after)
            elif not self.INVOKE_END.fullmatch(head):
                return super()._tag(outl)
            rest = self.buf[len(head):].lstrip()
            if not any(tag.match(rest) for tag in after) and (rest or not self.last):
                tail = rest[:rest.find("<", 1)] if "<" in rest[1:] else rest
                return "wait" if ">" not in tail and self.PARTIAL.match(tail) or not rest else None
        return super()._tag(outl)


class AtemOutputParser(OutputParser):
    """OutputParser for Muse Glimmer's messages."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.atem = AtemTranslator()
        self.msg = ""            # text held: a header, or a body's tail that may begin an end
        self.head = True         # reading a header, up to <|message|>
        self.first = True        # no message has been read: the prompt wrote `<|start|>assistant`
        self.over = False        # finish: OutputParser feeds itself what it held
        self.to = "self" if self.state == "reasoning" else "user"

    def reopen(self) -> str:
        """What the server writes to begin a message of its own here (a forced call)."""
        return EOM + START if not self.head else "" if self.first else START

    def _message_text(self, text: str) -> list[Event]:
        if not text:
            return []
        if self.to == "self":
            return [Event("reasoning", text)]
        return super().feed(text if self.to == "user" else self.atem.feed(text))

    def _message_end(self) -> list[Event]:
        out = super().feed(self.atem.flush()) if self.to not in ("self", "user") else []
        self.atem = AtemTranslator()
        if self.to == "self":
            self.state = "content"     # whatever comes next is not the reasoning, until a header says so
        self.head, self.first = True, False
        return out

    def feed(self, delta: str) -> list[Event]:
        if self.over:
            return super().feed(delta)
        self.msg += delta
        out: list[Event] = []
        while self.msg:
            if self.head:
                if not _header(self.msg):      # a reply without a header is the answer
                    self.head, self.to = False, "user"
                    self.state = "content" if self.state == "reasoning" else self.state
                    continue
                at = self.msg.find(MESSAGE)
                if at < 0:
                    return out
                to = _TO.search(self.msg[:at])
                self.to = to.group(1) if to else "user"
                self.msg = self.msg[at + len(MESSAGE):]
                self.head = False
                if self.to == "self":
                    self.state = "reasoning"
                elif self.state == "reasoning":
                    self.state = "content"
                continue
            ends = [(self.msg.find(e), e) for e in ENDS if e in self.msg]
            if ends:
                at, tag = min(ends)
                out += self._message_text(self.msg[:at])
                self.msg = self.msg[at + len(tag):]
                out += self._message_end()
                continue
            keep = max((k for e in ENDS for k in range(1, len(e)) if self.msg.endswith(e[:k])), default=0)
            out += self._message_text(self.msg[:len(self.msg) - keep])
            self.msg = self.msg[len(self.msg) - keep:]
            return out
        return out

    def finish(self, reason: str | None = None) -> list[Event]:
        out: list[Event] = []
        if not self.head:
            out += self._message_text(self.msg)
            if self.to not in ("self", "user"):
                out += super().feed(self.atem.flush())
        self.over = True
        self.msg = ""                  # an unfinished header carries no text
        return out + super().finish(reason)


def to_call_form(text: str) -> str:
    """Finished text in the Qwen form (the template's probe, ChatTemplate._detect_caps)."""
    t = AtemTranslator()
    return t.feed(text) + t.flush()
