# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/test_web_qwen4_cache_replay.py - Qwen4 web-chat follow-ups replay completed reasoning when segments are off
(upstream a066572, PR #9728), so the server's KV cache stays warm across turns.

Runs serve/web/app.js's own qwen4CacheReplies / apiMessages / generateReply functions in node; skipped without node.

    python -m unittest serve.test_web_qwen4_cache_replay -v
"""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

APP = Path(__file__).resolve().parent / "web" / "app.js"

_HARNESS = r"""
"use strict";
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const vm = require("node:vm");
const src = readFileSync(process.argv[1], "utf8");
const slice = (a, b) => {
  const i = src.indexOf(a), j = src.indexOf(b, i);
  assert.ok(i >= 0 && j > i, `missing slice ${a}..${b}`);
  return src.slice(i, j);
};
const code = [
  slice("const qwen4CacheReplies =", "// ---- segments (segments.js):"),
  slice("function thinkingInfo()", "function thinkingButtons()"),
  slice("async function generateReply(", '$("composer").onsubmit'),
].join("\n");

function harness(healthInit) {
  const sent = [];
  let term = "stop", done = true;
  const ctxt = {
    chat: {id: "c1"}, chatId: "c1", messages: [], busy: null, replies: new Map(),
    health: Object.assign({model: "qwen4-35b-a3b"}, healthInit || {}),
    settings: {temperature: 0, thinking: "high", mcp: false, segments: false, skills: false},
    mcpInfo: {tools: 0}, imageMarks: null,
    StrataSegments: {segmentStart: () => 0, TOOL_NAMES: new Set()},
    segmentNow: () => null,
    scriptGuard: () => "off",
    samplingUntouched: () => true,
    userSkillsOn: () => false,
    gpuMany: () => false,
    projectionLoaded: () => false,
    renderChat() {}, renderSidebar() {}, setBusy() {}, paintLive() {}, paintCtxRing() {},
    updateAssistant() {}, scrollDown() {}, saveChatOf() {}, replyRead() {}, settlePending() {},
    keepToolCopies: async () => false,
    toast() {}, fmt: String, tr: (_k, s) => s, userText: (m) => m.text,
    headers: () => ({}),
    settleTurn() {},
    queueOf: () => [],
    $: () => ({querySelector: () => null, value: "off"}),
    AbortController, performance,
    requestAnimationFrame: () => 1, cancelAnimationFrame() {},
    fetch: async (_u, o) => {
      sent.push(JSON.parse(o.body));
      const events = [
        {choices: [{delta: {reasoning_content: "Synthetic reasoning"}}]},
        {choices: [{delta: {content: "Answer"}}]},
        {choices: [{delta: {}, finish_reason: term}], usage: {completion_tokens: 5}},
      ];
      const lines = events.map((x) => JSON.stringify(x));
      if (done) lines.push("[DONE]");
      return {ok: true, _lines: lines};
    },
    readReply: async (r, _rid, _sig, onData) => {
      for (const line of r._lines) onData(line);
    },
  };
  vm.createContext(ctxt);
  vm.runInContext(code, ctxt);
  return {
    ctxt, sent,
    reply: async (t = "stop", d = true) => {
      term = t;
      done = d;
      ctxt.messages.push({role: "user", text: "Synthetic question"});
      await ctxt.generateReply();
    },
  };
}

(async () => {
  let passed = 0;
  const check = async (name, set, expected, healthInit) => {
    const h = harness(healthInit);
    let phase = {};
    if (set && set.before) phase = (await set.before(h)) || {};
    await h.reply(phase.term, phase.done);
    if (set && set.after) await set.after(h);
    await h.reply();
    assert.equal(h.sent[1].messages[1].reasoning_content, expected, name);
    passed++;
  };
  await check("completed same-model high-thinking turn (qwen4 model name)", null, "Synthetic reasoning");
  await check("completed same-model turn (health.family=qwen4)", null, "Synthetic reasoning",
              {family: "qwen4", model: "test-ultra"});
  await check("completed turn with default thinking (empty setting)",
              {before: ({ctxt}) => { ctxt.settings.thinking = ""; }}, "Synthetic reasoning");
  await check("model switched", {after: ({ctxt}) => { ctxt.health.model = "qwen4-other"; }}, undefined);
  await check("effort switched", {after: ({ctxt}) => { ctxt.settings.thinking = "low"; }}, undefined);
  await check("non-Qwen4 generation", {before: ({ctxt}) => { ctxt.health.model = "ornith-1.5-122b"; }}, undefined);
  await check("thinking off", {before: ({ctxt}) => { ctxt.settings.thinking = "none"; }}, undefined);
  await check("truncated", {before: () => ({term: "length"})}, undefined);
  await check("stream ended without DONE", {before: () => ({done: false})}, undefined);
  await check("edited visible answer", {after: ({ctxt}) => { ctxt.messages[1].text = "Edited"; }}, undefined);
  await check("edited rationale", {after: ({ctxt}) => { ctxt.messages[1].reasoning = "Edited"; }}, undefined);
  await check("imported or restored JSON",
              {after: ({ctxt}) => { ctxt.messages[1] = JSON.parse(JSON.stringify(ctxt.messages[1])); }}, undefined);
  await check("interrupted", {after: ({ctxt}) => { ctxt.messages[1].interrupted = true; }}, undefined);
  await check("reply with skipped tool event",
              {after: ({ctxt}) => { ctxt.messages[1].tools = [{state: "skipped"}]; }}, undefined);
  const h = harness();
  await h.reply();
  await h.reply();
  await h.reply();
  assert.equal(h.sent[2].messages[1].reasoning_content, "Synthetic reasoning");
  assert.equal(h.sent[2].messages[3].reasoning_content, "Synthetic reasoning");
  console.log((passed + 1) + " Qwen4 stream-to-next-request cases passed");
})().catch((e) => { console.error(e); process.exitCode = 1; });
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WebQwen4CacheReplay(unittest.TestCase):
    def test_qwen4_replays_reasoning_only_for_matching_finished_turns(self):
        out = subprocess.run(["node", "-e", _HARNESS, str(APP)], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("cases passed", out.stdout)


if __name__ == "__main__":
    unittest.main()
