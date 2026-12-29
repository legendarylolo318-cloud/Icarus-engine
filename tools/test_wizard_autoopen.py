# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Regression tests for the server-driven first-run wizard gate.

The browser script is exercised with a small fake DOM/fetch, not a live server.
"""
import shutil
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(shutil.which("node"), "Node.js is required for the browser-script regression test")
class WizardAutoOpenTests(unittest.TestCase):
    def test_server_setup_state_controls_auto_open(self):
        script = r'''
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");
const root = process.argv[process.argv.length - 1];
const source = fs.readFileSync(root + "/serve/web/first-choice.js", "utf8");

async function run(response) {
  const listeners = {};
  const window = {IcarusViews: {wizard: {refresh() {}}}};
  const document = {
    addEventListener(name, fn) { listeners[name] = fn; },
    getElementById() { return null; },
  };
  const sandbox = {
    window, document,
    $: () => null,
    fetch: async () => ({ok: true, status: 200, json: async () => response}),
    headers: () => ({}), tr: (_key, fallback) => fallback,
    esc: (value) => value, location: {reload() {}},
    setInterval, clearInterval, console,
  };
  vm.runInNewContext(source, sandbox, {filename: "first-choice.js"});
  assert.strictEqual(window.IcarusFirstChoice.blocksAutoOpen(), true);
  await listeners.DOMContentLoaded();
  return window.IcarusFirstChoice.blocksAutoOpen();
}

(async () => {
  // A fresh browser must not open the wizard on an already installed server.
  assert.strictEqual(await run({ok: true, pending: false, decision: null, setup_required: false}), true);
  // A clean server still permits the first-run wizard.
  assert.strictEqual(await run({ok: true, pending: false, decision: null, setup_required: true}), false);
  // The existing-configuration question retains priority over the wizard.
  assert.strictEqual(await run({ok: true, pending: true, decision: null, setup_required: true}), true);
  // Older servers without the new field retain the health-check fallback.
  assert.strictEqual(await run({ok: true, pending: false, decision: null}), false);
  console.log("wizard auto-open gate: 4 cases passed");
})().catch((error) => { console.error(error); process.exitCode = 1; });
'''
        result = subprocess.run(
            ["node", "-", str(ROOT)], input=script, text=True, capture_output=True, check=False
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("4 cases passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
