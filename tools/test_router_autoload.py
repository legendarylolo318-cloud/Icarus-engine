# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Router mode's load-on-request (Shape 1): a gated request that NAMES a registry model starts the same
in-place swap POST /models/load runs, and the request itself answers 503 model_loading with a Retry-After -
the re-exec leaves no process to answer it, so the client's next attempt is the one that gets served.  A name
that matches nothing in the registry keeps the plain model_not_loaded answer, a model without a run config
gets the 501 that names the setup command, and a shell that somehow has a live engine is out of the gate
entirely.  net_pool.model_load is spied on (a real swap re-execs the server - that is the UI button's job,
covered by test_router_swap), so this tests the gate's mapping and nothing else.  Run with the project venv:
    .venv/bin/python tools/test_router_autoload.py"""
import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import serve.net_pool as net_pool  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, NullEngine, Service, serve  # noqa: E402

TEMPLATE = ROOT / "serve" / "test_chat_template.jinja"


def req(url, method="GET", body=None):
    """-> (status, parsed json or {"raw": ...}).  HTTP errors never raise; non-JSON bodies come back as raw."""
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            raw = resp.read()
            try:
                return resp.status, json.loads(raw or b"{}")
            except ValueError:
                return resp.status, {"raw": raw[:200].decode("utf-8", "replace")}
    except urllib.error.HTTPError as e:
        raw = e.read()
        e.close()
        try:
            return e.code, json.loads(raw or b"{}")
        except ValueError:
            return e.code, {"raw": raw[:200].decode("utf-8", "replace")}


def post_raw(url, data: bytes):
    """A POST with an arbitrary (not-JSON) body, for the unreadable-body test.  -> (status, headers)."""
    r = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            resp.read()
            return resp.status, resp.headers
    except urllib.error.HTTPError as e:
        e.read()
        e.close()
        return e.code, e.headers


class AutoloadCase(unittest.TestCase):
    """A real HTTP server (port 0) over a NullEngine shell, with net_pool.model_load spied on."""

    @classmethod
    def setUpClass(cls):
        cls.svc = Service(NullEngine(), ByteTokenizer(), ChatTemplate(TEMPLATE), model_name="")
        cls.svc.router_shell = True
        cls.httpd = serve(cls.svc, port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.calls = []
        self.reply = (200, {"ok": True, "status": "swapping", "model": "alpha"})

        def fake_model_load(s, cfg, body):
            self.calls.append((s, cfg, body))
            return self.reply

        p1 = mock.patch.object(net_pool, "model_load", fake_model_load)
        p2 = mock.patch.object(net_pool, "run_config", lambda s: {})
        p1.start()
        p2.start()
        self.addCleanup(p1.stop)
        self.addCleanup(p2.stop)

    def chat(self, body):
        return req(self.url + "/v1/chat/completions", "POST", body)

    def test_named_model_starts_the_swap_and_answers_loading(self):
        code, body = self.chat({"model": "alpha", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 503)
        err = body.get("error", {})
        self.assertEqual(err.get("code"), "model_loading")
        self.assertIn("alpha", err.get("message", ""))
        self.assertIn("retry", err.get("message", ""))
        self.assertEqual(len(self.calls), 1)                       # model_load ran exactly once...
        self.assertIs(self.calls[0][0], self.svc)                  # ...against this server's service...
        self.assertEqual(self.calls[0][2], {"id": "alpha"})        # ...with the name the body asked for

    def test_the_loading_answer_carries_a_retry_after(self):
        code, headers = post_raw(self.url + "/v1/chat/completions",
                                 json.dumps({"model": "alpha"}).encode())
        self.assertEqual(code, 503)
        self.assertEqual(headers.get("Retry-After"), "5")

    def test_id_field_also_names_the_model(self):
        code, body = self.chat({"id": "beta"})                     # a client that sends "id" instead
        self.assertEqual(code, 503)
        self.assertEqual(body.get("error", {}).get("code"), "model_loading")
        self.assertEqual(self.calls[0][2], {"id": "beta"})

    def test_a_swap_already_in_progress_maps_to_loading(self):
        self.reply = (409, {"ok": False, "status": "swapping",
                            "error": {"message": "a swap is already in progress - watch /v1/status"}})
        code, body = self.chat({"model": "alpha"})
        self.assertEqual(code, 503)
        err = body.get("error", {})
        self.assertEqual(err.get("code"), "model_loading")
        self.assertIn("swap is already in progress", err.get("message", ""))

    def test_an_unconfigured_model_gets_the_501_that_names_setup(self):
        self.reply = (501, {"ok": False, "error": {"message": "no run config for alpha was found in /cfg"}})
        code, body = self.chat({"model": "alpha"})
        self.assertEqual(code, 501)
        err = body.get("error", {})
        self.assertEqual(err.get("code"), "model_not_configured")
        self.assertIn("no run config for alpha", err.get("message", ""))

    def test_an_unknown_name_keeps_the_plain_model_not_loaded(self):
        self.reply = (404, {"ok": False, "error": {"message": "no model nope in the registry"}})
        code, body = self.chat({"model": "nope"})
        self.assertEqual(code, 503)
        err = body.get("error", {})
        self.assertEqual(err.get("code"), "model_not_loaded")      # the gate's old answer, unchanged
        self.assertIn("router mode", err.get("message", ""))
        self.assertEqual(len(self.calls), 1)                       # model_load was consulted, then ignored

    def test_a_broken_target_maps_to_load_failed(self):
        self.reply = (503, {"ok": False, "error": {"message": "cannot swap to alpha: config unreadable"}})
        code, body = self.chat({"model": "alpha"})
        self.assertEqual(code, 503)
        err = body.get("error", {})
        self.assertEqual(err.get("code"), "model_load_failed")
        self.assertIn("cannot swap to alpha", err.get("message", ""))

    def test_a_model_load_that_raises_is_answered_not_crashed(self):
        def boom(s, cfg, body):
            raise RuntimeError("disk on fire")

        with mock.patch.object(net_pool, "model_load", boom):
            code, body = self.chat({"model": "alpha"})
        self.assertEqual(code, 503)
        err = body.get("error", {})
        self.assertEqual(err.get("code"), "model_load_failed")
        self.assertIn("could not start", err.get("message", ""))

    def test_no_model_in_the_body_is_the_plain_answer(self):
        code, body = self.chat({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 503)
        self.assertEqual(body.get("error", {}).get("code"), "model_not_loaded")
        self.assertEqual(self.calls, [])                           # nothing to load: model_load never ran

    def test_an_unreadable_body_is_the_plain_answer(self):
        code, _ = post_raw(self.url + "/v1/chat/completions", b"{oops")
        self.assertEqual(code, 503)
        self.assertEqual(self.calls, [])

    def test_paths_that_name_no_model_skip_the_read(self):
        for path in ("/v1/vram", "/v1/unload", "/unload"):
            code, body = req(self.url + path, "POST", {"reserve_mib": 100})
            self.assertEqual(code, 503, path)
            self.assertEqual(body.get("error", {}).get("code"), "model_not_loaded", path)
        self.assertEqual(self.calls, [])

    def test_v1_load_autoloads_too(self):
        code, body = req(self.url + "/v1/load", "POST", {"model": "alpha"})
        self.assertEqual(code, 503)
        self.assertEqual(body.get("error", {}).get("code"), "model_loading")
        self.assertEqual(self.calls[0][2], {"id": "alpha"})

    def test_the_anthropic_route_gets_the_same_answer(self):
        code, body = req(self.url + "/v1/messages", "POST", {"model": "alpha", "max_tokens": 8,
                                                             "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 503)
        self.assertEqual(body.get("error", {}).get("code"), "model_loading")


class LoadedShellCase(unittest.TestCase):
    """A shell that somehow has a live engine (MockEngine): svc.loaded() is True, so the gate steps aside
    and the engine serves - the load-on-request path must not fire on a server that already has a model."""

    @classmethod
    def setUpClass(cls):
        cls.svc = Service(MockEngine(ByteTokenizer(), "hi"), ByteTokenizer(), ChatTemplate(TEMPLATE))
        cls.svc.router_shell = True
        cls.httpd = serve(cls.svc, port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_a_loaded_shell_serves_instead_of_refusing(self):
        def never(s, cfg, body):
            raise AssertionError("the autoload gate ran on a shell that already has a live engine")

        with mock.patch.object(net_pool, "model_load", never):
            code, body = req(self.url + "/v1/chat/completions", "POST",
                             {"model": "alpha", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200)                                # MockEngine answers, as in normal mode
        self.assertNotIn("model_loading", json.dumps(body))


class NormalModeCase(unittest.TestCase):
    """No shell flag: the gate (and the autoload) stays inert - normal servers are unaffected."""

    @classmethod
    def setUpClass(cls):
        cls.svc = Service(MockEngine(ByteTokenizer(), "hi"), ByteTokenizer(), ChatTemplate(TEMPLATE))
        cls.httpd = serve(cls.svc, port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_gate_inert_without_the_shell_flag(self):
        with mock.patch.object(net_pool, "model_load",
                               side_effect=AssertionError("autoload ran in normal mode")) as spy:
            code, body = req(self.url + "/v1/chat/completions", "POST",
                             {"model": "alpha", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200)
        spy.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)