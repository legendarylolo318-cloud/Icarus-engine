# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Router mode (step 2): the shell.  NullEngine's contract, the 503 model_not_loaded gate, the endpoints that
keep working in the shell (the UI, the registry, /v1/status), and the gate's inertness in normal mode.  No GPU
and no engine process: in-process serve(port=0) against fakes (the test_research_run harness), plus one
subprocess smoke of _main with a router config.  Run with the project venv - Service's ByteTokenizer path pulls
in strata_tokenizer, whose deps live there:
    .venv/bin/python tools/test_router_mode.py"""
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ROUTER_NO_MODEL_PATHS, ByteTokenizer, MockEngine, NullEngine, RouterNoModel, Service,  # noqa: E402
                          serve)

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


class NullEngineCase(unittest.TestCase):
    def test_contract(self):
        e = NullEngine()
        self.assertFalse(e.alive())                 # Service.loaded() reads this
        self.assertTrue(e.unloaded)                 # /props and _models read it as "not running"
        self.assertEqual(e.max_context, 0)
        self.assertEqual(e.batch, 0)
        self.assertEqual(e.info, {})
        self.assertFalse(hasattr(e, "restart"))     # v1_status's auto_load stays False
        self.assertFalse(hasattr(e, "vram"))        # /v1/vram answers "cannot resize", not a crash
        e.close()                                   # a no-op: nothing was ever started

    def test_generate_raises_router_no_model(self):
        e = NullEngine()
        with self.assertRaises(RouterNoModel):
            list(e.generate([1], 4, {}, threading.Event()))

    def test_gate_list_leaves_the_control_plane_alone(self):
        for safe in ("/models/load", "/models/unload", "/settings", "/switcher", "/lb/enable", "/helpers/pair",
                     "/metrics", "/v1/status"):
            self.assertNotIn(safe, ROUTER_NO_MODEL_PATHS)
        for gated in ("/v1/chat/completions", "/v1/messages", "/v1/load", "/v1/vram", "/load", "/unload"):
            self.assertIn(gated, ROUTER_NO_MODEL_PATHS)


class ShellHttpCase(unittest.TestCase):
    """A real HTTP server (port 0) over a NullEngine Service flagged router_shell."""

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

    def test_inference_and_load_controls_refuse_with_503(self):
        for path in ("/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/messages/count_tokens",
                     "/v1/responses", "/v1/images/generations", "/v1/vram", "/v1/load", "/v1/unload",
                     "/load", "/unload"):
            code, body = req(self.url + path, "POST", {})
            self.assertEqual(code, 503, path)
            err = body.get("error", {})
            self.assertEqual(err.get("code"), "model_not_loaded", path)
            self.assertIn("router mode", err.get("message", ""), path)

    def test_status_health_and_monitor_work(self):
        code, st = req(self.url + "/v1/status")
        self.assertEqual(code, 200)
        self.assertTrue(st["router"])
        self.assertEqual(st["model"], "")
        self.assertFalse(st["loaded"])
        self.assertFalse(st["auto_load"])
        code, health = req(self.url + "/health")
        self.assertEqual(code, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["model"], "")
        self.assertEqual(req(self.url + "/metrics")[0], 200)     # the Monitor tab keeps working
        self.assertEqual(req(self.url + "/slots")[0], 200)
        self.assertEqual(req(self.url + "/props")[0], 200)       # the web app gets its props (is_sleeping)
        self.assertEqual(req(self.url + "/")[0], 200)            # and the page itself

    def test_models_list_shows_the_registry_as_unloaded(self):
        rows = {"models": [{"id": "alpha"}, {"id": "beta", "size_gb": 12.5}, {"no_id": 1}], "active": None}
        with mock.patch("serve.net_pool.registry", return_value=rows):
            code, body = req(self.url + "/v1/models")
            self.assertEqual(code, 200)
            self.assertEqual(body["object"], "list")
            self.assertEqual([m["id"] for m in body["data"]], ["alpha", "beta"])   # rows without an id drop out
            for m in body["data"]:
                self.assertEqual(m["status"]["value"], "unloaded")
                self.assertFalse(m["router"]["loaded"])
            code, one = req(self.url + "/v1/models/alpha")        # OpenAI's retrieve goes through _models()
            self.assertEqual(code, 200)
            self.assertEqual(one["id"], "alpha")
            code, missing = req(self.url + "/v1/models/nope")
            self.assertEqual(code, 404)
            self.assertEqual(missing["error"]["code"], "model_not_found")

    def test_models_list_survives_a_broken_registry(self):
        with mock.patch("serve.net_pool.registry", side_effect=RuntimeError("boom")):
            code, body = req(self.url + "/v1/models")
            self.assertEqual(code, 200)
            self.assertEqual(body["data"], [])


class NormalModeCase(unittest.TestCase):
    """The same server without the shell flag: the gate must be inert (the MockEngine answers)."""

    @classmethod
    def setUpClass(cls):
        cls.svc = Service(MockEngine(ByteTokenizer(), "hi"), ByteTokenizer(), ChatTemplate(TEMPLATE))
        cls.httpd = serve(cls.svc, port=0)
        cls.url = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_gate_inert_and_status_says_so(self):
        code, st = req(self.url + "/v1/status")
        self.assertEqual(code, 200)
        self.assertFalse(st["router"])
        code, body = req(self.url + "/v1/chat/completions", "POST", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(code, 200)                              # no 503 model_not_loaded in normal mode


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class MainSmokeCase(unittest.TestCase):
    """_main with a router config: the server really comes up as a shell (no engine, no pack check, no autotune)."""

    def test_router_config_starts_a_shell(self):
        port = _free_port()
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "router.json"
            cfg.write_text(json.dumps({"router": True}), encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "serve" / "server.py"), "--engine", "xestrata",
                 "--config", str(cfg), "--host", "127.0.0.1", "--port", str(port)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                url = f"http://127.0.0.1:{port}"
                st = None
                deadline = time.time() + 120                     # NFS imports are slow
                while time.time() < deadline:
                    if proc.poll() is not None:
                        self.fail(f"the shell server exited early ({proc.returncode}):\n{proc.stdout.read()}")
                    try:
                        code, st = req(url + "/v1/status")
                        if code == 200:
                            break
                    except Exception:
                        pass
                    time.sleep(0.5)
                self.assertIsNotNone(st, "the shell server never answered /v1/status")
                self.assertTrue(st["router"])
                self.assertFalse(st["loaded"])
                code, body = req(url + "/v1/chat/completions", "POST", {"messages": []})
                self.assertEqual(code, 503)
                self.assertEqual(body["error"]["code"], "model_not_loaded")
                code, body = req(url + "/v1/models")
                self.assertEqual(code, 200)                      # the real registry answers (it never raises)
                self.assertEqual(body["object"], "list")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=10)
                if proc.stdout:
                    proc.stdout.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
