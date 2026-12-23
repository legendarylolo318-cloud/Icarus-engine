# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Unit tests for serve/runconfig.py custom_args support and per-model /config routing.

    .venv/bin/python -m unittest serve.test_runconfig
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import inkling_kind, net_pool, runconfig  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, NullEngine, Service, engine_args, serve, vram_elastic_key  # noqa: E402

TEMPLATE = ROOT / "serve" / "test_chat_template.jinja"


def _req(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=15) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        raw = e.read()
        e.close()
        return e.code, json.loads(raw or b"{}")


class CustomArgsUnit(unittest.TestCase):
    def test_custom_args_round_trip_and_multiline(self):
        cfg = {"exe": "/x/icarus-engine", "args": ["--native", "/m.gguf"]}
        new, changed = runconfig.apply(cfg, {"custom_args": "--layer-split auto\n--split-device 0000:03:00.0"}, "model")
        self.assertEqual(changed, ["custom_args"])
        self.assertEqual(new["custom_args"], "--layer-split auto --split-device 0000:03:00.0")
        v = runconfig.view(new, Path("/tmp/xestrata-qwen4.json"))
        row = next(k for k in v["keys"] if k["key"] == "custom_args")
        self.assertEqual(row["value"], "--layer-split auto --split-device 0000:03:00.0")
        self.assertEqual(row["scopes"], ["model"])

        cleared, changed2 = runconfig.apply(new, {"custom_args": "   "}, "model")
        self.assertEqual(changed2, ["custom_args"])
        self.assertNotIn("custom_args", cleared)

    def test_custom_args_quoted_token_and_list(self):
        self.assertEqual(
            runconfig.parse_custom_args('--expert-profile "/tmp/my profile.bin" --max-context 32768'),
            ["--expert-profile", "/tmp/my profile.bin", "--max-context", "32768"],
        )
        new, _ = runconfig.apply({}, {"custom_args": ["--max-context", "32768"]}, "model")
        self.assertEqual(new["custom_args"], "--max-context 32768")

    def test_custom_args_rejects_bad_values_and_global_scope(self):
        for bad in ('--flag "unclosed', "bad\x00arg", "x" * 5000, 123, ["--ok", ""]):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    runconfig.check("custom_args", bad, {})
        with self.assertRaises(ValueError):
            runconfig.apply({}, {"custom_args": "--max-context 8192"}, "global")

    def test_engine_args_appends_custom_args(self):
        base = {"args": ["--native", "/m.gguf"], "vram_elastic": False, "session_save_reclaim": False,
                "expert_profile_save": False}
        got = engine_args({**base, "custom_args": "--layer-split auto --split-device 0000:03:00.0"})
        self.assertEqual(got, ["--native", "/m.gguf", "--layer-split", "auto", "--split-device", "0000:03:00.0"])

    def test_inkling_engine_args_includes_custom_args(self):
        cfg = {"arch": inkling_kind.ARCH, "args": ["--native", "/m.strata"], "custom_args": "--max-context 16384"}
        got = inkling_kind.engine_args(cfg, announce=False)
        self.assertIn("--max-context", got)
        self.assertEqual(got[got.index("--max-context") + 1], "16384")

    def test_vram_elastic_key_changes_with_custom_args(self):
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "icarus-engine"
            exe.write_bytes(b"bin")
            base = {"exe": str(exe), "args": ["--native", "/m.gguf"]}
            self.assertNotEqual(vram_elastic_key(base),
                                vram_elastic_key({**base, "custom_args": "--layer-split auto"}))

    def test_parallel_flag_round_trip_and_engine_args(self):
        base = {"args": ["--native", "/m.gguf"], "vram_elastic": False, "session_save_reclaim": False,
                "expert_profile_save": False}
        # Default / "auto" reads as None with default=1 metadata
        v0 = runconfig.view({**base, "parallel": "auto"}, Path("/tmp/xestrata-m.json"))
        row0 = next(k for k in v0["keys"] if k["key"] == "parallel")
        self.assertIsNone(row0["value"])
        self.assertEqual((row0["kind"], row0["min"], row0["step"], row0["default"]), ("number", 1, 1, 1))
        self.assertNotIn("--batch", engine_args({**base, "parallel": "auto"}))

        # Setting parallel=3 emits --batch 3
        cfg3, changed = runconfig.apply(base, {"parallel": 3}, "model")
        self.assertEqual(changed, ["parallel"])
        self.assertEqual(cfg3["parallel"], 3)
        self.assertEqual(engine_args(cfg3)[-2:], ["--batch", "3"])

        # Setting parallel=1 disables batching and removes stale --batch from args
        cfg_batch = {**base, "args": ["--native", "/m.gguf", "--batch", "4"]}
        self.assertEqual(runconfig.value_of(cfg_batch, "parallel"), 4)
        cfg1, changed1 = runconfig.apply(cfg_batch, {"parallel": 1}, "model")
        self.assertEqual(changed1, ["parallel"])
        self.assertEqual(cfg1["parallel"], 1)
        self.assertNotIn("--batch", cfg1["args"])
        self.assertNotIn("--batch", engine_args(cfg1))

        # Clearing parallel removes it and falls back to default (1)
        cleared, changed2 = runconfig.apply(cfg3, {"parallel": None}, "model")
        self.assertEqual(changed2, ["parallel"])
        self.assertNotIn("parallel", cleared)
        self.assertNotIn("--batch", engine_args(cleared))

        # Invalid values and global scope rejected
        for bad in (0, -2, 1.5, "3", True, False):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    runconfig.check("parallel", bad, {})
        with self.assertRaises(ValueError):
            runconfig.apply({}, {"parallel": 2}, "global")


class PerModelConfigEndpoint(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.conf = Path(self.tmp.name)
        self.router_cfg = self.conf / "router.json"
        self.router_cfg.write_text(json.dumps({"router": True, "host": "127.0.0.1", "port": 8095}), encoding="utf-8")
        self.model_file = self.conf / "qwen4-35B-A3B.gguf"
        self.model_file.write_bytes(b"gguf")
        self.model_cfg = self.conf / "xestrata-qwen4-35b-a3b.json"
        self.model_cfg.write_text(json.dumps({
            "exe": "/x/icarus-engine",
            "args": ["--native", str(self.model_file)],
            "model_name": "qwen4-35B-A3B",
        }), encoding="utf-8")
        self.settings_file = self.conf / "settings.json"
        self.svc = Service(NullEngine(), ByteTokenizer(), ChatTemplate(TEMPLATE), model_name="")
        self.svc.router_shell = True
        self.svc.config_path = str(self.router_cfg)
        self.svc.settings_path = self.settings_file
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.rows = [
            {"id": "qwen4-35B-A3B", "title": "Qwen4-35B-A3B", "path": str(self.model_file),
             "_files": [str(self.model_file)], "family": "gguf"},
            {"id": "unconfigured-model", "title": "Unconfigured", "path": str(self.conf / "missing.gguf"),
             "_files": [str(self.conf / "missing.gguf")], "family": "gguf"},
        ]

    def test_router_mode_edits_named_model_config_not_router_json(self):
        with mock.patch.object(net_pool, "registry", return_value={"models": self.rows, "active": None}):
            code, view = _req(self.url + "/config?model=qwen4-35B-A3B")
            self.assertEqual(code, 200)
            self.assertEqual(view["file"], self.model_cfg.name)

            code, saved = _req(self.url + "/config", "POST", {
                "model": "qwen4-35B-A3B",
                "scope": "model",
                "set": {"custom_args": "--layer-split auto --split-device 0000:03:00.0"},
            })
            self.assertEqual(code, 200)
            self.assertEqual(saved["changed"], ["custom_args"])
            self.assertEqual(saved["file"], self.model_cfg.name)

        # Model config updated, router.json untouched.
        on_disk = json.loads(self.model_cfg.read_text(encoding="utf-8"))
        self.assertEqual(on_disk["custom_args"], "--layer-split auto --split-device 0000:03:00.0")
        router_on_disk = json.loads(self.router_cfg.read_text(encoding="utf-8"))
        self.assertNotIn("custom_args", router_on_disk)

    def test_router_mode_refuses_model_scope_save_without_model_id(self):
        code, body = _req(self.url + "/config", "POST", {
            "scope": "model",
            "set": {"custom_args": "--layer-split auto"},
        })
        self.assertEqual(code, 400)
        self.assertIn("router mode", body["error"]["message"])
        self.assertNotIn("custom_args", json.loads(self.router_cfg.read_text(encoding="utf-8")))

    def test_unconfigured_and_unknown_model_return_404(self):
        with mock.patch.object(net_pool, "registry", return_value={"models": self.rows, "active": None}):
            code, body = _req(self.url + "/config?model=unconfigured-model")
            self.assertEqual(code, 404)
            self.assertIn("Setup", body["error"]["message"])

            code, body = _req(self.url + "/config?model=no-such-model")
            self.assertEqual(code, 404)
            self.assertIn("no-such-model", body["error"]["message"])


if __name__ == "__main__":
    unittest.main()
