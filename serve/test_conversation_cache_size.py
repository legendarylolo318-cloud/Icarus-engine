# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/test_conversation_cache_size.py - the conversation cache grows with the PC's RAM (upstream #7044).

The server passes the engine's own `--conversation-cache-mib N` only when N is above 8192, from the PC's RAM and the
model's size; every other start is left as it was: a small PC, a model that fills the RAM, an explicit setting,
parking turned off, an engine program without the option, an unreadable RAM figure.

    python -m unittest serve.test_conversation_cache_size -v
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import serve.server as server  # noqa: E402
from serve import conversation_cache_size as C  # noqa: E402

GIB = 1024


class Budget(unittest.TestCase):
    def test_a_big_pc_gets_a_share_of_its_ram(self):
        # 256 GiB, 240 free, a 100 GiB model: 40 % of (240 - 100 - 4 - 2.5) = 53.4 GiB; a quarter of the RAM is 64 GiB
        mib = C.budget_mib(256 * GIB, 240 * GIB, 100 * GIB)
        self.assertEqual(mib, 54528)
        self.assertEqual(mib % 256, 0)

    def test_a_quarter_of_the_ram_is_the_most(self):
        self.assertEqual(C.budget_mib(128 * GIB, 120 * GIB, 20 * GIB), 32 * GIB)

    def test_the_ceiling(self):
        self.assertEqual(C.budget_mib(2048 * GIB, 2000 * GIB, 100 * GIB), C.CEILING_MIB)

    def test_never_below_the_engines_eight_gib(self):
        self.assertIsNone(C.budget_mib(32 * GIB, 28 * GIB, 0))            # a quarter of 32 GiB is not above the cap
        self.assertIsNone(C.budget_mib(64 * GIB, 55 * GIB, 40 * GIB))     # the model fills the RAM
        self.assertIsNone(C.budget_mib(16 * GIB, 12 * GIB, 4 * GIB))
        self.assertIsNone(C.budget_mib(64 * GIB, 30 * GIB, 60 * GIB))     # more model than free RAM
        self.assertIsNone(C.budget_mib(0, 0, 0))
        self.assertIsNone(C.budget_mib(256 * GIB, 0, 0))

    def test_a_bigger_floor_leaves_less(self):
        self.assertLess(C.budget_mib(256 * GIB, 240 * GIB, 100 * GIB, 20 * GIB),
                        C.budget_mib(256 * GIB, 240 * GIB, 100 * GIB))

    def test_growth_follows_the_ram(self):
        last = 0
        for total in (48, 64, 96, 128, 192, 256, 384, 512):
            mib = C.budget_mib(total * GIB, total * GIB * 0.9, 30 * GIB) or 0
            self.assertGreaterEqual(mib, last, total)
            last = mib
        self.assertGreater(last, 64 * GIB)


class Args(unittest.TestCase):
    BIG = (256.0 * GIB, 240.0 * GIB)

    def folder(self) -> Path:
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        return Path(d.name)

    def with_model(self, size_mib=0.0, name="model.gguf") -> str:
        f = self.folder() / name
        with open(f, "wb") as h:
            h.truncate(int(size_mib * (1 << 20)))
        return str(f)

    def test_the_option_is_added_on_a_big_pc(self):
        said: list[str] = []
        args = ["--native", self.with_model(1), "--max-context", "262144"]
        out = C.args_with_budget(args, ram=self.BIG, say=said.append)
        self.assertEqual(out[:len(args)], args)
        self.assertEqual(out[-2], "--conversation-cache-mib")
        self.assertGreater(int(out[-1]), 8192)
        self.assertEqual(len(said), 1)
        self.assertIn(out[-1], said[0])
        self.assertEqual(len(args), 4)                                    # the caller's list is not changed

    def test_every_shard_of_a_split_gguf_counts(self):
        d = self.folder()
        for i in (1, 2, 3):
            with open(d / f"M-0000{i}-of-00003.gguf", "wb") as h:
                h.truncate(2 << 20)
        self.assertAlmostEqual(C.model_mib(["--native", str(d / "M-00001-of-00003.gguf")]), 6.0)

    def test_the_model_size_is_taken_off_the_free_ram(self):
        args = ["--native", self.with_model(1)]
        small = int(C.args_with_budget(args, ram=self.BIG)[-1])
        with mock.patch.object(C, "model_mib", return_value=100.0 * GIB):
            big = int(C.args_with_budget(args, ram=self.BIG)[-1])
        self.assertGreater(small, big)

    def test_a_small_pc_is_left_alone(self):
        args = ["--native", self.with_model(1)]
        self.assertIs(C.args_with_budget(args, ram=(16.0 * GIB, 12.0 * GIB)), args)
        self.assertIs(C.args_with_budget(args, ram=(0.0, 0.0)), args)

    def test_what_the_person_set_is_never_touched(self):
        for extra in (["--conversation-cache-mib", "0"], ["--conversation-cache-mib", "24576"],
                      ["--prompt-cache", "0"], ["--conversation-cache-slots", "0"]):
            args = ["--native", self.with_model(1), *extra]
            self.assertIs(C.args_with_budget(args, ram=self.BIG), args, extra)
        args = ["--native", self.with_model(1), "--prompt-cache", "6", "--conversation-cache-slots", "2"]
        self.assertEqual(C.args_with_budget(args, ram=self.BIG)[-2], "--conversation-cache-mib")

    def test_the_switch_in_the_environment(self):
        args = ["--native", self.with_model(1)]
        with mock.patch.dict("os.environ", {"XESTRATA_NO_AUTO_CONVERSATION_CACHE": "1"}):
            self.assertIs(C.args_with_budget(args, ram=self.BIG), args)

    def test_a_missing_model_file_counts_as_nothing(self):
        self.assertEqual(C.model_mib(["--native", "/no/such/file.gguf"]), 0.0)
        self.assertEqual(C.model_mib(["--max-context", "4096"]), 0.0)


class EngineArgs(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        model = Path(d.name) / "m.gguf"
        model.write_bytes(b"x" * 1024)
        self.cfg = {"exe": "icarus-engine", "args": ["--native", str(model), "--max-context", "8192"]}
        p = mock.patch.object(C, "host_ram_mib", return_value=(256.0 * GIB, 240.0 * GIB))
        p.start()
        self.addCleanup(p.stop)

    def args(self, cfg=None, has=True):
        with mock.patch.object(server, "engine_has_text", return_value=has), mock.patch("builtins.print"):
            return server.engine_args(cfg or self.cfg)

    def value(self, args):
        return args[args.index("--conversation-cache-mib") + 1] if "--conversation-cache-mib" in args else None

    def test_a_big_pc_with_an_engine_that_has_the_option(self):
        self.assertGreater(int(self.value(self.args())), 8192)

    def test_the_other_arguments_are_what_they_were(self):
        with_it = self.args()
        with mock.patch.dict("os.environ", {"XESTRATA_NO_AUTO_CONVERSATION_CACHE": "1"}):
            plain = self.args()
        self.assertNotIn("--conversation-cache-mib", plain)
        i = with_it.index("--conversation-cache-mib")
        self.assertEqual(with_it[:i] + with_it[i + 2:], plain)

    def test_an_engine_without_the_option_or_an_unreadable_one_gets_nothing(self):
        self.assertNotIn("--conversation-cache-mib", self.args(has=False))
        self.assertNotIn("--conversation-cache-mib", self.args(has=None))

    def test_the_configs_own_value_stays(self):
        out = self.args({**self.cfg, "args": [*self.cfg["args"], "--conversation-cache-mib", "24576"]})
        self.assertEqual(out.count("--conversation-cache-mib"), 1)
        self.assertEqual(self.value(out), "24576")
        self.assertEqual(self.value(self.args({**self.cfg, "conversation_cache_mib": 0})), "0")


if __name__ == "__main__":
    unittest.main()
