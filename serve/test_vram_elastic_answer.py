# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The engine's answer about --vram-elastic, remembered for the next start (note_vram_elastic)."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import server


class Answer(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.exe = Path(d.name, "engine")
        self.exe.write_text("a")
        self.cfg = {"exe": str(self.exe), "gpu_pci": "0000:04:00.0", "vision": {"gpu": True}}
        p = mock.patch.object(server.places, "user_dir", return_value=Path(d.name, "state"))
        p.start()
        self.addCleanup(p.stop)

    def test_remembered_for_this_engine_and_gpu(self):
        self.assertIsNone(server.vram_elastic_answer(self.cfg))
        server.note_vram_elastic(self.cfg, {"vram_elastic": "0"})
        self.assertIs(server.vram_elastic_answer(self.cfg), False)
        self.assertIsNone(server.vram_elastic_answer({**self.cfg, "gpu_pci": "0000:05:00.0"}))
        self.assertIsNone(server.vram_elastic_answer({**self.cfg, "args": ["--resident-experts"]}))   # another mode
        server.note_vram_elastic({**self.cfg, "args": ["--x"]}, {"vram_elastic": 1})
        self.assertIs(server.vram_elastic_answer(self.cfg), False)                                    # each its own
        server.note_vram_elastic(self.cfg, {"vram_elastic": 1})
        self.assertIs(server.vram_elastic_answer(self.cfg), True)
        os.utime(self.exe, ns=(1, 1))                                    # another build: asked again
        self.assertIsNone(server.vram_elastic_answer(self.cfg))

    def test_no_answer_is_not_remembered(self):
        server.note_vram_elastic(self.cfg, {})
        server.note_vram_elastic({**self.cfg, "vram_elastic": False}, {"vram_elastic": "0"})   # it was not asked
        self.assertIsNone(server.vram_elastic_answer(self.cfg))


if __name__ == "__main__":
    unittest.main()
