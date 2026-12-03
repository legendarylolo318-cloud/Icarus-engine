# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""A picture where the engine cannot give VRAM back: the reader borrows the VRAM kept free (Service._vision_up)."""
import threading
import time
import types
import unittest
from unittest import mock

from serve import server


class Reader:
    def __init__(self, cpu=True, card="0000:04:00.0"):
        self.elastic, self.elastic_mib, self.elastic_idle_s, self.on_cpu = True, 2048, 120.0, False
        self.spawn = (["icarus-vision", "--gpu", "--gpu-pci", card], None, None)
        self.has_cpu, self.up, self.proc = cpu, False, None

    def alive(self):
        return self.up

    def use_cpu(self):
        self.on_cpu = self.has_cpu
        return self.has_cpu

    def restart(self):
        self.up = True

    def unload(self):
        self.up = False


def service(reader, free, elastic=0):
    s = server.Service.__new__(server.Service)
    s.vision, s.gpu_pci, s.vision_held, s.fifo, s.last_image_at = reader, "0000:04:00.0", False, threading.Lock(), 0.0
    s.engine = types.SimpleNamespace(info={"vram_elastic": elastic}, unload=mock.Mock(),
                                     vram=mock.Mock(side_effect=AssertionError("the engine cannot give VRAM back")))
    s.loaded, s.ensure_loaded, s.free_vram_mib = (lambda: True), mock.Mock(), (lambda: free)
    s._ledger_vision = lambda: None
    return s


class Borrow(unittest.TestCase):
    def test_room_is_borrowed_and_given_back_soon(self):
        s = service(Reader(), server.READER_NEEDS_MIB + server.BORROW_SPARE_MIB)
        s._vision_up()
        self.assertTrue(s.vision.up and not s.vision.on_cpu and s.vision_borrows)
        s.engine.unload.assert_not_called()
        s.last_image_at = time.time()
        self.assertEqual("busy", s._vision_idle_down())
        # long before the 120 s of one the cache makes room for
        s.last_image_at = time.time() - server.BORROW_IDLE_S - 1
        self.assertEqual("down", s._vision_idle_down())
        self.assertFalse(s.vision.up)

    def test_no_room_is_the_processors(self):
        s = service(Reader(), server.READER_NEEDS_MIB + server.BORROW_SPARE_MIB - 1)
        s._vision_up()
        self.assertTrue(s.vision.up and s.vision.on_cpu)
        s.engine.unload.assert_not_called()

    def test_no_room_and_no_processor_reader_loads_the_model_again(self):
        s = service(Reader(cpu=False), 100)
        s.engine.kept_arena = None
        s._vision_up()
        s.engine.unload.assert_called_once()
        s.ensure_loaded.assert_called_once()
        self.assertFalse(s.vision.elastic)

    def test_a_card_of_its_own_asks_nothing_of_the_models(self):
        s = service(Reader(card="0000:00:02.0"), 100)
        s._vision_up()
        self.assertTrue(s.vision.up and not s.vision.on_cpu)
        s.engine.unload.assert_not_called()


if __name__ == "__main__":
    unittest.main()
