# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""The image helper (icarus-image --net-image-serve) as the server and the monitors see it: the engine's options from
the config (images.net_image_args), its INFO lines kept (images.net_line), its load listed with role image
(server.image_helper_stats), the terminal monitor's title for it, and the IMAGE / NEED lines' net fields.

    python -m unittest serve.test_net_image
"""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import images  # noqa: E402
import monitor  # noqa: E402
import server  # noqa: E402


class Args(unittest.TestCase):
    def test_none_without_a_helper(self):
        self.assertEqual([], images.net_image_args({}))
        self.assertEqual([], images.net_image_args({"net_helper": "no"}))
        self.assertEqual([], images.net_image_args({"net_helper": "10.0.0.2", "net_mode": "off"}))

    def test_the_options(self):
        self.assertEqual(["--net-image-helper", "10.0.0.2:5557", "--net-image-mode", "auto"],
                         images.net_image_args({"net_helper": "10.0.0.2:5557"}))
        self.assertEqual(["--net-image-helper", "h", "--net-image-mode", "cfg", "--net-image-wire", "fp32"],
                         images.net_image_args({"net_helper": "h", "net_mode": "cfg", "net_wire": "fp32"}))

    def test_a_wrong_value_is_said(self):
        with self.assertRaises(ValueError):
            images.net_image_args({"net_helper": "h", "net_mode": "fast"})
        with self.assertRaises(ValueError):
            images.net_image_args({"net_helper": "h", "net_wire": "int8"})

    def test_the_command_ends_with_serve(self):
        cfg = {"exe": "icarus-image", "diffusion_model": "d", "vae": "v", "net_helper": "h"}
        eng = types.SimpleNamespace(cfg=cfg)
        cmd = images.ImageEngine.command(eng)
        self.assertEqual("--serve", cmd[-1])
        self.assertIn("--net-image-helper", cmd)
        del cfg["net_helper"]
        self.assertNotIn("--net-image-helper", images.ImageEngine.command(eng))


class Lines(unittest.TestCase):
    def test_state_and_stats(self):
        net: dict = {}
        self.assertTrue(images.net_line("INFO net_helper=10.0.0.2:5557 state=offline", net))
        self.assertEqual(("10.0.0.2:5557", "offline"), (net["address"], net["state"]))
        self.assertTrue(images.net_line('INFO net_stats=10.0.0.2:5557 {"cpu_pct": 12.5, "gpu_name": "RTX 4060"}', net))
        self.assertEqual(12.5, net["stats"]["cpu_pct"])
        self.assertTrue(images.net_line("INFO net_stats=10.0.0.2:5557 not json", net))
        self.assertEqual({}, net["stats"])
        self.assertFalse(images.net_line("STEP 1 8", net))

    def test_image_and_need_fields(self):
        got = images._kv("IMAGE text_s=0.1 sampling_s=9.5 net_mode=pipeline net_k=40 net_s=1.250 net_bytes=123 "
                         "helper_ms=4000.0")
        self.assertEqual(("pipeline", 40, 1.25, 123), (got["net_mode"], got["net_k"], got["net_s"], got["net_bytes"]))
        self.assertEqual(512, images._kv("NEED least_mib=1 full_mib=2 net_mib=512")["net_mib"])


class Status(unittest.TestCase):
    def test_listed_with_role_image(self):
        eng = types.SimpleNamespace(net={"address": "10.0.0.2:5557", "state": "online", "stats_at": 100.0,
                                         "stats": {"cpu_pct": 7}})
        idle = types.SimpleNamespace(net={})
        imgs = types.SimpleNamespace(gens={"a": types.SimpleNamespace(engine=eng),
                                           "b": types.SimpleNamespace(engine=idle)})
        rows = server.image_helper_stats(imgs, now=101.0)
        self.assertEqual(1, len(rows))
        self.assertEqual(("10.0.0.2:5557", "image", 7), (rows[0]["address"], rows[0]["role"], rows[0]["cpu_pct"]))
        self.assertEqual([], server.image_helper_stats(imgs, now=200.0))
        self.assertEqual([], server.image_helper_stats(None))

    def test_the_monitor_names_it(self):
        d = {"engine": {"model": "m"}, "live": {"state": "idle"},
             "helpers": [{"address": "10.0.0.2:5557", "local": False, "age_s": 1, "role": "image", "cpu_pct": 3}]}
        s = monitor.screen(d, "here")
        self.assertIn("Image helper PC  10.0.0.2:5557", s)
        self.assertNotIn("compute a part of its experts", s)


if __name__ == "__main__":
    unittest.main()
