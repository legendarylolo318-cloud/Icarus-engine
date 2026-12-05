# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""setup's image helper options (--image-net-*): what they write into the images section (setup.image_net_config),
their place in OPTIONS (the window's fields, tools/image/install.py's options without "image-"), and that the engine's
options the server builds from that section are the ones the engine takes.

    python -m unittest tools.test_setup_image_net
"""
import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402
from serve import images  # noqa: E402


def ns(**kw):
    base = {"image_net_helper": None, "image_net_mode": None, "image_net_wire": None}
    base.update(kw)
    return argparse.Namespace(**base)


class Config(unittest.TestCase):
    def test_nothing_without_a_helper(self):
        self.assertEqual({}, setup.image_net_config(ns()))
        self.assertEqual({}, setup.image_net_config(ns(image_net_helper="no", image_net_mode="cfg")))
        self.assertEqual({}, setup.image_net_config(argparse.Namespace()))

    def test_the_section(self):
        got = setup.image_net_config(ns(image_net_helper=" 10.0.0.2:5557 ", image_net_wire="fp32"))
        self.assertEqual({"net_helper": "10.0.0.2:5557", "net_mode": "auto", "net_wire": "fp32"}, got)
        self.assertEqual(["--net-image-helper", "10.0.0.2:5557", "--net-image-mode", "auto", "--net-image-wire",
                          "fp32"], images.net_image_args(got))

    def test_the_options(self):
        for name in ("image-net-helper", "image-net-mode", "image-net-wire"):
            o = setup.OPTION[name]
            self.assertEqual("images", o["place"], name)
            self.assertIn("images", o.get("when", []), name)
        self.assertEqual("auto", setup.OPTION["image-net-mode"]["default"])
        modes = [v for v, _ in setup.OPTION["image-net-mode"]["choices"]]
        self.assertEqual(list(images.NET_MODES), modes)
        wires = [v for v, _ in setup.OPTION["image-net-wire"]["choices"]]
        self.assertEqual(list(images.NET_WIRES), wires)

    def test_the_command_line(self):
        ap = argparse.ArgumentParser()
        setup.option_args(ap)
        a = ap.parse_args(["--image-net-helper", "pc2", "--image-net-mode", "pipeline", "--image-net-wire", "bf16"])
        self.assertEqual(("pc2", "pipeline", "bf16"), (a.image_net_helper, a.image_net_mode, a.image_net_wire))


if __name__ == "__main__":
    unittest.main()
