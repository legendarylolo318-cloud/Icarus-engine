# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""This PC's other GPUs as helpers of the text model: a worker (icarus-net-worker) for each, which holds and computes
the experts used most after the first GPU's (NetGroup).  A process and one GPU each, so cards of different makers need
not share a runtime.  It listens on 127.0.0.1 alone, and keeps experts in its VRAM only: the RAM is the engine's own
copy's.

The config's "gpu_helpers": the PCI addresses, as setup found them (false or none: off).
"""
from __future__ import annotations

import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from serve import gpu_select, idle_watch

READY_S = 30.0


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def answers(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def worker_args(exe: Path, port: int) -> list[str]:
    return [str(exe), "--port", str(port), "--bind", "127.0.0.1", "--insecure", "--allow", "any",
            "--gpu-experts", "auto", "--ram-gib", "0", "--workers", "1", "--cache", "off", "--no-keep-awake"]


def with_addresses(args: list[str], addresses: list[str]) -> list[str]:
    """The engine's arguments with these workers before the ones it names: the GPUs here take the most used experts."""
    if not addresses:
        return args
    out = list(args)
    if "--net-experts" in out[:-1]:
        at = out.index("--net-experts") + 1
        out[at] = ",".join([*addresses, out[at]])
    else:
        out += ["--net-experts", ",".join(addresses)]
    return out


class LocalHelpers:
    def __init__(self, engine_exe: str, env: dict, cards: list[str], log=None, say=print):
        self.exe = Path(engine_exe).with_name("icarus-net-worker" + (".exe" if os.name == "nt" else ""))
        self.env, self.log, self.say = env, log, say
        self.closed = False
        self.lock = threading.Lock()
        self.running: list[dict] = []
        for pci in dict.fromkeys(str(c).lower() for c in cards):
            try:
                one: dict[str, Any] = {"pci": pci, "port": free_port(), "env": gpu_select.scope(engine_exe, env, pci),
                                       "proc": None}
                self._start(one)
            except (OSError, ValueError) as e:
                say(f"[icarus] the GPU {pci} does not help the text model: {e}", flush=True)
                continue
            deadline = time.monotonic() + READY_S
            while not answers(one["port"]) and one["proc"].poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
            if not answers(one["port"]):
                self._end(one)
                say(f"[icarus] the GPU {pci} does not help the text model: its worker did not start (the engine's log "
                    "says why)", flush=True)
                continue
            self.running.append(one)
            say(f"[icarus] the GPU {pci} helps the text model with experts of its own", flush=True)
        if self.running:
            idle_watch.watch.add(5.0, self._check, repeat=True)

    @property
    def addresses(self) -> list[str]:
        return [f"127.0.0.1:{one['port']}" for one in self.running]

    def _start(self, one: dict) -> None:
        one["proc"] = subprocess.Popen(worker_args(self.exe, one["port"]), env=one["env"], stdin=subprocess.DEVNULL,
                                       stdout=self.log or subprocess.DEVNULL, stderr=self.log or subprocess.DEVNULL)

    def _end(self, one: dict) -> None:
        p = one["proc"]
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()

    def _check(self) -> None:
        """One that ended is started again: the engine takes it in between replies."""
        with self.lock:
            for one in self.running:
                if not self.closed and one["proc"].poll() is not None:
                    self.say(f"[icarus] the helper on the GPU {one['pci']} ended; starting it again", flush=True)
                    try:
                        self._start(one)
                    except OSError:
                        pass                                # tried again at the next turn

    def close(self) -> None:
        with self.lock:
            self.closed = True
            for one in self.running:
                self._end(one)
