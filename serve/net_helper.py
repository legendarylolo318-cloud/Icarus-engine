# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""This PC as another PC's helper (setup's --helper): icarus-net-worker as a service of this user that starts by
itself, the pairing code, and what the firewall needs.  Nothing here runs sudo or changes the firewall: it says the
command.  docs/NET_EXPERTS.md is the user's guide.  Linux with systemd; elsewhere the worker is started by hand.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
from pathlib import Path

UNIT = "icarus-helper.service"
OLD_UNIT = "xestrata-helper.service"   # the project's earlier name
PORT = 5555


def unit_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "systemd" / "user" / UNIT


def quote(s: str) -> str:
    """One argument of a unit's ExecStart (systemd.service: quotes, %% and $$)."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%").replace("$", "$$") + '"'


def worker_args(port: int = PORT, allow: str = "", model: str = "", mtp: bool = False) -> list[str]:
    args = ["--port", str(port), "--gpu-experts", "auto"]
    if allow:
        args += ["--allow", allow]
    if model:
        args += ["--model", model] + (["--mtp"] if mtp else [])
    return args


def unit_text(exe: Path, lib_dirs: list[str], args: list[str]) -> str:
    env = f'Environment={quote("LD_LIBRARY_PATH=" + os.pathsep.join(lib_dirs))}\n' if lib_dirs else ""
    return ("# written by Icarus's setup (--helper on): this PC computes a part of another PC's model\n"
            "[Unit]\nDescription=Icarus helper\nAfter=network.target\n\n"
            f"[Service]\n{env}ExecStart={' '.join(quote(x) for x in [str(exe), *args])}\n"
            "Restart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n")


def systemctl(*args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return subprocess.CompletedProcess(list(args), 1, "", str(e))


def has_systemd() -> bool:
    return shutil.which("systemctl") is not None and systemctl("show-environment").returncode == 0


def drop_old_unit() -> None:
    """Takes out the service under the earlier name, which holds the same port."""
    p = unit_path().with_name(OLD_UNIT)
    if p.exists():
        systemctl("disable", "--now", OLD_UNIT)
        p.unlink(missing_ok=True)


def turn_on(exe: Path, lib_dirs: list[str], args: list[str]) -> str:
    """Writes the service, starts it and has it start by itself.  "" or why it could not."""
    drop_old_unit()
    p = unit_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(unit_text(exe, lib_dirs, args), encoding="utf-8")
    for step in (("daemon-reload",), ("enable", UNIT), ("restart", UNIT)):
        r = systemctl(*step)
        if r.returncode != 0:
            return f"systemctl --user {' '.join(step)}: {(r.stderr or r.stdout).strip()}"
    return ""


def turn_off() -> str:
    """Stops the service and takes it out.  "" or why it could not."""
    drop_old_unit()
    if not unit_path().exists():
        return ""
    r = systemctl("disable", "--now", UNIT)
    if r.returncode != 0:
        return (r.stderr or r.stdout).strip()
    unit_path().unlink(missing_ok=True)
    systemctl("daemon-reload")
    return ""


def is_on() -> bool:
    return systemctl("is-active", UNIT).stdout.strip() == "active"


def log(lines: int = 5) -> str:
    try:
        return subprocess.run(["journalctl", "--user", "-u", UNIT, "-n", str(lines), "-o", "cat", "--no-pager"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def starts_before_login() -> bool:
    """Whether this user's services run without a login (loginctl enable-linger)."""
    try:
        r = subprocess.run(["loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value"], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired, AttributeError):
        return False
    return r.stdout.strip() == "yes"


def firewall_note(port: int = PORT) -> list[str]:
    """What to run where a firewall this PC is known to have may close the port ([]: none found).  Whether the port is
    open already can often not be asked without administrator rights, so this does not claim it is closed."""
    def active(unit: str) -> bool:
        try:
            return subprocess.run(["systemctl", "is-active", unit], capture_output=True, text=True,
                                  timeout=20).stdout.strip() == "active"
        except (OSError, subprocess.TimeoutExpired):
            return False
    if active("firewalld"):
        return [f"sudo firewall-cmd --add-port={port}/tcp --permanent", "sudo firewall-cmd --reload"]
    if shutil.which("ufw") and active("ufw"):
        return [f"sudo ufw allow {port}/tcp"]
    return []


def addresses() -> list[str]:
    """This PC's addresses on its networks, the one that reaches others first."""
    out: list[str] = []
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))   # nothing is sent: it only chooses the way out
        out.append(s.getsockname()[0])
    except OSError:
        pass
    finally:
        s.close()
    return out


def split_address(text: str) -> tuple[str, int] | None:
    """HOST or HOST:PORT (None: neither)."""
    host, colon, port = text.strip().rpartition(":")
    if not colon:
        host, port = text.strip(), str(PORT)
    if not host or ":" in host or not port.isdigit() or not 0 < int(port) < 65536:
        return None
    return host, int(port)


def ask_machine(exe: Path, env: dict, address: str, timeout: float = 30.0) -> tuple[str, dict]:
    """What the helper at `address` has (the engine's --net-info): ("ok", its free RAM and VRAM in bytes, its threads, the
    link's round trip and speed), or ("unpaired" | "old" | "away", {})."""
    got = split_address(address)
    if got is None:
        return "away", {}
    try:
        r = subprocess.run([str(exe), "--net-info", f"{got[0]}:{got[1]}"], env=env, capture_output=True, text=True,
                           timeout=timeout)
        if r.returncode == 0:
            return "ok", json.loads(r.stdout)
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return "away", {}
    return {3: "unpaired", 5: "old"}.get(r.returncode, "away"), {}


def expert_gb(info: dict) -> float:
    """The GB of experts a helper with `info` holds, as the engine counts it (NetExperts::copy_headroom): its free RAM less
    2 GiB, and nine tenths of its free VRAM."""
    return (max(0, info.get("ram_free", 0) - (2 << 30)) + 0.9 * info.get("vram_free", 0)) / 1e9


def set_host_args(args: list, address: str, insecure: bool) -> None:
    """The engine's arguments in `args` for the helper at `address` ("" or "no": none)."""
    for name, width in (("--net-experts", 2), ("--net-experts-insecure", 1)):
        while name in args:
            at = args.index(name)
            del args[at:at + width]
    got = split_address(address) if address and address != "no" else None
    if got is not None:
        args += ["--net-experts", f"{got[0]}:{got[1]}"] + (["--net-experts-insecure"] if insecure else [])
