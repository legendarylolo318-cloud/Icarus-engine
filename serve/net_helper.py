# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""This PC as another PC's helper (setup's --helper): icarus-net-worker as a service of this user that starts by
itself (and beside it the image engine's helper, `icarus-image --net-image-serve` on its own port, where this PC has
the image engine), the pairing code, and what the firewall needs.  Nothing here runs sudo or changes the firewall: it says the
command.  docs/NET_EXPERTS.md is the user's guide.  Linux with systemd, and Windows: there an entry in the user's
login programs (HKCU's Run key, no administrator rights) starts this file's runner (pythonw, no window), which starts
the worker and starts it again when it fails.
"""
from __future__ import annotations

import ipaddress
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WIN = os.name == "nt"
UNIT = "icarus-helper.service"
RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"   # Windows: the user's login programs
RUN_NAME = "Icarus helper"
LOG_MAX = 4 << 20                      # Windows: the runner's log starts again above this
OLD_UNIT = "xestrata-helper.service"   # the project's earlier name
PORT = 5555
IMAGE_UNIT = "icarus-image-helper.service"   # the image helper (include/strata/image/net_image.hpp)
IMAGE_PORT = 5557


def unit_path(unit: str = UNIT) -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "systemd" / "user" / unit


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


def image_args(port: int = IMAGE_PORT, allow: str = "") -> list[str]:
    """The image helper's arguments (icarus-image --net-image-serve)."""
    return ["--net-image-serve", "--port", str(port)] + (["--allow", allow] if allow else [])


def unit_text(exe: Path, lib_dirs: list[str], args: list[str], name: str = "Icarus helper") -> str:
    env = f'Environment={quote("LD_LIBRARY_PATH=" + os.pathsep.join(lib_dirs))}\n' if lib_dirs else ""
    return ("# written by Icarus's setup (--helper on): this PC computes a part of another PC's model\n"
            f"[Unit]\nDescription={name}\nAfter=network.target\n\n"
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


def win_dir() -> Path:
    """Windows: the helper's folder (its settings, the runner's process id and the log), beside setup's state."""
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local") / "xestrata" / "helper"


def win_set_run(command: str | None) -> None:
    """Windows: the login entry that starts the runner (None takes it out)."""
    import winreg                                    # Windows' own module
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as k:
        if command is None:
            try:
                winreg.DeleteValue(k, RUN_NAME)
            except FileNotFoundError:
                pass
        else:
            winreg.SetValueEx(k, RUN_NAME, 0, winreg.REG_SZ, command)


def win_runner() -> list[str]:
    """Windows: the runner's command: this file under pythonw (no console window) where it is there."""
    py = Path(sys.executable)
    pyw = py.with_name("pythonw.exe")
    return [str(pyw if pyw.exists() else py), str(Path(__file__).resolve()), "--run-helper"]


def win_runner_pid() -> int:
    """Windows: the running runner's process id (0: none)."""
    try:
        import psutil
    except ImportError:
        return 0
    try:
        pid = int((win_dir() / "helper.pid").read_text(encoding="utf-8").strip())
        return pid if "--run-helper" in " ".join(psutil.Process(pid).cmdline()) else 0
    except (OSError, ValueError, psutil.Error):   # no file, an old id, a process gone
        return 0


def win_turn_on(exe: Path, lib_dirs: list[str], args: list[str], image: tuple[Path, list[str]] | None = None) -> str:
    why = win_turn_off()
    if why:
        return why
    d = win_dir()
    d.mkdir(parents=True, exist_ok=True)
    cfg = {"exe": str(exe), "lib_dirs": lib_dirs, "args": args}
    if image is not None:
        cfg["image"] = {"exe": str(image[0]), "args": image[1]}
    (d / "helper.json").write_text(json.dumps(cfg), encoding="utf-8")
    runner = win_runner()
    try:
        win_set_run(subprocess.list2cmdline(runner))
    except OSError as e:
        return f"the login entry could not be written: {e}"
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    subprocess.Popen(runner, creationflags=flags, close_fds=True, stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return ""


def win_turn_off() -> str:
    try:
        win_set_run(None)
    except OSError as e:
        return f"the login entry could not be taken out: {e}"
    pid = win_runner_pid()
    if pid:
        import psutil
        try:
            p = psutil.Process(pid)
            for c in p.children(recursive=True):   # the worker and the image helper
                c.kill()
            p.kill()
        except psutil.Error as e:
            return f"the helper could not be stopped: {e}"
    (win_dir() / "helper.pid").unlink(missing_ok=True)
    return ""


def run_helper() -> int:
    """Windows: the runner the login entry starts.  Runs the worker with the settings win_turn_on wrote, its output in
    helper.log, and starts it again five seconds after it fails; a worker that ends well (exit 0) ends the runner.  The
    image helper, where the settings have one, runs beside it the same way (image-helper.log)."""
    d = win_dir()
    cfg = json.loads((d / "helper.json").read_text(encoding="utf-8"))
    env = dict(os.environ)
    env["PATH"] = os.pathsep.join([*cfg.get("lib_dirs", []), env.get("PATH", "")])
    (d / "helper.pid").write_text(str(os.getpid()), encoding="utf-8")
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)

    def keep(exe: str, args: list[str], log_path: Path) -> int:
        while True:
            if log_path.exists() and log_path.stat().st_size > LOG_MAX:
                log_path.unlink()
            with open(log_path, "a", encoding="utf-8", errors="replace") as out:
                r = subprocess.run([exe, *args], env=env, stdin=subprocess.DEVNULL, stdout=out,
                                   stderr=subprocess.STDOUT, creationflags=no_window)
            if r.returncode == 0:
                return 0
            time.sleep(5)

    try:
        if img := cfg.get("image"):
            import threading
            threading.Thread(target=keep, args=(img["exe"], img["args"], d / "image-helper.log"), daemon=True).start()
        return keep(cfg["exe"], cfg["args"], d / "helper.log")
    finally:
        (d / "helper.pid").unlink(missing_ok=True)


def turn_on(exe: Path, lib_dirs: list[str], args: list[str], image: tuple[Path, list[str]] | None = None) -> str:
    """Writes the service, starts it and has it start by itself; with `image` (its program and arguments) the image
    helper's beside it, else that one is taken out.  "" or why it could not."""
    if WIN:
        return win_turn_on(exe, lib_dirs, args, image)
    drop_old_unit()
    p = unit_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(unit_text(exe, lib_dirs, args), encoding="utf-8")
    steps: list[tuple[str, ...]] = [("daemon-reload",), ("enable", UNIT), ("restart", UNIT)]
    if image is not None:
        unit_path(IMAGE_UNIT).write_text(unit_text(image[0], lib_dirs, image[1], "Icarus image helper"), encoding="utf-8")
        steps += [("enable", IMAGE_UNIT), ("restart", IMAGE_UNIT)]
    elif why := turn_off_image():
        return why
    for step in steps:
        r = systemctl(*step)
        if r.returncode != 0:
            return f"systemctl --user {' '.join(step)}: {(r.stderr or r.stdout).strip()}"
    return ""


def turn_off_image() -> str:
    """Linux: stops the image helper's service and takes it out.  "" or why it could not."""
    if not unit_path(IMAGE_UNIT).exists():
        return ""
    r = systemctl("disable", "--now", IMAGE_UNIT)
    if r.returncode != 0:
        return (r.stderr or r.stdout).strip()
    unit_path(IMAGE_UNIT).unlink(missing_ok=True)
    systemctl("daemon-reload")
    return ""


def turn_off() -> str:
    """Stops the service (and the image helper's) and takes it out.  "" or why it could not."""
    if WIN:
        return win_turn_off()
    drop_old_unit()
    if why := turn_off_image():
        return why
    if not unit_path().exists():
        return ""
    r = systemctl("disable", "--now", UNIT)
    if r.returncode != 0:
        return (r.stderr or r.stdout).strip()
    unit_path().unlink(missing_ok=True)
    systemctl("daemon-reload")
    return ""


def is_on() -> bool:
    if WIN:
        return win_runner_pid() != 0
    return systemctl("is-active", UNIT).stdout.strip() == "active"


def image_is_on() -> bool:
    """Whether the image helper runs (Windows: whether the runner's settings have it and the runner runs)."""
    if WIN:
        try:
            return win_runner_pid() != 0 and "image" in json.loads((win_dir() / "helper.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
    return systemctl("is-active", IMAGE_UNIT).stdout.strip() == "active"


def log(lines: int = 5) -> str:
    if WIN:
        try:
            text = (win_dir() / "helper.log").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.strip().splitlines()[-lines:])
    try:
        return subprocess.run(["journalctl", "--user", "-u", UNIT, "-n", str(lines), "-o", "cat", "--no-pager"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def starts_before_login() -> bool:
    """Whether this user's services run without a login (loginctl enable-linger).  Windows: never (the login entry)."""
    if WIN:
        return False
    try:
        r = subprocess.run(["loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value"], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired, AttributeError):
        return False
    return r.stdout.strip() == "yes"


def firewall_note(port: int = PORT) -> list[str]:
    """What to run where a firewall this PC is known to have may close the port ([]: none found).  Whether the port is
    open already can often not be asked without administrator rights, so this does not claim it is closed.  Windows:
    Windows Defender Firewall's rule, in a Command Prompt run as administrator."""
    if WIN:
        return [f'netsh advfirewall firewall add rule name="Icarus helper" dir=in action=allow protocol=TCP '
                f'localport={port} profile=private']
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


def networks() -> list[ipaddress.IPv4Interface]:
    """This PC's private networks on its own adapters (no VPN, no container), those larger than 1,022 addresses cut to the
    256 around this PC's.  Where the adapters cannot be read (not Linux): the network that reaches others, as a /24."""
    found: list[ipaddress.IPv4Interface] = []
    try:
        r = subprocess.run(["ip", "-j", "-4", "addr"], capture_output=True, text=True, timeout=10)
        for link in json.loads(r.stdout):
            if Path("/sys/class/net", link["ifname"], "device").exists():
                found += [ipaddress.IPv4Interface(f"{x['local']}/{x['prefixlen']}") for x in link["addr_info"]]
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError):
        found = []
    found = found or [ipaddress.IPv4Interface(f"{x}/24") for x in addresses()]
    return [x if x.network.prefixlen >= 22 else ipaddress.IPv4Interface(f"{x.ip}/24")
            for x in found if x.ip.is_private and not x.ip.is_loopback]


def look_for_helpers(port: int = PORT, wait: float = 0.5) -> list[str]:
    """The addresses on this PC's networks where the helper's port is open (--net-helper find).  Only a connection that is
    closed again: what answers there is asked afterwards (ask_machine).  Nothing is announced by either PC."""
    def opens(host: str) -> str:
        try:
            with socket.create_connection((host, port), timeout=wait):
                return host
        except OSError:
            return ""
    own = networks()
    here = {str(x.ip) for x in own}
    hosts = sorted({str(h) for x in own for h in x.network.hosts()} - here)
    with ThreadPoolExecutor(128) as pool:
        return [h for h in pool.map(opens, hosts) if h]


def too_slow(info: dict) -> bool:
    """A link on which the helper is no help: a round trip a layer at 5 ms is 4 tokens/s for a model of 50 layers without
    drafts.  An estimate, not measured; a slower cable or Wi-Fi under it still helped a model read from the SSD
    (Qwen3.8 UD-IQ4_XS: 7.4 tok/s alone, about 9 over Wi-Fi, 2026-12-02)."""
    return info.get("rtt_ms", 0) > 5 or info.get("mb_s", 1e9) < 5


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


def this_machine(exe: Path, env: dict) -> dict:
    """This PC as ask_machine says a helper ({}: an engine from before --machine-info, or it did not measure)."""
    try:
        r = subprocess.run([str(exe), "--machine-info"], env=env, capture_output=True, text=True, timeout=60)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {}
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return {}


# The share of the routing that the most used part `f` of a model's experts takes, f ** USE: Qwen3.8 UD-IQ4_XS with a
# ninth to a seventh of its experts in VRAM served 27 to 40% of the routed ones there (RX 9070 XT, 2026-12-03)
USE = 0.5


def token_ms(main: dict, helper: dict, experts_gb: float, per_token_gb: float) -> float:
    """The time the experts of a token take, in ms, with `main` running the model: the main PC's GPU holds the most used
    ones, then its RAM, then the helper's GPU and RAM, and the rest is read from an SSD (3 GB/s).  A prediction from how
    fast each reads its memory; what a helper's answers cost on the link is the same either way round and left out."""
    ram_bw, gpu_bw = main.get("ram_gbps", 0.0), main.get("gpu_gbps", 0.0)
    tiers = [(max(0.0, main.get("vram_free", 0) / 1e9 - 5.5), gpu_bw),
             (max(0.0, main.get("ram_free", 0) / 1e9 - 8), ram_bw),
             (0.9 * helper.get("vram_free", 0) / 1e9, helper.get("gpu_gbps", 0.0)),
             (max(0.0, helper.get("ram_free", 0) / 1e9 - 2), helper.get("ram_gbps", 0.0)), (1e9, 3.0)]
    done = ms = 0.0
    for size, speed in tiers:
        if speed <= 0 or done >= experts_gb:
            continue
        upto = min(experts_gb, done + size)
        share = (upto / experts_gb) ** USE - (done / experts_gb) ** USE
        ms += 1000.0 * share * per_token_gb / speed
        done = upto
    return ms


def better_main(here: dict, there: dict, experts_gb: float, per_token_gb: float) -> float:
    """How many times faster the experts are with the helper PC as the main one (1.0: no better, or not known)."""
    if not all(x.get(k) for x in (here, there) for k in ("ram_gbps", "ram_free")) or experts_gb <= 0:
        return 1.0
    as_is, swapped = token_ms(here, there, experts_gb, per_token_gb), token_ms(there, here, experts_gb, per_token_gb)
    return as_is / swapped if swapped > 0 else 1.0


# A long prompt's chunk uses nearly every expert, and the main PC alone reads them: from its VRAM, from its RAM copy
# over the GPU's link (PCIE_GBPS, a PCIe 4.0 x16's pinned copies), the rest from an SSD (SSD_GBPS).  A 17,000-token
# prompt of Qwen3.8 UD-IQ4_XS took 61 s on a main PC holding half of its 60 GB of experts (RX 9070 XT, 31 GB RAM,
# 2026-12-03), almost all of it the SSD's
PCIE_GBPS, SSD_GBPS = 25.0, 3.0


def prompt_s(main: dict, experts_gb: float) -> float:
    """The seconds a long prompt's chunk waits for its experts with `main` running the model (an estimate: only the
    ratio of two of them is used)."""
    vram = max(0.0, main.get("vram_free", 0) / 1e9 - 5.5)
    ram = max(0.0, main.get("ram_free", 0) / 1e9 - 8)
    in_ram = min(ram, max(0.0, experts_gb - vram))
    on_ssd = max(0.0, experts_gb - vram - in_ram)
    return in_ram / min(PCIE_GBPS, max(main.get("ram_gbps", 0.0), 1.0)) + on_ssd / SSD_GBPS


def better_main_prompts(here: dict, there: dict, experts_gb: float) -> float:
    """How many times faster a long prompt is read with the helper PC as the main one (1.0: no better, or not known)."""
    if not all(x.get(k) for x in (here, there) for k in ("ram_gbps", "ram_free")) or experts_gb <= 0:
        return 1.0
    as_is, swapped = prompt_s(here, experts_gb), prompt_s(there, experts_gb)
    if swapped <= 0:
        return 1.0 if as_is <= 0 else 10.0   # the other PC holds them all: say "much faster", not infinitely
    return as_is / swapped


def set_host_args(args: list, address: str, insecure: bool) -> None:
    """The engine's arguments in `args` for the helper at `address` ("" or "no": none)."""
    for name, width in (("--net-experts", 2), ("--net-experts-insecure", 1)):
        while name in args:
            at = args.index(name)
            del args[at:at + width]
    got = split_address(address) if address and address != "no" else None
    if got is not None:
        args += ["--net-experts", f"{got[0]}:{got[1]}"] + (["--net-experts-insecure"] if insecure else [])


if __name__ == "__main__" and sys.argv[1:] == ["--run-helper"]:
    sys.exit(run_helper())
