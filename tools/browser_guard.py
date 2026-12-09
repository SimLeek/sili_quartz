"""Kill any browser the game opens (mods' "open link" buttons), except the runner dashboard.

    python tools/browser_guard.py [--keep-profile DIR] [--log ~/runs/browser_guard.log]

Every 0.5 s: every Firefox process (executable under /usr/lib/firefox, or named firefox) is
killed with SIGKILL, unless it is in the same session (setsid) as the Firefox started with
--profile DIR (the dashboard's own profile, which the game cannot produce): its content processes
and the crash helper it starts detached carry no profile argument, but stay in its session, and
a browser the game opens is in the game's session. The session of the dashboard's launcher loop
(an argument ending in dashboard/firefox.sh) is kept too: a Firefox restarting after a kill first runs as a bare
/usr/lib/firefox/firefox, before any process carries the profile (killed that way, it never came back:
2026-12-09, after a second, older kill-all guard took the dashboard down). Each kill is logged.
"""

from __future__ import annotations

import argparse
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path


def procs() -> dict[int, tuple[int, list[str], str]]:
    """pid -> (session id, argv, comm)."""
    out = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            argv = [a.decode("utf-8", "replace") for a in (p / "cmdline").read_bytes().split(b"\0") if a]
            stat = (p / "stat").read_text()
            comm = stat[stat.index("(") + 1:stat.rindex(")")]
            sid = int(stat[stat.rindex(")") + 2:].split()[3])
        except (OSError, ValueError):
            continue
        out[int(p.name)] = (sid, argv, comm)
    return out


def is_firefox(argv: list[str], comm: str) -> bool:
    return comm in ("firefox", "firefox-bin") or bool(argv and argv[0].startswith("/usr/lib/firefox"))


def kept(table, keep_profile: str) -> set[int]:
    sessions = {sid for sid, argv, _ in table.values()
                if sid > 1 and (keep_profile in argv or any(x.endswith("dashboard/firefox.sh") for x in argv))}
    return {pid for pid, (sid, _, _) in table.items() if sid in sessions}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep-profile", default=str(Path.home() / "runs" / "dashboard" / "ffprofile"))
    ap.add_argument("--log", default=str(Path.home() / "runs" / "browser_guard.log"))
    a = ap.parse_args()
    me = os.getpid()
    while True:
        table = procs()
        keep = kept(table, a.keep_profile)
        for pid, (_, argv, comm) in table.items():
            if pid != me and pid not in keep and is_firefox(argv, comm):
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    continue
                with open(a.log, "a") as fh:
                    fh.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC killed {pid}: {' '.join(argv)[:160]}\n")
        time.sleep(0.5)


if __name__ == "__main__":
    main()
