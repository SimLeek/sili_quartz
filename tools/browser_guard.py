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
The viewer profile (--viewer-profile, default ~/runs/report/ffprofile) is kept the same way: a Firefox
started with it is a window for people (reports), which the game cannot produce either. The desktop's
default browser is a no-op (noop-url.desktop), so xdg-open opens nothing; start the viewer directly:
    firefox --profile ~/runs/report/ffprofile --no-remote URL
Off switch: while the flag file (--off-flag, default ~/runs/dashboard/guard.off) exists the guard kills
nothing, except during a training session (a live ~/runs/t_*/guard.pid), when it always guards. The
desktop toggle tools/browser_guard_toggle.py sets and clears the flag behind a passphrase (the agent
types only game keys).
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


VIEWER_PROFILE = str(Path.home() / "runs" / "report" / "ffprofile")
OFF_FLAG = str(Path.home() / "runs" / "dashboard" / "guard.off")


def session_running(runs: Path = Path.home() / "runs") -> bool:
    """A training session is live: its guard.pid names a running process (as tools/report.py checks)."""
    for f in runs.glob("t_*/guard.pid"):
        try:
            os.kill(int(f.read_text().strip()), 0)
            return True
        except (OSError, ValueError):
            continue
    return False


def kept(table, keep_profile: str, viewer_profile: str = VIEWER_PROFILE) -> set[int]:
    sessions = {sid for sid, argv, _ in table.values()
                if sid > 1 and (keep_profile in argv or viewer_profile in argv
                                or any(x.endswith("dashboard/firefox.sh") for x in argv))}
    return {pid for pid, (sid, _, _) in table.items() if sid in sessions}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keep-profile", default=str(Path.home() / "runs" / "dashboard" / "ffprofile"))
    ap.add_argument("--viewer-profile", default=VIEWER_PROFILE)
    ap.add_argument("--off-flag", default=OFF_FLAG)
    ap.add_argument("--log", default=str(Path.home() / "runs" / "browser_guard.log"))
    a = ap.parse_args()
    me = os.getpid()
    off, checked, was_off = False, 0.0, False
    while True:
        if time.time() - checked > 5:  # the flag and the session check, every 5 s
            checked = time.time()
            off = os.path.exists(a.off_flag) and not session_running()
            if off != was_off:
                with open(a.log, "a") as fh:
                    now = f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC"
                    fh.write(f"{now} guard {'off' if off else 'on'}\n")
                was_off = off
        if off:
            time.sleep(0.5)
            continue
        table = procs()
        keep = kept(table, a.keep_profile, a.viewer_profile)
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
