"""A priority queue of GPU jobs in one editable JSON file, and the runner that works through it.

    python tools/run_queue.py --queue ~/runs/queue.json add --id NAME --order 20 --gpus P40 \\
        --cwd ~/sili_quartz_diag --cmd "bash tools/gpu_guard.sh ... -- python ..." [--after OTHER] [--note ...]
    python tools/run_queue.py --queue ~/runs/queue.json list
    python tools/run_queue.py --queue ~/runs/queue.json set NAME order=15        (or status=hold, note=...)
    python tools/run_queue.py --queue ~/runs/queue.json remove NAME
    python tools/run_queue.py --queue ~/runs/queue.json stop NAME [--requeue]    (kills it and everything below it, incl. gpu_guard workloads)
    python tools/run_queue.py --queue ~/runs/queue.json run                      (the runner; one per machine)

order: lower runs sooner; any number, so a new job goes between two others by picking a value
between theirs (25 between 20 and 30). The runner re-reads the file every --poll seconds, so
hand edits and `set` take effect without restarting it. It starts the lowest-order pending job
whose GPUs are all free and whose `after` jobs are done, records pid / start / end / exit code,
and keeps waiting for new jobs until the stop file exists (it then exits once the running jobs
finish; --once exits when nothing is running or pending). Status: pending, running, done, failed, hold (skipped until set back
to pending). Reads and writes take a lock and replace the file atomically.

Pause: while the pause file (queue.pause, beside the queue) exists, the runner starts nothing but
keeps running, and resumes when the file is removed. A job that finds a prerequisite of the whole
batch missing (e.g. the game did not start) writes the reason into the pause file and exits with
code 75 (REQUEUE): it goes back to pending instead of failed, and runs again after the pause.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def locked(path: Path):
    lock = path.with_suffix(path.suffix + ".lock")
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def load(path: Path) -> dict:
    if not path.exists():
        return {"jobs": []}
    return json.loads(path.read_text())


def save(path: Path, q: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(q, indent=1) + "\n")
    os.replace(tmp, path)


def job(q: dict, jid: str) -> dict:
    for j in q["jobs"]:
        if j["id"] == jid:
            return j
    raise SystemExit(f"no job {jid!r}")


def alive(pid: int) -> bool:
    """A job the runner started is its child: reap it (a finished, unreaped child is a zombie
    that kill(pid, 0) would still call alive). Jobs from an earlier runner: plain check."""
    try:
        done, _ = os.waitpid(pid, os.WNOHANG)
        return done == 0
    except ChildProcessError:
        pass
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


REQUEUE = 75  # exit code: a batch-wide prerequisite is missing; back to pending (the job paused the queue)


def refresh(q: dict) -> None:
    """Mark running jobs whose process ended as done / failed (exit code from the rc file); exit code
    REQUEUE puts the job back to pending."""
    for j in q["jobs"]:
        if j.get("status") == "running" and "pid" in j and not alive(j["pid"]):
            rc_file = Path(j["rc_file"])
            rc = int(rc_file.read_text().strip()) if rc_file.exists() and rc_file.read_text().strip() else None
            j["rc"], j["ended"] = rc, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            j["status"] = "done" if rc == 0 else "failed"
            if rc == REQUEUE:
                j["status"] = "pending"
                j["requeued"] = j.get("requeued", 0) + 1
                j.pop("pid", None)


def descendants(pid: int) -> list[int]:
    """All processes below pid by parent link (setsid moves a workload to its own session and
    group, as gpu_guard does, but keeps the parent link)."""
    kids: dict[int, list[int]] = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                stat = open(f"/proc/{d}/stat").read()
                ppid = int(stat[stat.rindex(")") + 2:].split()[1])
                kids.setdefault(ppid, []).append(int(d))
            except (OSError, ValueError):
                pass
    out, todo = [], [pid]
    while todo:
        p = todo.pop()
        for c in kids.get(p, []):
            out.append(c)
            todo.append(c)
    return out


def stop_job(j: dict) -> None:
    """Kill a running job and everything below it (workloads in their own process group too)."""
    for p in [j["pid"]] + descendants(j["pid"]):
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass


def next_jobs(q: dict) -> list[dict]:
    busy = {g for j in q["jobs"] if j.get("status") == "running" for g in j.get("gpus", [])}
    done = {j["id"] for j in q["jobs"] if j.get("status") == "done"}
    out = []
    for j in sorted((j for j in q["jobs"] if j.get("status", "pending") == "pending"), key=lambda j: j["order"]):
        gpus = set(j.get("gpus", []))
        if gpus & busy or not set(j.get("after") or []) <= done:
            continue
        out.append(j)
        busy |= gpus
    return out


def launch(j: dict, logdir: Path) -> None:
    logdir.mkdir(parents=True, exist_ok=True)
    log = Path(os.path.expanduser(j.get("log") or str(logdir / f"{j['id']}.log")))
    rc_file = logdir / f"{j['id']}.rc"
    rc_file.unlink(missing_ok=True)
    script = f"cd {j.get('cwd', '~')} && ( {j['cmd']} ); echo $? > {rc_file}"
    p = subprocess.Popen(["bash", "-c", script], stdout=open(log, "ab"), stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True,
                         cwd=os.path.expanduser("~"), env=os.environ.copy())
    j.update(status="running", pid=p.pid, log=str(log), rc_file=str(rc_file),
             started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def run(path: Path, poll: float, stop: Path, once: bool = False) -> None:
    logdir = path.parent / "queue_logs"
    pause = path.with_suffix(".pause")
    was_paused = False
    while True:
        paused = pause.exists()
        if paused != was_paused:
            reason = pause.read_text(errors="replace").strip()[:300] if paused else ""
            print(json.dumps({"t": time.strftime("%H:%M:%S"), "event": "paused" if paused else "resumed",
                              **({"reason": reason} if paused else {})}), flush=True)
            was_paused = paused
        with locked(path):
            q = load(path)
            refresh(q)
            started = []
            if not stop.exists() and not paused:
                for j in next_jobs(q):
                    launch(j, logdir)
                    started.append(j["id"])
            save(path, q)
            running = [j["id"] for j in q["jobs"] if j.get("status") == "running"]
            pending = [j["id"] for j in q["jobs"] if j.get("status", "pending") == "pending"]
        for jid in started:
            print(json.dumps({"t": time.strftime("%H:%M:%S"), "started": jid}), flush=True)
        if stop.exists() and not running:
            print(json.dumps({"t": time.strftime("%H:%M:%S"), "event": "stopped"}), flush=True)
            return
        if once and not running and not pending:
            print(json.dumps({"t": time.strftime("%H:%M:%S"), "event": "queue empty"}), flush=True)
            return
        time.sleep(poll)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", type=Path, default=Path(os.path.expanduser("~/runs/queue.json")))
    sub = ap.add_subparsers(dest="op", required=True)
    a = sub.add_parser("add")
    a.add_argument("--id", required=True)
    a.add_argument("--order", type=float, required=True)
    a.add_argument("--gpus", default="", help="comma list, e.g. P40 or P40,2060")
    a.add_argument("--cwd", default="~")
    a.add_argument("--cmd", required=True)
    a.add_argument("--after", default="", help="comma list of job ids that must be done first")
    a.add_argument("--note", default="")
    a.add_argument("--hold", action="store_true")
    sub.add_parser("list")
    s = sub.add_parser("set")
    s.add_argument("id")
    s.add_argument("fields", nargs="+", help="key=value (order is parsed as a number)")
    r = sub.add_parser("remove")
    r.add_argument("id")
    st = sub.add_parser("stop")
    st.add_argument("id")
    st.add_argument("--requeue", action="store_true", help="set it back to pending (else: hold)")
    ru = sub.add_parser("run")
    ru.add_argument("--poll", type=float, default=30.0)
    ru.add_argument("--stop-file", type=Path, default=None)
    ru.add_argument("--once", action="store_true", help="exit when nothing is running or pending (default: wait for new jobs)")
    args = ap.parse_args()
    path = args.queue.expanduser()

    if args.op == "run":
        run(path, args.poll, args.stop_file or path.with_suffix(".stop"), args.once)
        return
    with locked(path):
        q = load(path)
        if args.op == "add":
            if any(j["id"] == args.id for j in q["jobs"]):
                raise SystemExit(f"job {args.id!r} exists")
            q["jobs"].append({"id": args.id, "order": args.order, "gpus": [g for g in args.gpus.split(",") if g],
                              "cwd": args.cwd, "cmd": args.cmd, "after": [x for x in args.after.split(",") if x],
                              "note": args.note, "status": "hold" if args.hold else "pending",
                              "added": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        elif args.op == "set":
            j = job(q, args.id)
            for kv in args.fields:
                k, v = kv.split("=", 1)
                j[k] = float(v) if k == "order" else ([x for x in v.split(",") if x] if k in ("gpus", "after") else v)
        elif args.op == "stop":
            j = job(q, args.id)
            if j.get("status") == "running":
                stop_job(j)
            j["status"] = "pending" if args.requeue else "hold"
            j.pop("pid", None)
        elif args.op == "remove":
            q["jobs"] = [j for j in q["jobs"] if j["id"] != args.id]
        elif args.op == "list":
            refresh(q)
            for j in sorted(q["jobs"], key=lambda j: (j.get("status") != "running", j["order"])):
                print(f"{j['order']:>7g}  {j.get('status', 'pending'):8s} {','.join(j.get('gpus', [])):9s} "
                      f"{j['id']:32s} {j.get('note', '')[:60]}")
        save(path, q)


if __name__ == "__main__":
    sys.exit(main())
