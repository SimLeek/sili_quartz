"""A priority queue of GPU jobs in one editable JSON file, and the runner that works through it.

    python tools/run_queue.py --queue ~/runs/queue.json add --id NAME --order 20 --gpus P40 \\
        --cwd ~/sili_quartz_diag --cmd "bash tools/gpu_guard.sh ... -- python ..." [--after OTHER] [--note ...]
    python tools/run_queue.py --queue ~/runs/queue.json list
    python tools/run_queue.py --queue ~/runs/queue.json set NAME order=15        (or status=hold, note=...)
    python tools/run_queue.py --queue ~/runs/queue.json remove NAME
    python tools/run_queue.py --queue ~/runs/queue.json stop NAME [--requeue]    (kills it and everything below it, incl. gpu_guard workloads)
    python tools/run_queue.py --queue ~/runs/queue.json save NAME [--stop|--hold] (the run writes <out>/resume.pt mid-run;
        --stop then stops it and requeues it, --hold stops and holds it: started again anywhere, it continues)
    python tools/run_queue.py --queue ~/runs/queue.json run                      (the runner; one per machine)

Packed jobs (--gpu-any NAMES --mem GIB [--cpu SLOTS]) share GPUs: the runner puts each on the first listed
GPU whose committed memory (the --mem of the packed jobs running there) plus this job's stays within that
GPU's capacity (run --gpu-mem, e.g. P40=22,2060=5.2) and whose free memory right now (nvidia-smi, so other
programs count) is at least --mem + 0.5 GiB; and only while the CPU slots of all running jobs (--cpu, default
1) stay within run --cpu-slots. --gpu-any "" (none) is a CPU-only job. The job runs with QUEUE_GPU (the
GPU's name), CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES set to that GPU (so cuda:0 is it) and
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (reserved memory stays near what is used), and its CPU
threads (OpenMP, MKL, OpenBLAS, XLA) capped at its --cpu slots; write
`--gpu $QUEUE_GPU` for gpu_guard. A job with --gpus instead has its GPUs to itself (no packed job beside it).

order: lower runs sooner; any number, so a new job goes between two others by picking a value
between theirs (25 between 20 and 30). The runner re-reads the file every --poll seconds, so
hand edits and `set` take effect without restarting it. It starts the lowest-order pending job
whose GPUs are all free and whose `after` jobs are done, records pid / start / end / exit code,
and keeps waiting for new jobs until the stop file exists (it then exits once the running jobs
finish; --once exits when nothing is running or pending). Status: pending, running, done, failed, hold (skipped until set back
to pending). Reads and writes take a lock and replace the file atomically.

Remote hosts (run --hosts FILE, a JSON object per host): another machine's GPUs join the packing under their
own names (e.g. 1080, 1660), so a job may run there when its --gpu-any lists one. Each host:

    {"ai0": {"ssh": "simleek@192.168.1.2", "key": "~/.ssh/id_ed25519_ai0", "home": "/home/Bee",
             "root": "/home/simleek/claude_code/bee", "python": "/home/simleek/claude_code/venv_quartz/bin/python",
             "gpus": {"1080": 7.0, "1660": 5.0}, "cpu_slots": 6, "ram_free_gib": 4, "env": {"DISPLAY": ":0"}}}

A job placed there: its cwd (and any --resume file) is copied to the host under root (paths under `home` map to
root, the local python to the host's), the results tree's folders are made there, and the job starts over ssh,
detached, with the local jobs' environment plus `env`. It starts only while the host's available memory less
the job's --ram (and the --ram of its jobs started in the last 3 minutes) stays at least ram_free_gib. Each
poll one ssh call reads every remote job's state; a finished job's results (root/results_data) are copied
back into ~/results_data. stop kills the remote process group.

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
import shlex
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


HOSTS: dict = {}  # name -> host config (run --hosts)
LOCAL_ENV: dict = {}  # extra environment for jobs on this machine (run --env, e.g. the display)
REMOTE_STARTED: dict = {}  # host -> [(time, ram GiB)] of jobs started there lately


def _ssh(host: dict, cmd: str, timeout: float = 60) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-i", os.path.expanduser(host["key"]), "-o", "BatchMode=yes", "-o",
                           "ConnectTimeout=10", host["ssh"], cmd], capture_output=True, text=True, timeout=timeout)


def _rsync(host: dict, src: str, dst: str, extra: list | None = None, timeout: float = 600) -> bool:
    cmd = ["rsync", "-a", *(extra or []), "-e", f"ssh -i {os.path.expanduser(host['key'])} -o BatchMode=yes", src, dst]
    try:
        return subprocess.run(cmd, capture_output=True, timeout=timeout).returncode == 0
    except subprocess.SubprocessError:
        return False


def _gpu_base(key: str) -> str:
    """A GPU key's name part: "1080#2" -> "1080" (a host with two alike cards names each as NAME#INDEX)."""
    return key.split("#")[0]


def _gpu_index(key: str) -> int | None:
    """The nvidia-smi index a NAME#INDEX key pins, else None."""
    return int(key.split("#")[1]) if "#" in key else None


def _gpu_keys(want: str, caps: dict) -> list[str]:
    """The GPU keys a job's --gpu-any entry can use: itself, or every NAME#INDEX card of that name."""
    if want in caps or any(want in h.get("gpus", {}) for h in HOSTS.values()):
        return [want]
    pinned = [k for h in HOSTS.values() for k in h.get("gpus", {}) if "#" in k and _gpu_base(k) == want]
    return pinned or [want]


def host_of(gpu: str | None) -> str | None:
    """The remote host whose GPU this is (None: this machine)."""
    for name, h in HOSTS.items():
        if gpu in h.get("gpus", {}):
            return name
    return None


def remap(host: dict, text: str) -> str:
    """Local paths in a command to the host's: the python first, then home -> root."""
    text = text.replace(sys.executable, host["python"])
    return text.replace(host["home"].rstrip("/") + "/", host["root"].rstrip("/") + "/")


def _out_dir(cmd: str) -> str | None:
    """A job's --out directory (this machine's path), if it has one."""
    parts = cmd.split()
    for k, tok in enumerate(parts[:-1]):
        if tok == "--out":
            return os.path.expanduser(parts[k + 1]).rstrip("/")
    return None


def save_resume(path: Path, jid: str, then: str | None = None, wait: float = 1800.0) -> bool:
    """Ask a running job for <out>/resume.pt (a save.request file it checks after each update), wait for it,
    and copy a remote job's run directory back here. then="stop" / "hold": stop it after, requeued / held. A
    job started again with resume.pt in its run directory continues from it (anywhere: see launch_remote)."""
    with locked(path):
        j = dict(job(load(path), jid))
    out = _out_dir(j["cmd"])
    if j.get("status") != "running" or out is None:
        print(f"{jid}: not running, or no --out", file=sys.stderr)
        return False
    h = HOSTS.get(j["host"]) if j.get("host") else None
    rout = remap(h, out) if h else out

    def sh(c: str) -> str:
        if h:
            return _ssh(h, c, timeout=60).stdout
        return subprocess.run(["bash", "-c", c], capture_output=True, text=True, timeout=60).stdout

    res, req = shlex.quote(rout + "/resume.pt"), shlex.quote(rout + "/save.request")
    before = sh(f"stat -c %Y {res} 2>/dev/null").strip()
    sh(f"touch {req}")
    t_end = time.time() + wait
    while time.time() < t_end and sh(f"test -e {req} && echo wait").strip() == "wait":
        time.sleep(5)
    after = sh(f"stat -c %Y {res} 2>/dev/null").strip()
    if sh(f"test -e {req} && echo wait").strip() == "wait":
        sh(f"rm -f {req}")
        print(f"{jid}: no save within {wait:.0f} s (request withdrawn)", file=sys.stderr)
        return False
    if not after or after == before:
        print(f"{jid}: the run did not write resume.pt (see its log: resume_saved false)", file=sys.stderr)
        return False
    if h and not _rsync(h, f"{h['ssh']}:{rout}/", out + "/"):
        print(f"{jid}: saved on {j['host']} but the copy back failed", file=sys.stderr)
        return False
    print(f"{jid}: resume.pt saved ({out})")
    if then:
        with locked(path):
            q = load(path)
            jj = job(q, jid)
            if jj.get("status") == "running":
                stop_job(jj)
            jj["status"] = "pending" if then == "stop" else "hold"
            for key in ("pid", "gpu", "host", "rpid", "rlog", "rrc"):
                jj.pop(key, None)
            save(path, q)
        print(f"{jid}: stopped, {'requeued' if then == 'stop' else 'held'}")
    return True


def _result_paths(h: dict, cmd: str) -> set[str]:
    """The host's copies of what a job writes or was given in the results tree: --out, the > log, --resume."""
    parts, out = cmd.split(), set()
    tree = h["root"].rstrip("/") + "/results_data/"
    for k, tok in enumerate(parts[:-1]):
        if tok in ("--out", ">", "--resume"):
            p = remap(h, os.path.expanduser(parts[k + 1]))
            if p.startswith(tree) and len(p) > len(tree):
                out.add(p.rstrip("/"))
    return out


def refresh_remote(q: dict) -> None:
    """Remote running jobs: done / failed from their rc file (one ssh per host); results copied back."""
    for name, h in HOSTS.items():
        jobs = [j for j in q["jobs"] if j.get("status") == "running" and j.get("host") == name]
        if not jobs:
            continue
        # rc: always marks the field: an rc file that exists but is still empty (the job is ending) left a
        # two-field line and crashed the runner
        probe = "; ".join(f"echo {j['id']} rc:$(cat {j['rrc']} 2>/dev/null) "
                          f"$(kill -0 {j['rpid']} 2>/dev/null && echo alive || echo gone)" for j in jobs)
        try:
            out = _ssh(h, probe).stdout
        except subprocess.SubprocessError:
            continue  # host unreachable: try again next poll
        state = {ln.split()[0]: ln.split()[1:] for ln in out.strip().splitlines() if ln.split()}
        finished = []
        for j in jobs:
            rc_s, live = state.get(j["id"], ["rc:", "alive"])
            rc_s = rc_s.removeprefix("rc:")
            if rc_s or live == "gone":
                rc = int(rc_s) if rc_s.lstrip("-").isdigit() else None
                j["rc"], j["ended"] = rc, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                j["status"] = "done" if rc == 0 else "failed"
                finished.append(j)
        if finished:
            res = os.path.expanduser("~/results_data/")
            ok = _rsync(h, f"{h['ssh']}:{h['root'].rstrip('/')}/results_data/", res, ["--update"])
            for j in finished:
                _rsync(h, f"{h['ssh']}:{j['rlog']}", j["log"])
            if ok:  # copied here: free the host's disk (the laptop filled up), except what a running job uses
                keep = set().union(*(_result_paths(h, k.get("cmd", "")) for k in jobs if k not in finished))
                drop = sorted(set().union(*(_result_paths(h, j.get("cmd", "")) for j in finished)) - keep)
                if drop:
                    try:
                        _ssh(h, "rm -rf " + " ".join(shlex.quote(p) for p in drop), timeout=60)
                    except subprocess.SubprocessError:
                        pass


def refresh(q: dict) -> None:
    """Mark running jobs whose process ended as done / failed (exit code from the rc file); exit code
    REQUEUE puts the job back to pending."""
    refresh_remote(q)
    for j in q["jobs"]:
        if j.get("host"):
            continue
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
    if j.get("host"):
        h = HOSTS.get(j["host"])
        if h:
            # the whole tree: gpu_guard puts the workload in a session of its own, which a group kill misses
            _ssh(h, "kill_tree(){ for c in $(pgrep -P $1); do kill_tree $c; done; kill -TERM $1 2>/dev/null; }; "
                    f"kill_tree {j['rpid']}; true")
        return
    for p in [j["pid"]] + descendants(j["pid"]):
        try:
            os.kill(p, signal.SIGTERM)
        except OSError:
            pass


def _smi_rows(out: str) -> list[tuple[str, str, str]]:
    """index, name, free MiB per GPU line; skips anything else (a host mid-reboot prints an error instead)."""
    rows = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            try:
                float(parts[2])
            except ValueError:
                continue
            rows.append((parts[0], parts[1], parts[2]))
    return rows


def gpu_table() -> dict[str, tuple[int, float]]:
    """GPU name substring -> (nvidia-smi index (PCI order), free GiB now): this machine's, and each remote
    host's under its own names (a host that does not answer has none). Empty without nvidia-smi."""
    q_ = ["nvidia-smi", "--query-gpu=index,name,memory.free", "--format=csv,noheader,nounits"]
    rows = {}
    for name, h in HOSTS.items():
        try:
            r = _ssh(h, " ".join(q_), timeout=30)
        except subprocess.SubprocessError:
            continue
        for i, gname, free in _smi_rows(r.stdout):
            for short in h.get("gpus", {}):
                if _gpu_base(short) in gname and _gpu_index(short) in (None, int(i)):
                    rows[short] = (int(i), float(free) / 1024)
    try:
        out = subprocess.run(q_, capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return rows
    for i, name, free in _smi_rows(out):
        rows[name] = (int(i), float(free) / 1024)
    return rows


def find_gpu(table: dict, want: str) -> tuple[int, float] | None:
    for name, v in table.items():
        if want in name:
            return v
    return None


def packed(j: dict) -> bool:
    return "gpu_any" in j


def next_jobs(q: dict, caps: dict[str, float] | None = None, cpu_slots: float = float("inf"),
              table: dict | None = None) -> list[dict]:
    """Pending jobs to start now, each packed job with its "gpu" chosen (None: CPU only)."""
    caps = caps or {}
    running = [j for j in q["jobs"] if j.get("status") == "running"]
    excl = {g for j in running if not packed(j) for g in j.get("gpus", [])}
    used = {}  # GPU -> committed GiB of packed jobs
    for j in running:
        if packed(j) and j.get("gpu"):
            used[j["gpu"]] = used.get(j["gpu"], 0.0) + float(j.get("mem", 0))
    cpu = sum(float(j.get("cpu", 1)) for j in running if packed(j) and not j.get("host"))
    host_cpu = {n: sum(float(j.get("cpu", 1)) for j in running if j.get("host") == n) for n in HOSTS}
    host_jobs = {n: sum(1 for j in running if j.get("host") == n) for n in HOSTS}  # against a host's max_jobs
    host_ram = {}  # host -> available GiB less what is committed to recent / this pass's jobs
    free_now = {}  # GPU -> free GiB, less what this pass already placed
    held = set()  # GPUs reserved by the earliest packed job that does not fit yet: later jobs may not start there
    done = {j["id"] for j in q["jobs"] if j.get("status") == "done"}
    out = []
    for j in sorted((j for j in q["jobs"] if j.get("status", "pending") == "pending"), key=lambda j: j["order"]):
        if not set(j.get("after") or []) <= done:
            continue
        if not packed(j):
            gpus = set(j.get("gpus", []))
            if gpus & excl or gpus & {g for g, m in used.items() if m > 0}:
                continue
            out.append(j)
            excl |= gpus
            continue
        need_cpu = float(j.get("cpu", 1))
        mem, pick = float(j.get("mem", 0)), None
        cands = [k for w in j["gpu_any"] for k in _gpu_keys(w, caps)]
        for g in cands:
            hn = host_of(g)
            if hn is None and cpu + need_cpu > cpu_slots:
                continue
            if hn is not None:
                h = HOSTS[hn]
                if host_cpu[hn] + need_cpu > h.get("cpu_slots", float("inf")):
                    continue
                if host_jobs[hn] + 1 > h.get("max_jobs", float("inf")):  # e.g. the laptop: heat, not memory
                    continue
                if hn not in host_ram:
                    host_ram[hn] = remote_ram(hn)
                if host_ram[hn] - float(j.get("ram", 2.0)) < h.get("ram_free_gib", 4.0):
                    continue
            if g in excl or g in held or used.get(g, 0.0) + mem > {**caps, **(HOSTS[hn]["gpus"] if hn else {})}.get(g, 0.0):
                continue
            if g not in free_now:
                row = find_gpu(table or {}, g)
                free_now[g] = row[1] if row else -1.0
            if free_now[g] >= mem + 0.5:
                pick = g
                break
        if j["gpu_any"] and pick is None:
            # without this, smaller later jobs keep filling the card and a large job never starts (a 9 GiB
            # profile waited 30 h on the P40); the card drains until it fits. Never for a job above the card's cap.
            g = cands[0]
            hn = host_of(g)
            if g not in held and mem <= {**caps, **(HOSTS[hn]["gpus"] if hn else {})}.get(g, 0.0):
                held.add(g)
            continue
        if not j["gpu_any"] and cpu + need_cpu > cpu_slots:
            continue
        j["gpu"] = pick
        if pick:
            used[pick] = used.get(pick, 0.0) + mem
            free_now[pick] -= mem
        hn = host_of(pick)
        if hn is None:
            cpu += need_cpu
        else:
            host_cpu[hn] += need_cpu
            host_jobs[hn] += 1
            host_ram[hn] -= float(j.get("ram", 2.0))
        out.append(j)
    return out


def remote_ram(name: str) -> float:
    """The host's available memory (GiB) less the --ram of its jobs started in the last 3 minutes."""
    try:
        out = _ssh(HOSTS[name], "grep MemAvailable /proc/meminfo", timeout=30).stdout.split()
        avail = float(out[1]) / 2**20
    except (subprocess.SubprocessError, IndexError, ValueError):
        return -1.0  # unreachable: start nothing there
    recent = [(t, r) for t, r in REMOTE_STARTED.get(name, []) if time.time() - t < 180]
    REMOTE_STARTED[name] = recent
    return avail - sum(r for _, r in recent)


def launch_remote(j: dict, logdir: Path, table: dict) -> bool:
    """Start a job on its GPU's host (see the module docstring). False if the host refused it."""
    hn = host_of(j["gpu"])
    h = HOSTS[hn]
    root = h["root"].rstrip("/")
    cwd = os.path.expanduser(j.get("cwd", "~")).rstrip("/")
    rcwd = remap(h, cwd + "/")
    res = os.path.expanduser("~/results_data/")
    logs = f"{root}/runs/queue_logs"
    try:
        _ssh(h, f"mkdir -p {rcwd} {logs} {root}/results_data", timeout=30)
    except subprocess.SubprocessError:
        return False
    ok = _rsync(h, cwd + "/", f"{h['ssh']}:{rcwd}", ["--delete", "--exclude", ".git", "--exclude", ".venv*"])
    ok = ok and _rsync(h, res, f"{h['ssh']}:{root}/results_data/", ["-f", "+ */", "-f", "- *"])  # folders only
    parts = j["cmd"].split()
    for k, tok in enumerate(parts[:-1]):  # inputs the job reads from the results tree
        if tok == "--resume":
            src = os.path.expanduser(parts[k + 1])
            ok = ok and _rsync(h, src, f"{h['ssh']}:{remap(h, src)}")
    out = _out_dir(j["cmd"])
    shipped = bool(out and os.path.exists(out + "/resume.pt"))
    if shipped:  # a saved run continues there: its whole run directory (log.jsonl goes on growing)
        ok = ok and _rsync(h, out + "/", f"{h['ssh']}:{remap(h, out)}/")
    if not ok:
        return False
    n = str(max(1, int(round(float(j.get("cpu", 1))))))
    env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n,
           "OPENBLAS_NUM_THREADS": n, "XLA_FLAGS": f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={n}",
           "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(table[j["gpu"]][0]),
           # gpu_guard finds its card by name, or by index where the name is not unique (NAME#INDEX)
           "QUEUE_GPU": j["gpu"] if _gpu_index(j["gpu"]) is None else str(table[j["gpu"]][0]),
           **h.get("env", {})}
    tag = time.strftime("%Y%m%dT%H%M%S", time.gmtime())  # per launch: a killed earlier launch cannot write this rc
    rlog, rrc = f"{logs}/{j['id']}.{tag}.log", f"{logs}/{j['id']}.{tag}.rc"
    cmd = remap(h, j["cmd"])
    envs = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())  # single quotes: nothing expands early
    inner = f"( {cmd} ); echo $? > {rrc}"
    # only the setsid command goes to the background: backgrounding "cd && setsid ..." leaves a subshell holding
    # ssh's output until the job ends (ssh then times out and the job looked unstarted: it was started again)
    start = (f"cd {rcwd} || exit 1; setsid nohup env {envs} bash -c {shlex.quote(inner)} "
             f"> {rlog} 2>&1 < /dev/null & echo $!")
    try:
        r = _ssh(h, start, timeout=60)
        rpid = int(r.stdout.strip().splitlines()[-1])
    except (subprocess.SubprocessError, ValueError, IndexError):
        return False
    if shipped:  # the host's copy is the live one now: this one must not start the run over again later
        os.replace(out + "/resume.pt", out + "/resume.shipped.pt")
    logdir.mkdir(parents=True, exist_ok=True)
    REMOTE_STARTED.setdefault(hn, []).append((time.time(), float(j.get("ram", 2.0))))
    j.update(status="running", host=hn, rpid=rpid, rlog=rlog, rrc=rrc, log=str(logdir / f"{j['id']}.log"),
             started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    return True


def launch(j: dict, logdir: Path, table: dict | None = None) -> None:
    for key in ("host", "rpid", "rlog", "rrc"):  # a local start: no remote leftovers from an earlier attempt
        j.pop(key, None)
    logdir.mkdir(parents=True, exist_ok=True)
    log = Path(os.path.expanduser(j.get("log") or str(logdir / f"{j['id']}.log")))
    rc_file = logdir / f"{j['id']}.rc"
    rc_file.unlink(missing_ok=True)
    script = f"cd {j.get('cwd', '~')} && ( {j['cmd']} ); echo $? > {rc_file}"
    env = os.environ.copy()
    if packed(j):
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        # threads = its CPU slots: JAX (XLA) and torch otherwise start one per core in every job
        n = str(max(1, int(round(float(j.get("cpu", 1))))))
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            env[k] = n
        env["XLA_FLAGS"] = (env.get("XLA_FLAGS", "") + f" --xla_cpu_multi_thread_eigen=false "
                            f"intra_op_parallelism_threads={n}").strip()
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        if j.get("gpu"):
            env["QUEUE_GPU"] = j["gpu"]
            env["CUDA_VISIBLE_DEVICES"] = str(find_gpu(table or {}, j["gpu"])[0])
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""  # CPU only
    env.update(LOCAL_ENV)
    p = subprocess.Popen(["bash", "-c", script], stdout=open(log, "ab"), stderr=subprocess.STDOUT,
                         stdin=subprocess.DEVNULL, start_new_session=True,
                         cwd=os.path.expanduser("~"), env=env)
    j.update(status="running", pid=p.pid, log=str(log), rc_file=str(rc_file),
             started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


def run(path: Path, poll: float, stop: Path, once: bool = False, caps: dict | None = None,
        cpu_slots: float = float("inf")) -> None:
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
                table = gpu_table()
                for j in next_jobs(q, caps, cpu_slots, table):
                    if host_of(j.get("gpu")):
                        if not launch_remote(j, logdir, table):
                            j.pop("gpu", None)  # the host refused or did not answer: back to waiting
                            continue
                    else:
                        launch(j, logdir, table)
                    started.append(j["id"] + (f"@{j['gpu']}" if j.get("gpu") else ""))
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
    a.add_argument("--gpus", default="", help="comma list, e.g. P40 or P40,2060: these GPUs to itself")
    a.add_argument("--gpu-any", default=None,
                   help="packed: comma list of GPUs it may share, in order of preference ('' = CPU only)")
    a.add_argument("--mem", type=float, default=0.0, help="packed: GiB it needs on its GPU")
    a.add_argument("--cpu", type=float, default=1.0, help="packed: CPU slots it takes")
    a.add_argument("--ram", type=float, default=2.0, help="packed: GiB of host memory it takes (remote hosts' floor)")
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
    sv = sub.add_parser("save")
    sv.add_argument("id")
    sv.add_argument("--stop", action="store_true", help="then stop it and requeue it (it continues when started)")
    sv.add_argument("--hold", action="store_true", help="then stop it and hold it")
    sv.add_argument("--wait", type=float, default=1800.0, help="seconds to wait for the save")
    ru = sub.add_parser("run")
    ru.add_argument("--poll", type=float, default=30.0)
    ru.add_argument("--stop-file", type=Path, default=None)
    ru.add_argument("--once", action="store_true", help="exit when nothing is running or pending (default: wait for new jobs)")
    ru.add_argument("--gpu-mem", default="", help="packed jobs' capacity per GPU, e.g. P40=22,2060=5.2 (GiB)")
    ru.add_argument("--cpu-slots", type=float, default=float("inf"), help="packed jobs' total CPU slots (this machine)")
    ru.add_argument("--hosts", type=Path, default=None, help="remote hosts (JSON, see the module docstring)")
    ru.add_argument("--env", default="", help="KEY=VALUE,... for every job on this machine (e.g. DISPLAY=:0,QUEUE_SHOW=1)")
    args = ap.parse_args()
    path = args.queue.expanduser()

    hosts_file = getattr(args, "hosts", None) or os.environ.get("RUN_QUEUE_HOSTS")
    if hosts_file:  # run --hosts, or RUN_QUEUE_HOSTS for list / stop (remote jobs)
        HOSTS.update(json.loads(Path(os.path.expanduser(str(hosts_file))).read_text()))
    if args.op == "run":
        LOCAL_ENV.update(kv.split("=", 1) for kv in args.env.split(",") if kv)
        caps = {k: float(v) for k, v in (kv.split("=") for kv in args.gpu_mem.split(",") if kv)}
        run(path, args.poll, args.stop_file or path.with_suffix(".stop"), args.once, caps, args.cpu_slots)
        return
    if args.op == "save":  # outside the lock: the run takes up to an update to answer
        ok = save_resume(path, args.id, "stop" if args.stop else "hold" if args.hold else None, args.wait)
        sys.exit(0 if ok else 1)
    with locked(path):
        q = load(path)
        if args.op == "add":
            if any(j["id"] == args.id for j in q["jobs"]):
                raise SystemExit(f"job {args.id!r} exists")
            q["jobs"].append({"id": args.id, "order": args.order, "gpus": [g for g in args.gpus.split(",") if g],
                              "cwd": args.cwd, "cmd": args.cmd, "after": [x for x in args.after.split(",") if x],
                              "note": args.note, "status": "hold" if args.hold else "pending",
                              "added": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            if args.gpu_any is not None:
                q["jobs"][-1].update(gpu_any=[g for g in args.gpu_any.split(",") if g], mem=args.mem, cpu=args.cpu,
                                     ram=args.ram)
        elif args.op == "set":
            j = job(q, args.id)
            for kv in args.fields:
                k, v = kv.split("=", 1)
                j[k] = float(v) if k in ("order", "mem", "cpu", "ram") else (
                    [x for x in v.split(",") if x] if k in ("gpus", "after", "gpu_any") else v)
                if k == "status" and v in ("pending", "hold"):  # requeued by hand: forget the last attempt's place
                    for key in ("pid", "gpu", "host", "rpid", "rlog", "rrc", "rc", "ended"):
                        j.pop(key, None)
        elif args.op == "stop":
            j = job(q, args.id)
            if j.get("status") == "running":
                stop_job(j)
            j["status"] = "pending" if args.requeue else "hold"
            for key in ("pid", "gpu", "host", "rpid", "rlog", "rrc"):
                j.pop(key, None)
        elif args.op == "remove":
            q["jobs"] = [j for j in q["jobs"] if j["id"] != args.id]
        elif args.op == "list":
            refresh(q)
            for j in sorted(q["jobs"], key=lambda j: (j.get("status") != "running", j["order"])):
                where = j.get("gpu") or ("cpu" if packed(j) and j.get("status") == "running" else
                                         "|".join(j.get("gpu_any", [])) if packed(j) else ",".join(j.get("gpus", [])))
                print(f"{j['order']:>7g}  {j.get('status', 'pending'):8s} {where[:9]:9s} "
                      f"{j['id']:32s} {j.get('note', '')[:60]}")
        save(path, q)


if __name__ == "__main__":
    sys.exit(main())
