"""Live status page for the GPU job queue on the training machine (tools/run_queue.py).

    python tools/runner_dashboard.py [--port 8765] [--queue ~/runs/queue.json]

Serves http://<host>:8765/ : GPUs and the CPU (use, temperature, memory, last hour), the runner
(alive, paused and why), what is running (elapsed, the trainer's latest numbers, prediction vs
copy over the run, the actor's decision rate; for a job whose command writes a JSON-lines log with
--out X.jsonl, its latest step and numbers), what runs next (and what is blocked because a job
it waits on failed), what finished, and what the agent sees (robonet's monitor frame). Standard
library only; reads files and nvidia-smi, writes nothing, makes no outbound requests. The page
polls /api every 5 s. tools/runner_dashboard_start.sh shows it as the desktop background.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOME = Path.home()
AZ = timezone(timedelta(hours=-7))  # Arizona: UTC-7, no daylight saving
SAMPLE_S = 5
HISTORY = 720  # GPU samples kept: an hour at 5 s
VERSION = str(round(os.stat(__file__).st_mtime))  # the page reloads itself when this changes
TRAINER_KEYS = ("step", "warm", "tether_mse", "tether_copy_mse", "reward_mean", "energy_kl", "pr", "ent",
                "grad_norm", "seconds", "gpu_gib", "query_pool", "critic_energy_beta", "critic_pred_beta")


def gpu_now() -> list[dict]:
    q = "index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for line in out.strip().splitlines():
        v = [s.strip() for s in line.split(",")]
        if len(v) < 7:
            continue

        def num(s):
            try:
                return float(s)
            except ValueError:
                return None

        name = v[1].replace("NVIDIA ", "").replace("GeForce ", "")
        rows.append({"index": int(v[0]), "name": name, "label": "P40" if "P40" in name else name.split()[-1],
                     "util": num(v[2]), "mem": num(v[3]), "mem_total": num(v[4]), "temp": num(v[5]),
                     "power": num(v[6])})
    return rows


def _cpu_times() -> tuple[int, int] | None:
    """(busy, total) jiffies over all cores since boot."""
    try:
        v = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    except (OSError, ValueError, IndexError):
        return None
    idle = v[3] + (v[4] if len(v) > 4 else 0)  # idle + iowait
    return sum(v) - idle, sum(v)


def _cpu_temp() -> float | None:
    """The CPU package temperature (k10temp's Tctl on AMD, coretemp's package sensor on Intel)."""
    for h in Path("/sys/class/hwmon").glob("hwmon*"):
        try:
            if (h / "name").read_text().strip() in ("k10temp", "coretemp", "zenpower"):
                return int((h / "temp1_input").read_text()) / 1000
        except (OSError, ValueError):
            continue
    return None


def cpu_now(prev: tuple[int, int] | None) -> tuple[dict, tuple[int, int] | None]:
    """The CPU since the previous sample: use %, load, memory, temperature."""
    cur = _cpu_times()
    util = None
    if cur and prev and cur[1] > prev[1]:
        util = 100.0 * (cur[0] - prev[0]) / (cur[1] - prev[1])
    mem = {}
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            k, v = ln.split(":", 1)
            mem[k] = int(v.split()[0]) / 1024 / 1024  # GiB
    except (OSError, ValueError):
        pass
    try:
        load = float(Path("/proc/loadavg").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        load = None
    total = mem.get("MemTotal")
    return {"label": "CPU", "cores": os.cpu_count(), "util": util, "load": load, "temp": _cpu_temp(),
            "mem_used": total - mem.get("MemAvailable", 0) if total else None, "mem_total": total}, cur


class GpuHistory(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.lock = threading.Lock()
        self.latest: list[dict] = []
        self.hist: dict[int, deque] = {}
        self.cpu: dict = {}
        self.cpu_hist: deque = deque(maxlen=HISTORY)

    def run(self):
        prev = None
        while True:
            rows = gpu_now()
            cpu, prev = cpu_now(prev)
            with self.lock:
                self.cpu = cpu
                self.cpu_hist.append((round(time.time()), cpu["util"], cpu["temp"]))
                self.latest = rows
                for r in rows:
                    self.hist.setdefault(r["index"], deque(maxlen=HISTORY)).append(
                        (round(time.time()), r["util"], r["temp"]))
            time.sleep(SAMPLE_S)

    def snapshot(self) -> list[dict]:
        with self.lock:
            return [{**r, "hist": list(self.hist.get(r["index"], []))} for r in self.latest]

    def cpu_snapshot(self) -> dict:
        with self.lock:
            return {**self.cpu, "hist": list(self.cpu_hist)}


def tail_lines(path: Path, nbytes: int) -> list[str]:
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - nbytes))
            data = fh.read().decode("utf-8", "replace")
    except OSError:
        return []
    lines = data.splitlines()
    return lines[1:] if size > nbytes else lines  # the first may be cut


def tail_json(path: Path, nbytes: int) -> list[dict]:
    out = []
    for line in tail_lines(path, nbytes):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def run_dir(job: dict) -> Path | None:
    cmd = job.get("cmd", "")
    m = re.search(r"--run\s+(\S+)", cmd)
    if m:
        return Path(os.path.expanduser(m.group(1)))
    m = re.search(r"train_session3\.sh\s+\S+\s+\S+\s+\S+\s+(\S+)", cmd)
    if m:
        return HOME / "runs" / f"t_{m.group(1)}"
    return None


def session_seconds(job: dict) -> float | None:
    cmd = job.get("cmd", "")
    m = re.search(r"train_session3\.sh\s+\S+\s+\S+\s+\S+\s+\S+\s+(\d+)", cmd) or re.search(r"--seconds\s+(\d+)", cmd)
    return float(m.group(1)) if m else None


def parse_t(s: str | None) -> float | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def az(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, AZ).strftime("%H:%M") if ts else None


PROGRESS_RE = re.compile(r"\[(\d+)/(\d+)\] elapsed (\S+) \| left (~?\S+)[^|]*(?:\| now: (.*))?")


def log_progress(job: dict) -> dict | None:
    """The last line of a job's queue log (progress bars rewrite one line with \\r); tools/report.py's
    '[done/total] elapsed .. | left .. | now: ..' parsed into fields."""
    if not job.get("log"):
        return None
    lines = tail_lines(Path(job["log"]), 6000)
    segs = [x.replace("\x1b[K", "").strip() for ln in lines for x in ln.split("\r")]
    segs = [x for x in segs if x]
    if not segs:
        return None
    last = segs[-1]
    m = PROGRESS_RE.search(last)
    if not m:
        return {"line": last[-200:]}
    return {"line": last[-200:], "done": int(m.group(1)), "total": int(m.group(2)), "elapsed": m.group(3),
            "left": m.group(4), "now": (m.group(5) or "").strip()[:120]}


JSONL_KEYS = ("loss", "eval_col0_vs_copy", "forced", "eval_participation", "eval_spread", "readout")
SERIES_KEYS = ("eval_col0_vs_copy", "eval_participation", "loss")


def jsonl_metrics(job: dict) -> dict | None:
    """A job whose command writes a JSON-lines log (--out X.jsonl, rows with "step"): its latest row's
    step and main numbers, the planned steps (--steps), one number over the run, and its last readout."""
    m = re.search(r"--out\s+(\S+\.jsonl)", job.get("cmd", ""))
    if not m:
        return None
    path = Path(os.path.expanduser(m.group(1)))
    if not path.is_absolute():
        path = Path(os.path.expanduser(job.get("cwd", "~"))) / path
    rows = [r for r in tail_json(path, 400_000) if isinstance(r.get("step"), (int, float))]
    st = re.search(r"--steps\s+(\d+)", job.get("cmd", ""))
    out: dict = {"path": str(path), "planned_steps": int(st.group(1)) if st else None}
    if not rows:
        return out
    out["step"] = rows[-1]["step"]
    numbered = [r for r in rows if any(isinstance(r.get(k), (int, float)) for k in JSONL_KEYS)]
    last = numbered[-1] if numbered else rows[-1]  # a final readout row carries no training numbers
    out["values"] = {k: last[k] for k in JSONL_KEYS if isinstance(last.get(k), (int, float))}
    ro = [r["readout"] for r in rows if isinstance(r.get("readout"), dict)]
    if ro:
        out["readout"] = ro[-1]
    try:
        out["age_s"] = round(time.time() - path.stat().st_mtime)
    except OSError:
        pass
    key = next((k for k in SERIES_KEYS if any(isinstance(r.get(k), (int, float)) for r in rows)), None)
    if key:
        series = [(r["step"], r[key]) for r in rows if isinstance(r.get(key), (int, float))]
        stride = max(1, len(series) // 240)
        out["series_key"], out["series"] = key, [(s, round(v, 5)) for s, v in series[::stride]]
    return out


def job_metrics(job: dict) -> dict:
    d = run_dir(job)
    out: dict = {"run_dir": str(d) if d else None}
    if not d:
        jl = jsonl_metrics(job)
        if jl:
            out["jsonl"] = jl
        else:
            out["progress"] = log_progress(job)
        return out
    rows = tail_json(d / "trainer.jsonl", 1_500_000)
    if rows:
        last = rows[-1]
        out["trainer"] = {k: last.get(k) for k in TRAINER_KEYS if last.get(k) is not None}
        out["trainer"]["age_s"] = round(time.time() - last["t"]) if last.get("t") else None
        out["trained_steps"] = sum(not r.get("warm") for r in rows)
        series = [(r["step"], r["tether_mse"] / r["tether_copy_mse"]) for r in rows
                  if r.get("tether_mse") is not None and r.get("tether_copy_mse")]
        stride = max(1, len(series) // 240)
        out["ratio_series"] = [(s, round(v, 4)) for s, v in series[::stride]]
    acts = tail_json(d / "actor.jsonl", 400_000)
    if acts and acts[-1].get("t"):
        now = time.time()
        recent = [a for a in acts if a.get("t") and now - a["t"] < 60]
        a = acts[-1]
        out["actor"] = {"age_s": round(now - a["t"]), "per_min": len(recent), "seconds": a.get("seconds"),
                        "prompt_tokens": a.get("prompt_tokens"), "query_pool": a.get("query_pool"),
                        "action": (a.get("raw") or "").replace("<|action_end|>", "")[:80]}
    return out


ERROR_RE = re.compile(r"(Error|Exception|SESSION_SHORT|abort|Killed|No such file|not found)")
EXIT_RE = re.compile(r"RESULT: |exited rc=")  # gpu_guard's summary: only when no error line says more


def failure_reason(job: dict) -> str | None:
    """The last error-looking line of a failed job: its queue log, else its run's trainer / actor output."""
    files = [Path(job["log"])] if job.get("log") else []
    d = run_dir(job)
    if d:
        files += [d / "trainer.out", d / "actor.log", d / "mc_watch.log"]
    for pattern in (ERROR_RE, EXIT_RE):
        for f in files:
            hits = [ln.strip() for ln in tail_lines(f, 60_000) if pattern.search(ln)]
            if hits:
                return f"{f.name}: {hits[-1][:220]}"
    return None


def pid_alive(pid) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def boot_time() -> float | None:
    try:
        for ln in Path("/proc/stat").read_text().splitlines():
            if ln.startswith("btime "):
                return float(ln.split()[1])
    except OSError:
        pass
    return None


def runner_alive() -> bool:
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            cmd = (p / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        if any(c.endswith(b"run_queue.py") for c in cmd) and b"run" in cmd:
            return True
    return False


def queue_state(qpath: Path) -> dict:
    try:
        jobs = json.loads(qpath.read_text())["jobs"]
    except (OSError, ValueError, KeyError):
        return {"error": f"cannot read {qpath}"}
    by_id = {j["id"]: j for j in jobs}
    now = time.time()
    counts: dict[str, int] = {}
    for j in jobs:
        counts[j["status"]] = counts.get(j["status"], 0) + 1

    def blocked(j) -> dict | None:
        """What this job waits on that will not finish by itself: failed jobs (act on them) and held
        jobs (deliberate), anywhere up its chain of `after` jobs."""
        seen, stack, failed, held = set(), list(j.get("after") or []), [], []
        while stack:
            a = stack.pop()
            if a in seen or a not in by_id:
                continue
            seen.add(a)
            p = by_id[a]
            if p["status"] == "failed":
                failed.append(a)
            elif p["status"] == "hold":
                held.append(a)
            if p["status"] in ("pending", "hold"):
                stack += p.get("after") or []
        if failed:
            return {"kind": "failed", "text": f"waits on failed {', '.join(sorted(failed))}"}
        if held:
            return {"kind": "hold", "text": f"waits on {len(held)} held job{'s' if len(held) > 1 else ''}"}
        return None

    running = []
    for j in sorted((j for j in jobs if j["status"] == "running"), key=lambda j: j["order"]):
        st = parse_t(j.get("started"))
        running.append({"id": j["id"], "note": j.get("note", ""), "gpus": j.get("gpus", []),
                        "gone": not pid_alive(j.get("pid")),
                        "started": az(st), "elapsed_s": round(now - st) if st else None,
                        "planned_s": session_seconds(j), **job_metrics(j)})
    pending = sorted((j for j in jobs if j["status"] == "pending"), key=lambda j: j["order"])
    nxt = [{"id": j["id"], "note": j.get("note", ""), "gpus": j.get("gpus", []), "blocked": blocked(j),
            "planned_s": session_seconds(j)} for j in pending[:12]]
    ended = sorted((j for j in jobs if j["status"] in ("done", "failed") and j.get("ended")),
                   key=lambda j: j["ended"], reverse=True)
    recent = []
    for j in ended[:10]:
        st, en = parse_t(j.get("started")), parse_t(j.get("ended"))
        recent.append({"id": j["id"], "note": j.get("note", ""), "status": j["status"], "rc": j.get("rc"),
                       "ended": az(en), "dur_s": round(en - st) if st and en else None,
                       "reason": failure_reason(j) if j["status"] == "failed" else None})
    pause = qpath.with_name("queue.pause")
    alive = runner_alive()
    log = tail_lines(qpath.with_name("queue_runner.log"), 8000)[-(16 if not alive else 6):]
    stop = qpath.with_suffix(".stop")
    bt = boot_time()
    return {"stop_file": stop.exists(), "booted": datetime.fromtimestamp(bt, AZ).strftime("%b %d %H:%M") if bt else None,
            "counts": counts, "running": running, "next": nxt, "pending_total": len(pending),
            "recent": recent, "paused": pause.read_text().strip() or "paused" if pause.exists() else None,
            "runner_alive": alive, "log": log}


def game_state() -> dict:
    mon = HOME / "robonet_logs" / "monitor"
    try:
        s = json.loads((mon / "status.json").read_text())
    except (OSError, ValueError):
        return {"available": False}
    frame = mon / "frame.png"
    keys = [a.get("key") for a in s.get("recent_actions", []) if a.get("event") == "key" and a.get("pressed")]
    return {"available": True, "age_s": round(time.time() - s.get("t", 0)),
            "frame_age_s": round(time.time() - frame.stat().st_mtime) if frame.exists() else None,
            "input_source": s.get("input_source"), "ai_alive": s.get("ai_alive"),
            "frames_per_s": s.get("frames_to_ai_per_s"), "actions_per_s": s.get("ai_actions_per_s"),
            "recent_keys": keys[-12:], "menu_visible": s.get("menu_visible")}


REPORT = HOME / "runs" / "report"


def report_pages() -> list:
    """The results pages to link from the header, newest first."""
    try:
        return [p.name for p in sorted(REPORT.glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)]
    except OSError:
        return []


def open_local(what: str) -> tuple:
    """Opens a results page in the viewer Firefox, or the browser guard's passphrase dialog, on this
    machine's screen. The dashboard window itself can't show them: openbox keeps that Firefox below every
    window (it is the desktop background), and it covers the desktop icons. Returns (http code, message)."""
    env = dict(os.environ, DISPLAY=os.environ.get("DISPLAY", ":0"),
               XAUTHORITY=os.environ.get("XAUTHORITY", f"/run/user/{os.getuid()}/lyxauth"),
               MOZ_CRASHREPORTER_DISABLE="1")
    if what == "guard":
        cmd = ["python3", str(Path(__file__).with_name("browser_guard_toggle.py"))]
    elif what in report_pages():
        import importlib.util
        spec = importlib.util.spec_from_file_location("browser_guard", Path(__file__).with_name("browser_guard.py"))
        bg = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bg)
        if bg.session_running():
            return 409, "a training session is running: the game's focus guard would close the page"
        prof = REPORT / "ffprofile"  # the viewer profile the browser guard spares (tools/browser_guard.py)
        prof.mkdir(parents=True, exist_ok=True)
        quiet = HOME / "runs" / "dashboard" / "ffprofile" / "user.js"  # no traffic off the machine
        if quiet.exists() and not (prof / "user.js").exists():
            (prof / "user.js").write_text(quiet.read_text())
        cmd = ["firefox", "--profile", str(prof), str(REPORT / what)]  # an open viewer gets a new tab
    else:
        return 404, "unknown page"
    subprocess.Popen(cmd, env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 200, "opened"


OPEN = open_local  # tests swap it


def is_local(addr: str) -> bool:
    return addr in ("127.0.0.1", "::1")


def make_handler(gh: GpuHistory, qpath: Path):
    page = PAGE.encode()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                self.send(200, page, "text/html; charset=utf-8")
            elif path == "/api":
                now = time.time()
                body = {"version": VERSION, "now": datetime.fromtimestamp(now, AZ).strftime("%a %b %d  %H:%M:%S"), "t": now,
                        "host": os.uname().nodename, "gpus": gh.snapshot(), "cpu": gh.cpu_snapshot(), "queue": queue_state(qpath),
                        "game": game_state(), "pages": report_pages()}
                self.send(200, json.dumps(body).encode(), "application/json")
            elif path == "/frame.png":
                try:
                    self.send(200, (HOME / "robonet_logs" / "monitor" / "frame.png").read_bytes(), "image/png")
                except OSError:
                    self.send(404, b"", "text/plain")
            else:
                self.send(404, b"not found", "text/plain")

        def do_POST(self):
            path = self.path.split("?")[0]
            if not path.startswith("/open/"):
                self.send(404, b"not found", "text/plain")
            elif not is_local(self.client_address[0]):  # the server is reachable from the LAN
                self.send(403, b"only from this machine's own screen", "text/plain")
            else:
                code, msg = OPEN(path[len("/open/"):])
                self.send(code, msg.encode(), "text/plain")

    return H


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bee Runner</title>
<style>
:root{--bg:#0f1418;--panel:#171e24;--line:#26313a;--ink:#e3e9ee;--mute:#8796a3;--dim:#5b6873;
--heat:#f2a33a;--cool:#5aa9e6;--ok:#56c38a;--warn:#e6c04c;--bad:#e45f5a;
--mono:"Adwaita Mono","DejaVu Sans Mono","FreeMono",monospace;--sans:"Adwaita Sans","DejaVu Sans","FreeSans",sans-serif}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.35 var(--sans)}
body{padding:18px 22px 44px;min-height:100vh}
header{display:flex;align-items:baseline;gap:18px;margin-bottom:14px}
h1{font:600 22px var(--sans);margin:0;letter-spacing:.02em}
.clock{font:500 22px var(--mono);color:var(--mute);font-variant-numeric:tabular-nums}
.pill{font:600 12px var(--sans);letter-spacing:.08em;text-transform:uppercase;padding:3px 9px;border-radius:99px;border:1px solid}
.p-ok{color:var(--ok);border-color:var(--ok)}.p-bad{color:var(--bad);border-color:var(--bad)}.p-warn{color:var(--warn);border-color:var(--warn)}.p-mute{color:var(--mute);border-color:var(--line)}
.banner{background:#3a1d1c;border:1px solid var(--bad);color:#ffd9d6;padding:8px 12px;border-radius:6px;margin-bottom:12px;font:14px var(--mono)}
.grid{display:grid;grid-template-columns:360px minmax(0,1fr) 400px;gap:16px;align-items:start}
section{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.col{display:flex;flex-direction:column;gap:16px;min-width:0}
h2{font:600 11px var(--sans);letter-spacing:.14em;text-transform:uppercase;color:var(--mute);margin:0 0 10px}
.gpu .top{display:flex;justify-content:space-between;align-items:baseline}
.gpu .name{font:600 17px var(--sans)}.big{font:600 40px var(--mono);font-variant-numeric:tabular-nums;line-height:1}
.kv{display:grid;grid-template-columns:auto 1fr;gap:2px 12px;font:13px var(--mono);color:var(--mute)}.kv b{color:var(--ink);font-weight:500;text-align:right}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:8px 0}.bar i{display:block;height:100%;background:var(--cool)}
svg{display:block;width:100%}
.job{border-top:1px solid var(--line);padding-top:12px;margin-top:12px}.job:first-of-type{border:0;padding:0;margin:0}
.job .id{font:600 20px var(--mono)}.note{color:var(--mute);font-size:13px}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:8px;margin:10px 0}
.metric{background:#11171c;border:1px solid var(--line);border-radius:6px;padding:6px 8px}.metric span{display:block;font:11px var(--sans);color:var(--dim);text-transform:uppercase;letter-spacing:.08em}
.metric b{font:500 17px var(--mono);font-variant-numeric:tabular-nums}
.frame{position:relative}.frame img{width:100%;max-height:42vh;border-radius:6px;border:1px solid var(--line);display:block;background:#000;aspect-ratio:16/9;object-fit:contain}
.keys{font:13px var(--mono);color:var(--mute);margin-top:6px;overflow-wrap:anywhere}
ul{list-style:none;margin:0;padding:0}li{display:grid;grid-template-columns:1fr auto;gap:2px 8px;padding:6px 0;border-bottom:1px solid var(--line)}li:last-child{border:0}
li .jid{font:13px var(--mono)}li .sub{grid-column:1/-1;color:var(--dim);font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.blocked{color:var(--bad)}.log{font:12px var(--mono);color:var(--dim);white-space:pre-wrap;overflow-wrap:anywhere}
.idle{font:600 26px var(--sans);color:var(--warn)}
.legend{font:12px var(--mono);color:var(--dim);display:flex;gap:14px}.legend i{display:inline-block;width:10px;height:3px;vertical-align:middle;margin-right:5px}
@media (max-width:1100px){.grid{grid-template-columns:1fr}}
nav{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap;align-items:baseline}
nav button{font:13px var(--sans);color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:4px 10px;cursor:pointer}
nav button:hover,nav button:focus-visible{border-color:var(--cool);outline:none}nav .msg{font-size:12px;color:var(--warn)}
</style></head><body>
<header><h1>Bee runner</h1><span class="clock" id="clock">–</span><span id="runner" class="pill p-mute">…</span><span id="counts" class="note"></span>
 <nav id="links"></nav></header>
<div id="banner"></div>
<div class="grid">
 <div class="col" id="gpus"></div>
 <div class="col"><section id="running"><h2>Running now</h2></section>
  <section><h2>What the agent sees</h2><div class="frame"><img id="frame" alt="robonet monitor frame"></div><div class="keys" id="game"></div></section></div>
 <div class="col"><section><h2>Up next</h2><ul id="next"></ul></section><section><h2>Finished</h2><ul id="recent"></ul></section>
  <section><h2 id="loghead">Runner log (UTC)</h2><div class="log" id="log"></div></section></div>
</div>
<script>
const $=id=>document.getElementById(id), esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const dur=s=>{if(s==null)return"–";s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?`${h}h ${String(m).padStart(2,"0")}m`:m?`${m}m ${String(s%60).padStart(2,"0")}s`:`${s}s`};
const f=(v,d=3)=>v==null?"–":typeof v==="number"?(Math.abs(v)>=1000?v.toFixed(0):v.toFixed(d)):esc(v);
function spark(vals,{w=320,h=48,lo=null,hi=null,color="var(--cool)",ref=null}={}){
 const pts=vals.filter(v=>v!=null);if(pts.length<2)return`<svg viewBox="0 0 ${w} ${h}" height="${h}"></svg>`;
 lo=lo??Math.min(...pts,ref??Infinity);hi=hi??Math.max(...pts,ref??-Infinity);if(hi-lo<1e-9)hi=lo+1;
 const X=i=>i/(vals.length-1)*w,Y=v=>h-2-(v-lo)/(hi-lo)*(h-4);
 const d=vals.map((v,i)=>v==null?"":`${X(i).toFixed(1)},${Y(v).toFixed(1)}`).filter(Boolean).join(" L");
 const r=ref!=null?`<line x1="0" x2="${w}" y1="${Y(ref)}" y2="${Y(ref)}" stroke="var(--dim)" stroke-dasharray="4 4"/>`:"";
 const lv=vals[vals.length-1];
 return`<svg viewBox="0 0 ${w} ${h}" height="${h}" preserveAspectRatio="none">${r}<path d="M${d}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke"/>${lv!=null?`<circle cx="${w}" cy="${Y(lv)}" r="3" fill="${color}"/>`:""}</svg>`}
function gpuCard(g){
 const hot=g.temp>=78?"var(--bad)":g.util>=50?"var(--heat)":"var(--ink)";
 const mem=g.mem_total?g.mem/g.mem_total*100:0;
 return`<section class="gpu"><div class="top"><span class="name">${esc(g.label)}</span><span class="note">${esc(g.name)}</span></div>
 <div class="top" style="margin-top:6px"><span class="big" style="color:${hot}">${f(g.util,0)}%</span><span class="big" style="font-size:26px;color:${g.temp>=78?"var(--bad)":"var(--mute)"}">${f(g.temp,0)}°C</span></div>
 <div class="bar"><i style="width:${mem.toFixed(1)}%"></i></div>
 <div class="kv"><span>memory</span><b>${(g.mem/1024).toFixed(1)} / ${(g.mem_total/1024).toFixed(1)} GiB</b><span>power</span><b>${f(g.power,0)} W</b></div>
 <div style="margin-top:8px">${spark(g.hist.map(h=>h[1]),{lo:0,hi:100,color:"var(--heat)",h:40})}${spark(g.hist.map(h=>h[2]),{lo:20,hi:90,color:"var(--cool)",h:28})}</div>
 <div class="legend"><span><i style="background:var(--heat)"></i>use %</span><span><i style="background:var(--cool)"></i>°C</span><span>last ${dur(g.hist.length*5)}</span></div></section>`}
function cpuCard(c){
 if(!c||!c.label)return"";
 const hot=c.temp>=85?"var(--bad)":c.util>=50?"var(--heat)":"var(--ink)";
 const mem=c.mem_total?c.mem_used/c.mem_total*100:0;
 return`<section class="gpu"><div class="top"><span class="name">CPU</span><span class="note">${f(c.cores,0)} threads</span></div>
 <div class="top" style="margin-top:6px"><span class="big" style="color:${hot}">${f(c.util,0)}%</span><span class="big" style="font-size:26px;color:${c.temp>=85?"var(--bad)":"var(--mute)"}">${f(c.temp,0)}°C</span></div>
 <div class="bar"><i style="width:${mem.toFixed(1)}%"></i></div>
 <div class="kv"><span>memory</span><b>${f(c.mem_used,1)} / ${f(c.mem_total,1)} GiB</b><span>load (1 min)</span><b>${f(c.load,2)}</b></div>
 <div style="margin-top:8px">${spark(c.hist.map(h=>h[1]),{lo:0,hi:100,color:"var(--heat)",h:40})}${spark(c.hist.map(h=>h[2]),{lo:20,hi:95,color:"var(--cool)",h:28})}</div>
 <div class="legend"><span><i style="background:var(--heat)"></i>use %</span><span><i style="background:var(--cool)"></i>°C</span><span>last ${dur(c.hist.length*5)}</span></div></section>`}
const NICE={loss:"loss",eval_col0_vs_copy:"eval pred / copy",forced:"forced share",eval_participation:"eff. dims",eval_spread:"spread"};
function jsonlBlock(J){
 if(!J.step&&J.step!==0)return`<div class="note" style="margin-top:8px">no rows yet in ${esc(J.path)}</div>`;
 const pct=J.planned_steps?Math.min(100,J.step/J.planned_steps*100):null, v=J.values||{};
 const ro=J.readout?Object.entries(J.readout).map(([k,x])=>`${esc(k)} ${(x*100).toFixed(1)}%`).join(" · "):"";
 return`${pct!=null?`<div class="bar"><i style="width:${pct.toFixed(1)}%;background:var(--cool)"></i></div>`:""}
 <div class="metrics"><div class="metric"><span>step</span><b>${f(J.step,0)}${J.planned_steps?" / "+J.planned_steps:""}</b></div>
 ${Object.entries(v).slice(0,3).map(([k,x])=>`<div class="metric"><span>${esc(NICE[k]||k)}</span><b>${f(x,3)}</b></div>`).join("")}</div>
 ${ro?`<div class="kv"><span>readout</span><b>${ro}</b></div>`:""}
 ${(J.series||[]).length>1?`${spark(J.series.map(p=>p[1]),{ref:J.series_key==="eval_col0_vs_copy"?1:null,color:"var(--ok)",h:56})}<div class="legend"><span><i style="background:var(--ok)"></i>${esc(NICE[J.series_key]||J.series_key)} over the run</span></div>`:""}
 ${J.age_s>600?`<div class="blocked" style="margin-top:6px">log silent for ${dur(J.age_s)}</div>`:""}`}
function jobCard(j){
 const t=j.trainer||{},a=j.actor,pct=j.planned_s&&j.elapsed_s?Math.min(100,j.elapsed_s/j.planned_s*100):null;
 const ratio=t.tether_mse!=null&&t.tether_copy_mse?t.tether_mse/t.tether_copy_mse:null;
 const stale=t.age_s!=null&&t.age_s>120;
 return`<div class="job"><div class="top" style="display:flex;justify-content:space-between;align-items:baseline;gap:12px"><span class="id">${esc(j.id)}</span>
 <span class="note">${esc(j.gpus.join(" + "))} · started ${esc(j.started)} AZ · ${dur(j.elapsed_s)}${j.planned_s?" of "+dur(j.planned_s):""}</span></div>
 <div class="note">${esc(j.note)}</div>${pct!=null?`<div class="bar"><i style="width:${pct.toFixed(1)}%;background:var(--heat)"></i></div>`:""}
 ${j.trainer?`<div class="metrics">
 <div class="metric"><span>step</span><b>${f(t.step,0)}</b></div>
 <div class="metric"><span>phase</span><b style="color:${t.warm?"var(--warn)":"var(--ok)"}">${t.warm?"warm-up":"training"}</b></div>
 <div class="metric"><span>trained steps</span><b>${f(j.trained_steps,0)}</b></div>
 <div class="metric"><span>s / step</span><b>${f(t.seconds,2)}</b></div>
 <div class="metric"><span>pred / copy</span><b style="color:${ratio==null?"":ratio<1?"var(--ok)":"var(--warn)"}">${f(ratio,3)}</b></div>
 <div class="metric"><span>reward</span><b>${f(t.reward_mean,3)}</b></div>
 <div class="metric"><span>energy KL</span><b>${f(t.energy_kl,4)}</b></div>
 <div class="metric"><span>GPU GiB</span><b>${f(t.gpu_gib,1)}</b></div></div>
 ${(j.ratio_series||[]).length>1?`${spark(j.ratio_series.map(p=>p[1]),{ref:1,color:"var(--ok)",h:56})}<div class="legend"><span><i style="background:var(--ok)"></i>prediction error ÷ copy error, below the dashed line = beats copy</span></div>`:""}
 ${stale?`<div class="blocked" style="margin-top:6px">trainer silent for ${dur(t.age_s)}</div>`:""}`:j.jsonl?jsonlBlock(j.jsonl):j.progress&&j.progress.total?`<div class="bar"><i style="width:${(100*j.progress.done/j.progress.total).toFixed(1)}%;background:var(--cool)"></i></div>
 <div class="kv" style="margin-top:8px"><span>progress</span><b>${j.progress.done} / ${j.progress.total} · ${esc(j.progress.elapsed)} elapsed · ${esc(j.progress.left)} left (its estimate)</b>${j.progress.now?`<span>now</span><b>${esc(j.progress.now)}</b>`:""}</div>`:j.progress?`<div class="log" style="margin-top:8px">${esc(j.progress.line)}</div>`:`<div class="note" style="margin-top:8px">no trainer log yet${j.run_dir?" in "+esc(j.run_dir):""}</div>`}
 ${a?`<div class="kv" style="margin-top:8px"><span>actor</span><b>${a.per_min} decisions / min · ${f(a.seconds,2)} s each · ${f(a.prompt_tokens,0)} tokens${a.query_pool?" · slots k="+a.query_pool:""}</b><span>last action</span><b>${esc(a.action)}</b></div>`:""}</div>`}
async function tick(){
 let d;try{d=await (await fetch("/api",{cache:"no-store"})).json()}catch(e){$("runner").className="pill p-bad";$("runner").textContent="dashboard offline";return}
 if(window.V&&d.version!==window.V){location.reload();return}window.V=d.version;
 links(d.pages);
 const q=d.queue;$("clock").textContent=d.now+" AZ";
 const busy=(q.running||[]).length;
 $("runner").className="pill "+(!q.runner_alive?"p-bad":q.paused?"p-warn":busy?"p-ok":"p-warn");
 $("runner").textContent=!q.runner_alive?"runner down":q.paused?"paused":busy?`running ${busy}`:"idle";
 $("counts").textContent=Object.entries(q.counts||{}).map(([k,v])=>`${v} ${k}`).join(" · ");
 const stuck=(q.next||[]).filter(n=>n.blocked);
 const why=!q.runner_alive?(q.stop_file?"it was stopped with the stop file (~/runs/queue.stop); remove the file and start the runner to continue":"no stop file, so it exited or crashed: the end of its log is below (machine up since "+esc(q.booted)+" AZ)"):"";
 $("banner").innerHTML=(q.paused?`<div class="banner">Queue paused: ${esc(q.paused)}<br>To resume: rm ~/runs/queue.pause</div>`:"")+(!q.runner_alive?`<div class="banner">The queue runner is not running: ${why}.</div>`:"")+
  (q.running||[]).filter(j=>j.gone).map(j=>`<div class="banner">${esc(j.id)} is marked running but its process is gone.</div>`).join("")+
  (!busy&&stuck.length?`<div class="banner">Nothing is running: ${stuck.length} queued job(s) ${esc(stuck[0].blocked.text)}${stuck.some(n=>n.blocked.kind==="failed")?"":" (on hold on purpose)"}.</div>`:"");
 $("gpus").innerHTML=(d.gpus||[]).map(gpuCard).join("")+cpuCard(d.cpu);
 $("running").innerHTML=`<h2>Running now</h2>`+(busy?q.running.map(jobCard).join(""):`<div class="idle">Nothing running</div>`);
 $("next").innerHTML=(q.next||[]).map(n=>`<li><span class="jid">${esc(n.id)}</span><span class="note" style="${n.blocked?`color:var(--${n.blocked.kind==="failed"?"bad":"warn"})`:""}">${n.blocked?esc(n.blocked.text):esc(n.gpus.join("+"))+(n.planned_s?" · "+dur(n.planned_s):"")}</span><span class="sub">${esc(n.note)}</span></li>`).join("")+
  (q.pending_total>(q.next||[]).length?`<li><span class="note">+ ${q.pending_total-q.next.length} more</span></li>`:"");
 $("recent").innerHTML=(q.recent||[]).map(r=>`<li><span class="jid">${esc(r.id)}</span><span class="pill ${r.status==="done"?"p-ok":"p-bad"}">${r.status==="done"?"done":"failed rc "+esc(r.rc)}</span><span class="sub">${esc(r.ended)} AZ · ${dur(r.dur_s)} · ${esc(r.note)}</span>${r.reason?`<span class="sub blocked" style="white-space:normal">${esc(r.reason)}</span>`:""}</li>`).join("");
 $("log").textContent=(q.log||[]).join("\n");$("loghead").textContent=q.runner_alive?"Runner log (UTC)":"Runner log (UTC) — why it stopped";
 const g=d.game;
 if(g.available){$("frame").src="/frame.png?t="+Date.now();
  $("game").innerHTML=`input: <b>${esc(g.input_source)}</b> · AI ${g.ai_alive?"<span style='color:var(--ok)'>connected</span>":"not connected"} · ${f(g.frames_per_s,1)} frames/s · ${f(g.actions_per_s,1)} actions/s · frame ${dur(g.frame_age_s)} old${g.recent_keys.length?"<br>keys: "+g.recent_keys.map(esc).join(" "):""}`}
 else $("game").textContent="robonet monitor not available";
}
async function openLocal(what){
 let r;try{r=await fetch("/open/"+encodeURIComponent(what),{method:"POST"})}catch(e){return}
 if(!r.ok){const m=document.querySelector("nav .msg");if(m)m.textContent=await r.text()}
}
function links(pages){
 const key=JSON.stringify(pages);if(window.L===key)return;window.L=key;
 const nice=n=>n==="run_guide.html"?"Run guide":n.replace(/\.html$/,"").replace(/[_-]/g," ");
 $("links").innerHTML=(pages||[]).map(p=>`<button data-open="${esc(p)}">${esc(nice(p))}</button>`).join("")+
  `<button data-open="guard" title="turn the browser guard on or off (asks the passphrase)">Browser guard…</button><span class="msg"></span>`;
 $("links").querySelectorAll("button").forEach(b=>b.onclick=()=>openLocal(b.dataset.open));
}
tick();setInterval(tick,5000);
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bind", default="0.0.0.0", help="0.0.0.0: also reachable from the LAN")
    ap.add_argument("--queue", default=str(HOME / "runs" / "queue.json"))
    a = ap.parse_args()
    gh = GpuHistory()
    gh.start()
    srv = ThreadingHTTPServer((a.bind, a.port), make_handler(gh, Path(os.path.expanduser(a.queue))))
    print(f"runner dashboard on http://{a.bind}:{a.port}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
