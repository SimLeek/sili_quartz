"""tools/run_queue.py: order, GPU conflicts, dependencies, failures and live edits."""

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "run_queue.py"


def q(path, *args):
    return subprocess.run([sys.executable, str(TOOL), "--queue", str(path), *args],
                          capture_output=True, text=True, check=True).stdout


def test_queue_runs_by_order_respects_gpus_and_dependencies(tmp_path):
    path = tmp_path / "queue.json"
    out = tmp_path / "out.txt"
    stamp = f"date +%s.%N >> {out}; echo"
    q(path, "add", "--id", "late", "--order", "30", "--gpus", "P40", "--cmd", f"{stamp} late >> {out}")
    q(path, "add", "--id", "first", "--order", "10", "--gpus", "P40", "--cmd", f"sleep 0.6; {stamp} first >> {out}")
    q(path, "add", "--id", "other_gpu", "--order", "20", "--gpus", "2060", "--cmd", f"{stamp} other >> {out}")
    q(path, "add", "--id", "needs_first", "--order", "5", "--gpus", "2060", "--after", "first",
      "--cmd", f"{stamp} needs >> {out}")
    q(path, "add", "--id", "fails", "--order", "40", "--cmd", "exit 3")
    q(path, "add", "--id", "held", "--order", "1", "--hold", "--cmd", f"echo held >> {out}")

    runner = threading.Thread(target=q, args=(path, "run", "--poll", "0.2", "--once"))
    runner.start()
    time.sleep(0.3)
    q(path, "set", "late", "order=15")  # a live edit: late now runs before other_gpu would be blocked by nothing
    runner.join(timeout=30)

    words = [ln for ln in out.read_text().split() if not ln[0].isdigit()]
    assert "held" not in words
    # first (P40) and other_gpu (2060) start together; needs_first waits for first; late shares P40 with first
    assert words.index("first") < words.index("needs") and words.index("first") < words.index("late")
    jobs = {j["id"]: j for j in json.loads(path.read_text())["jobs"]}
    assert jobs["fails"]["status"] == "failed" and jobs["fails"]["rc"] == 3
    assert all(jobs[k]["status"] == "done" for k in ("first", "late", "other_gpu", "needs_first"))
    assert jobs["held"]["status"] == "hold" and jobs["late"]["order"] == 15


def test_stop_kills_gpu_guard_style_workloads_and_holds_the_job(tmp_path):
    """A job whose workload runs in its own process group (as gpu_guard does) is fully stopped."""
    path = tmp_path / "queue.json"
    log = tmp_path / "inner.log"  # the workload reports to its own file, as gpu_guard under a redirect does
    cmd = (f"setsid bash -c 'sleep 60' & echo \"launched pid=$! pgid=$!\" > {log}; wait")
    q(path, "add", "--id", "j", "--order", "1", "--cmd", cmd)
    runner = threading.Thread(target=q, args=(path, "run", "--poll", "0.2", "--once"))
    runner.start()
    time.sleep(1.0)
    jobs = json.loads(path.read_text())["jobs"]
    inner = int(log.read_text().split("pgid=")[1].split()[0])
    q(path, "stop", "j")
    runner.join(timeout=10)
    assert not runner.is_alive()
    time.sleep(0.3)
    try:
        import os
        os.kill(inner, 0)
        alive = True
    except OSError:
        alive = False
    assert not alive
    assert json.loads(path.read_text())["jobs"][0]["status"] == "hold"


def test_requeue_exit_pauses_the_batch_and_the_job_runs_again_after(tmp_path):
    path = tmp_path / "queue.json"
    pause = tmp_path / "queue.pause"
    out = tmp_path / "out.txt"
    # first attempt: the prerequisite is missing, so the job pauses the queue and asks to be requeued
    q(path, "add", "--id", "session", "--order", "10", "--gpus", "P40",
      "--cmd", f"if [ -e {tmp_path}/ready ]; then echo ran >> {out}; else echo no game > {pause}; exit 75; fi")
    q(path, "add", "--id", "next", "--order", "20", "--gpus", "P40", "--cmd", f"echo next >> {out}")
    runner = threading.Thread(target=q, args=(path, "run", "--poll", "0.2", "--once"))
    runner.start()
    time.sleep(1.5)
    jobs = {j["id"]: j for j in json.loads(path.read_text())["jobs"]}
    assert jobs["session"]["status"] == "pending" and jobs["session"]["requeued"] == 1
    assert jobs["next"]["status"] == "pending" and not out.exists()  # nothing starts while paused
    (tmp_path / "ready").write_text("")
    pause.unlink()
    runner.join(timeout=30)
    jobs = {j["id"]: j for j in json.loads(path.read_text())["jobs"]}
    assert jobs["session"]["status"] == "done" and jobs["next"]["status"] == "done"
    assert out.read_text().split() == ["ran", "next"]
