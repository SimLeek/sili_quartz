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


def _rq():
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_queue", TOOL)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_packing_fills_gpus_by_memory_cpu_and_free_memory():
    rq = _rq()
    table = {"Tesla P40": (0, 22.0), "NVIDIA GeForce RTX 2060": (1, 5.8)}
    caps = {"P40": 22.0, "2060": 5.2}
    pend = lambda i, **kw: {"id": i, "order": len(i), "status": "pending", **kw}  # noqa: E731
    jobs = [pend("a1", gpu_any=["P40"], mem=7, cpu=2), pend("a22", gpu_any=["P40"], mem=7, cpu=2),
            pend("a333", gpu_any=["P40"], mem=7, cpu=2), pend("a4444", gpu_any=["P40"], mem=7, cpu=2),
            pend("c55555", gpu_any=["2060", "P40"], mem=1.5, cpu=2),
            pend("c666666", gpu_any=["2060", "P40"], mem=1.5, cpu=2),
            pend("c7777777", gpu_any=["2060", "P40"], mem=1.5, cpu=2),
            pend("r88888888", gpu_any=[], cpu=1)]
    got = {j["id"]: j["gpu"] for j in rq.next_jobs({"jobs": jobs}, caps, 14, table)}
    # three agents fill the P40 (a fourth would pass 22 GiB); three 1.5 GiB controls fit the 2060 (capacity 4.5
    # of 5.2; free 5.8 -> 4.3 -> 2.8, still >= 1.5 + 0.5 for the third); CPU 6 + 6 + 1 = 13 <= 14
    assert got == {"a1": "P40", "a22": "P40", "a333": "P40", "c55555": "2060", "c666666": "2060",
                   "c7777777": "2060", "r88888888": None}


def test_packed_jobs_respect_free_memory_and_exclusive_jobs():
    rq = _rq()
    table = {"Tesla P40": (0, 3.0), "NVIDIA GeForce RTX 2060": (1, 5.8)}
    caps = {"P40": 22.0, "2060": 5.2}
    jobs = [{"id": "x", "order": 1, "status": "running", "gpus": ["2060"], "pid": 1},
            {"id": "p", "order": 2, "status": "pending", "gpu_any": ["2060", "P40"], "mem": 2.0},
            {"id": "q", "order": 3, "status": "pending", "gpu_any": ["P40"], "mem": 3.0}]
    got = {j["id"]: j["gpu"] for j in rq.next_jobs({"jobs": jobs}, caps, 14, table)}
    # the 2060 is held by an exclusive job; the P40 has 3 GiB free: p (2 + 0.5) fits, then q no longer does
    assert got == {"p": "P40"}


def test_remote_host_packing_ram_floor_and_paths(monkeypatch):
    import tools.run_queue as rq

    monkeypatch.setattr(rq, "HOSTS", {"ai0": {"ssh": "u@h", "key": "k", "home": "/home/Bee", "root": "/r/bee",
                                              "python": "/r/py", "gpus": {"1080": 7.0}, "cpu_slots": 4,
                                              "ram_free_gib": 4}})
    ram = {"v": 10.0}
    monkeypatch.setattr(rq, "remote_ram", lambda name: ram["v"])
    q = {"jobs": [{"id": f"J{i}", "order": i, "status": "pending", "cmd": "x", "gpu_any": ["P40", "1080"],
                   "mem": 2.0, "cpu": 2.0, "ram": 3.0} for i in range(4)]}
    table = {"1080": (0, 7.5)}  # no local P40 in the table: only the remote GPU can take them
    out = rq.next_jobs(q, {"P40": 22.0}, 14, table)
    # remote CPU slots (4) hold two 2-slot jobs; RAM 10 - 3 - 3 = 4 >= the 4 GiB floor, a third would break it
    assert [j["id"] for j in out] == ["J0", "J1"] and all(j["gpu"] == "1080" for j in out)
    ram["v"] = 6.5  # 6.5 - 3 < 4: nothing starts there
    for j in q["jobs"]:
        j.pop("gpu", None)
    assert rq.next_jobs(q, {"P40": 22.0}, 14, table) == []
    h = rq.HOSTS["ai0"]
    cmd = f"bash tools/gpu_guard.sh -- {rq.sys.executable} run.py --out /home/Bee/results_data/x > /home/Bee/results_data/x.out"
    assert rq.remap(h, cmd) == "bash tools/gpu_guard.sh -- /r/py run.py --out /r/bee/results_data/x > /r/bee/results_data/x.out"
    assert rq.host_of("1080") == "ai0" and rq.host_of("P40") is None


def test_a_large_job_that_does_not_fit_holds_its_card_against_later_jobs():
    rq = _rq()
    table = {"Tesla P40": (0, 6.0), "NVIDIA GeForce RTX 2060": (1, 5.8)}
    caps = {"P40": 22.0, "2060": 5.2}
    jobs = [{"id": "r", "order": 1, "status": "running", "gpu_any": ["P40"], "gpu": "P40", "mem": 16.0, "pid": 1},
            {"id": "big", "order": 2, "status": "pending", "gpu_any": ["P40"], "mem": 9.0},
            {"id": "small", "order": 3, "status": "pending", "gpu_any": ["P40"], "mem": 2.0},
            {"id": "other", "order": 4, "status": "pending", "gpu_any": ["P40", "2060"], "mem": 2.0},
            {"id": "huge", "order": 0, "status": "pending", "gpu_any": ["2060"], "mem": 30.0}]
    got = {j["id"]: j["gpu"] for j in rq.next_jobs({"jobs": jobs}, caps, 14, table)}
    # big (9 + 0.5 > 6 free) holds the P40: small waits, other goes to the 2060. huge can never fit the 2060
    # (above its cap), so it holds nothing.
    assert got == {"other": "2060"}


def test_a_host_runs_at_most_max_jobs(monkeypatch):
    import tools.run_queue as rq

    monkeypatch.setattr(rq, "HOSTS", {"laptop": {"ssh": "u@h", "key": "k", "home": "/home/Bee", "root": "/r/bee",
                                                 "python": "/r/py", "gpus": {"Ti": 5.5}, "cpu_slots": 4,
                                                 "ram_free_gib": 4, "max_jobs": 2}})
    monkeypatch.setattr(rq, "remote_ram", lambda name: 30.0)
    q = {"jobs": [{"id": "R", "order": 0, "status": "running", "host": "laptop", "gpu_any": ["Ti"], "gpu": "Ti",
                   "mem": 1.0, "cpu": 1.0, "pid": 1}]
         + [{"id": f"J{i}", "order": i + 1, "status": "pending", "cmd": "x", "gpu_any": ["Ti"], "mem": 1.0,
             "cpu": 1.0, "ram": 1.0} for i in range(3)]}
    out = rq.next_jobs(q, {}, 14, {"Ti": (0, 5.8)})
    # one running + one new = 2; memory (3 x 1 GiB) and CPU slots (4) would have allowed all three
    assert [j["id"] for j in out] == ["J0"]


def test_remote_status_with_an_empty_rc_file_does_not_crash(monkeypatch):
    import types

    import tools.run_queue as rq

    monkeypatch.setattr(rq, "HOSTS", {"ai0": {"ssh": "u@h", "key": "k", "home": "/home/Bee", "root": "/r/bee",
                                              "python": "/r/py", "gpus": {"1080": 7.0}}})
    # A: rc file there but still empty, alive (ending); B: rc 0; C: rc 3; D: no rc file, gone
    out = "A rc: alive\nB rc:0 gone\nC rc:3 gone\nD rc: gone\n"
    monkeypatch.setattr(rq, "_ssh", lambda h, cmd: types.SimpleNamespace(stdout=out))
    monkeypatch.setattr(rq, "_rsync", lambda *a, **k: None)
    q = {"jobs": [{"id": i, "status": "running", "host": "ai0", "rrc": f"/r/{i}.rc", "rpid": 1, "rlog": "l",
                   "log": "l"} for i in "ABCD"]}
    rq.refresh_remote(q)
    assert [(j["status"], j.get("rc")) for j in q["jobs"]] == [("running", None), ("done", 0), ("failed", 3),
                                                              ("failed", None)]


def test_finished_remote_results_are_freed_on_the_host_except_what_a_running_job_uses(monkeypatch):
    import types

    import tools.run_queue as rq

    h = {"ssh": "u@h", "key": "k", "home": "/home/Bee", "root": "/r/bee", "python": "/r/py", "gpus": {"Ti": 5.5}}
    monkeypatch.setattr(rq, "HOSTS", {"laptop": h})
    calls = []

    def ssh(host, cmd, timeout=None):
        calls.append(cmd)
        return types.SimpleNamespace(stdout="A rc:0 gone\nB rc: alive\n")

    monkeypatch.setattr(rq, "_ssh", ssh)
    monkeypatch.setattr(rq, "_rsync", lambda *a, **k: True)
    T = "/home/Bee/results_data/craftax"
    q = {"jobs": [{"id": "A", "status": "running", "host": "laptop", "rrc": "a.rc", "rpid": 1, "rlog": "l", "log": "l",
                   "cmd": f"py x.py --resume {T}/run_s0/final.pt --out {T}/trap/a > {T}/trap/a.out 2>&1"},
                  {"id": "B", "status": "running", "host": "laptop", "rrc": "b.rc", "rpid": 2, "rlog": "l", "log": "l",
                   "cmd": f"py x.py --resume {T}/run_s0/final.pt --frozen --out {T}/trap/b > {T}/trap/b.out 2>&1"}]}
    rq.refresh_remote(q)
    # A's outputs go; the final.pt B still reads stays; nothing outside the host's results tree is named
    assert calls[-1] == "rm -rf /r/bee/results_data/craftax/trap/a /r/bee/results_data/craftax/trap/a.out"


def test_gpu_table_skips_a_host_printing_an_error_instead_of_gpus(monkeypatch):
    import types

    import tools.run_queue as rq

    monkeypatch.setattr(rq, "HOSTS", {"laptop": {"ssh": "u@h", "key": "k", "gpus": {"Ti": 5.5}},
                                      "ai0": {"ssh": "u@h2", "key": "k", "gpus": {"1080": 7.0}}})
    replies = {"laptop": "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n",
               "ai0": "0, NVIDIA GeForce GTX 1080, 7000\n1, oops, [N/A]\n"}
    monkeypatch.setattr(rq, "_ssh", lambda h, cmd, timeout=None: types.SimpleNamespace(
        stdout=replies["laptop" if h["ssh"] == "u@h" else "ai0"]))
    monkeypatch.setattr(rq.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="garbage\n"))
    assert rq.gpu_table() == {"1080": (0, 7000 / 1024)}


def test_two_alike_cards_on_a_host_are_told_apart_by_index(monkeypatch):
    import types

    import tools.run_queue as rq

    monkeypatch.setattr(rq, "HOSTS", {"ai0": {"ssh": "u@h", "key": "k", "gpus": {"1080#0": 7.0, "1080#2": 7.0,
                                                                                  "1660": 5.0}}})
    smi = "0, NVIDIA GeForce GTX 1080, 7000\n1, NVIDIA GeForce GTX 1660 SUPER, 5000\n2, NVIDIA GeForce GTX 1080, 8000\n"
    monkeypatch.setattr(rq, "_ssh", lambda h, cmd, timeout=None: types.SimpleNamespace(stdout=smi))
    monkeypatch.setattr(rq.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout=""))
    monkeypatch.setattr(rq, "remote_ram", lambda hn: 100.0)
    table = rq.gpu_table()
    assert table == {"1080#0": (0, 7000 / 1024), "1080#2": (2, 8000 / 1024), "1660": (1, 5000 / 1024)}
    q = {"jobs": [{"id": f"j{k}", "order": k, "status": "pending", "gpu_any": ["P40", "1080"], "mem": 6.0,
                   "cpu": 1, "ram": 2} for k in range(3)]}
    picked = [j["gpu"] for j in rq.next_jobs(q, caps={"P40": 0.0}, cpu_slots=8, table=table)]
    assert picked == ["1080#0", "1080#2"]  # one 6 GiB job per 7 GiB card; the third waits


def test_save_asks_a_running_job_for_resume_pt_then_stops_and_holds_it(tmp_path):
    """The job answers a save.request (as craftax_ctec.py does after an update) with resume.pt."""
    path, out = tmp_path / "queue.json", tmp_path / "run"
    out.mkdir()
    cmd = (f": --out {out} ; while true; do if [ -e {out}/save.request ]; then echo w > {out}/resume.pt; "
           f"rm {out}/save.request; fi; sleep 0.2; done")
    q(path, "add", "--id", "j", "--order", "1", "--cmd", cmd)
    runner = threading.Thread(target=q, args=(path, "run", "--poll", "0.2", "--once"))
    runner.start()
    time.sleep(1.0)
    r = subprocess.run([sys.executable, str(TOOL), "--queue", str(path), "save", "j", "--hold", "--wait", "20"],
                       capture_output=True, text=True)
    runner.join(timeout=10)
    assert r.returncode == 0, r.stderr
    assert (out / "resume.pt").read_text() == "w\n" and not (out / "save.request").exists()
    assert json.loads(path.read_text())["jobs"][0]["status"] == "hold"  # --stop: pending (started again)


def test_save_withdraws_its_request_when_the_job_never_answers(tmp_path):
    path, out = tmp_path / "queue.json", tmp_path / "run"
    out.mkdir()
    q(path, "add", "--id", "j", "--order", "1", "--cmd", f": --out {out} ; sleep 30")
    runner = threading.Thread(target=q, args=(path, "run", "--poll", "0.2", "--once"))
    runner.start()
    time.sleep(1.0)
    r = subprocess.run([sys.executable, str(TOOL), "--queue", str(path), "save", "j", "--wait", "1"],
                       capture_output=True, text=True)
    assert r.returncode == 1 and not (out / "save.request").exists()
    q(path, "stop", "j")
    runner.join(timeout=10)


def test_a_saved_run_is_shipped_whole_to_the_host_that_continues_it(monkeypatch, tmp_path):
    import types

    import tools.run_queue as rq

    out = tmp_path / "results_data" / "run"
    out.mkdir(parents=True)
    (out / "resume.pt").write_text("w")
    (out / "log.jsonl").write_text("{}\n")
    monkeypatch.setattr(rq, "HOSTS", {"ai0": {"ssh": "u@h", "key": "k", "home": str(tmp_path), "root": "/r",
                                              "python": "/r/py", "gpus": {"1080": 7.0}}})
    synced = []
    monkeypatch.setattr(rq, "_rsync", lambda h, src, dst, extra=None, timeout=600: synced.append((src, dst)) or True)
    monkeypatch.setattr(rq, "_ssh", lambda h, cmd, timeout=60: types.SimpleNamespace(stdout="4242\n"))
    j = {"id": "j", "cmd": f"python x.py --out {out}", "gpu": "1080", "cwd": str(tmp_path)}
    assert rq.launch_remote(j, tmp_path / "logs", {"1080": (0, 7.0)})
    assert (str(out) + "/", "u@h:/r/results_data/run/") in synced
    assert not (out / "resume.pt").exists() and (out / "resume.shipped.pt").exists()
