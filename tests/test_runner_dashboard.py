"""The dashboard's /open/ links: local-only, and only known pages."""

import importlib.util
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("runner_dashboard", ROOT / "tools" / "runner_dashboard.py")
rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rd)


class _NoGpus:
    def snapshot(self):
        return []


def test_open_link_from_this_machine_reaches_the_opener(tmp_path):
    opened = []
    rd.OPEN = lambda what: (opened.append(what), (200, "opened"))[1]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), rd.make_handler(_NoGpus(), tmp_path / "queue.json"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}"
        r = urllib.request.urlopen(urllib.request.Request(url + "/open/guard", method="POST"), timeout=5)
        assert r.status == 200 and opened == ["guard"]
        try:
            urllib.request.urlopen(urllib.request.Request(url + "/nope", method="POST"), timeout=5)
            raise AssertionError("expected 404")
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()
        rd.OPEN = rd.open_local


def test_only_loopback_clients_may_open_things():
    assert rd.is_local("127.0.0.1") and rd.is_local("::1")
    assert not rd.is_local("192.168.1.20")


def test_unknown_pages_are_refused(monkeypatch):
    monkeypatch.setattr(rd, "report_pages", lambda: ["results_2026-12-10.html"])
    assert rd.open_local("../../etc/passwd")[0] == 404


def test_jsonl_job_shows_latest_step_numbers_and_readout(tmp_path):
    log = tmp_path / "m.jsonl"
    log.write_text('{"args": {}}\n{"step": 500, "loss": 2.0, "eval_participation": 10.5}\n'
                   '{"step": 1000, "loss": 1.5, "eval_participation": 12.0}\n'
                   '{"step": 1000, "readout": {"merged tokens": 0.12}}\n')
    job = {"cmd": f"python examples/merger_pretrain.py --out {log} --steps 4000", "cwd": str(tmp_path)}
    m = rd.job_metrics(job)["jsonl"]
    assert m["step"] == 1000 and m["planned_steps"] == 4000
    assert m["values"] == {"loss": 1.5, "eval_participation": 12.0}
    assert m["readout"] == {"merged tokens": 0.12}
    assert m["series_key"] == "eval_participation" and [v for _, v in m["series"]] == [10.5, 12.0]


def test_relative_jsonl_path_is_read_from_the_job_cwd(tmp_path):
    (tmp_path / "r.jsonl").write_text('{"step": 3, "loss": 1.0}\n')
    m = rd.jsonl_metrics({"cmd": "x --out r.jsonl", "cwd": str(tmp_path)})
    assert m["step"] == 3 and m["planned_steps"] is None


def test_cpu_sample_reports_use_between_samples():
    first, prev = rd.cpu_now(None)
    assert first["util"] is None and first["cores"] >= 1
    sum(i * i for i in range(200_000))  # a little work so the counters move
    second, _ = rd.cpu_now(prev)
    assert second["util"] is None or 0.0 <= second["util"] <= 100.0
    assert second["mem_total"] is None or second["mem_used"] <= second["mem_total"]
