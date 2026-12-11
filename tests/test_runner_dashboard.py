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
