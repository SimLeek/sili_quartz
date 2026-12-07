

def test_last_pause_time_reads_the_last_pause_line_of_the_game_log():
    import importlib.util
    import time
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tools" / "minecraft.py"
    spec = importlib.util.spec_from_file_location("mc_tools", path)
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    tail = ("[27Nov2026 22:10:00.001] [Server thread/INFO] [x]: Saving and pausing game...\n"
            "[27Nov2026 22:20:00.002] [Render thread/INFO] [y]: something else\n"
            "[27Nov2026 22:26:31.608] [Server thread/INFO] [x]: Saving and pausing game...\n"
            "[27Nov2026 22:26:31.609] [Server thread/INFO] [z]: Saving chunks for level\n")
    t = mc.last_pause_time(tail)
    assert t == time.mktime(time.strptime("27Nov2026 22:26:31", "%d%b%Y %H:%M:%S"))
    assert mc.last_pause_time("[27Nov2026 22:20:00.002] no pause here\n") is None


def test_world_template_copies_the_built_world_and_plays_a_fresh_copy(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tools" / "minecraft.py"
    spec = importlib.util.spec_from_file_location("mc_tools", path)
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    game = tmp_path / "game"
    src = game / "saves" / "Chamber"
    (src / "region").mkdir(parents=True)
    (src / "region" / "r.0.0.mca").write_text("blocks")
    (src / "session.lock").write_text("lock")
    monkeypatch.setattr(mc, "GAME", game)
    monkeypatch.setattr(mc, "WORLD_TEMPLATES", tmp_path / "tpl")
    monkeypatch.setattr(mc, "game_pids", lambda: [])
    assert mc.use_world_template("Chamber") == "Chamber (agent copy)"
    copy = game / "saves" / "Chamber (agent copy)"
    assert (copy / "region" / "r.0.0.mca").read_text() == "blocks" and not (copy / "session.lock").exists()
    # the agent's changes go to the copy; the next session starts from the template again
    (copy / "region" / "r.0.0.mca").write_text("dug")
    (src / "region" / "r.0.0.mca").write_text("rebuilt later")
    mc.use_world_template("Chamber")
    assert (copy / "region" / "r.0.0.mca").read_text() == "blocks"
    assert mc.WORLD == "Chamber (agent copy)"
