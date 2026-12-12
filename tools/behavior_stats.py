"""What the agent did in a session, from its own logs and frames (no model, CPU only).

    python tools/behavior_stats.py ~/runs/t_AQ [~/runs/t_N1 ...] [--window 600] [--json out.jsonl]

Per window of play (default 10 min) and per run:
- motor: decisions, share with no input at all, median mouse move (px per decision), share of big
  moves (> 50 px), distinct keys per decision, left clicks per decision
- screen: share of decisions on the inventory / a container (grey panel), on the death screen
  (red overlay), and playing; from the replay frame each decision saw
- movement: metres walked per 5 minutes (stats.jsonl)
- arousal: the trainer's signed energy gap on these frames, mean(energy - setpoint) (> 0 underactive /
  "groggy", < 0 overactive), and the screen's change between frames (raw copy error)
- deaths: cause, seconds from death to respawn, and how that time was spent (median mouse move,
  clicks per decision on the death screen)
- menu flashes: a menu (inventory: E; pause: Esc) opened and closed again between two frames that both
  show play, from the executed key presses (see menu_flashes; the replay frames come once per decision,
  ~0.4 s, so most flashes are seen in no frame), per minute and per window; also menus seen in exactly
  one frame between play frames, E presses per minute and the share of frames on the inventory; and the
  E / Esc presses grouped into bursts (within 1 s of each other) with their most common patterns

Frame classes: inventory = share of near-(198,198,198) pixels in the centre >= 0.08; death screen =
red / mean(green, blue) >= 1.7 over the hotbar strip (checked on N1, AQ and R2_n4 frames: inventory 0.147;
hotbar strip on the death screen 2.0-2.25, digging in dirt 1.1-1.35, play ~1.1). Deaths are runs of
death-screen frames (the game's chat can be off, or in another language: the agent reaches the
options), with the cause from chat when a death message came up to 60 s before the run. A run with
no chat message is reported apart, as unconfirmed: the red loading screen and red menu backgrounds
(resource-pack reload, options) pass the same test (AQ minute 63: 4 min in options -> resource packs).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import statistics as st
from pathlib import Path

import numpy as np
from PIL import Image

GAME_LOG = Path.home() / ".local/share/PrismLauncher/instances/1.20.1/minecraft/logs/latest.log"
DEATH_RE = re.compile(r"died|slain|drowned|fell|burned|blew up|killed|starved|suffocated|hit the ground|"
                      r"withered|went up in flames|walked into|was shot|was pricked|tried to swim")


def parse_action(text: str):
    """(dx, dy, scroll, set of keys, left clicks) from '<|action_start|>dx dy s ; k ; ... <|action_end|>'."""
    inner = text.replace("<|action_start|>", "").replace("<|action_end|>", "")
    parts = inner.split(";")
    try:
        dx, dy, sc = (int(v) for v in parts[0].split()[:3])
    except ValueError:
        return None
    groups = [g.split() for g in parts[1:]]
    keys = {k for g in groups for k in g}
    clicks = sum("LB" in g for g in groups)
    return dx, dy, sc, keys, clicks


STEP_S = 1.0 / 30.0
MENU_KEYS = {"E", "Esc"}


def step_groups(text: str) -> list[set[str]] | None:
    """The 6 key groups of an action text, or None if it does not parse."""
    inner = text.replace("<|action_start|>", "").replace("<|action_end|>", "")
    parts = inner.split(";")
    if len(parts) < 7:
        return None
    return [set(g.split()) for g in parts[1:7]]


def menu_pairs(groups: list[set[str]], held_prev: set[str]) -> list[tuple[int, int, str]]:
    """Menus opened and closed within these steps, starting with none open: [(open step, close step, kind)].
    A press edge (in a step, not in the one before) of E opens / closes the inventory, of Esc closes it,
    or opens / closes the pause menu when none is open."""
    out, state, opened, prev = [], None, 0, held_prev
    for j, g in enumerate(groups):
        for key in sorted((g - prev) & MENU_KEYS):
            if state is None:
                state, opened = ("inventory" if key == "E" else "pause"), j
            elif state == "inventory" or key == "Esc":
                out.append((opened, j, state))
                state = None
        prev = g
    return out


def menu_bursts(acts: list[dict], gap_s: float = 1.0, top: int = 8) -> dict:
    """E / Esc press edges grouped into bursts (each press within gap_s of the one before); the most common
    patterns of bursts with two or more presses, e.g. 'E E' (inventory opened and closed), 'Esc Esc' (pause)."""
    ev, prev = [], set()
    for a in acts:
        for j, g in enumerate((step_groups(a["text"]) if a.get("parsed", True) else None) or [set()] * 6):
            ev += [(a["t"] + j * STEP_S, k) for k in sorted((g - prev) & MENU_KEYS)]
            prev = g
    bursts, cur = [], []
    for t, k in ev:
        if cur and t - cur[-1][0] > gap_s:
            bursts.append(cur)
            cur = []
        cur.append((t, k))
    if cur:
        bursts.append(cur)
    multi = [[k for _, k in b] for b in bursts if len(b) >= 2]
    pats: dict[str, int] = {}
    for b in multi:
        key = " ".join(b) if len(b) <= 6 else " ".join(b[:6]) + f" ...({len(b)})"
        pats[key] = pats.get(key, 0) + 1
    minutes = (acts[-1]["t"] - acts[0]["t"]) / 60
    return {"menu_presses_per_min": round(len(ev) / max(minutes, 1e-9), 3),
            "bursts_2plus_per_min": round(len(multi) / max(minutes, 1e-9), 3),
            "same_key_share": round(sum(len(set(b)) == 1 for b in multi) / len(multi), 3) if multi else None,
            "top_bursts": sorted(pats.items(), key=lambda kv: -kv[1])[:top]}


def menu_flashes(acts: list[dict], cls: dict) -> tuple[dict, list[dict]]:
    """Menus opened and closed between two frames that both show play. With the pipelined executor, chunk n
    runs while frame n+1 is captured and decided, so its effect shows from frame n+2: a flash in chunk n is
    bounded by frames n+1 and n+2; one spanning chunks n and n+1, by frames n+1 and n+3. Local to those
    frames, so a press the game ignored (death screen, chat) cannot shift the open / closed state for the
    rest of the run. Also: menus seen in exactly one frame between play frames (open about one decision)."""
    by_n = {a["n"]: a for a in acts}
    groups = {a["n"]: (step_groups(a["text"]) if a.get("parsed", True) else None) or [set()] * 6 for a in acts}
    out = []
    for a in acts:
        n = a["n"]
        if n + 1 not in groups:
            continue
        held = groups[n - 1][-1] if n - 1 in groups else set()
        one = menu_pairs(groups[n], held)
        if cls.get(n + 1) == "play" and cls.get(n + 2) == "play":
            out += [{"n": n, "t": a["t"], "kind": k, "open_s": round((c - o) * STEP_S, 3), "chunks": 1} for o, c, k in one]
        if cls.get(n + 1) == "play" and cls.get(n + 3) == "play":
            gap = by_n[n + 1]["t"] - a["t"] - 5 * STEP_S  # the last step is held until the next chunk starts
            for o, c, k in menu_pairs(groups[n] + groups[n + 1], held):
                if o < 6 <= c:
                    out.append({"n": n, "t": a["t"], "kind": k, "open_s": round((c - o) * STEP_S + gap - STEP_S, 3),
                                "chunks": 2})
    ns = sorted(cls)
    one_frame = sum(1 for n in ns if cls.get(n) == "inventory" and cls.get(n - 1) == "play" and cls.get(n + 1) == "play")
    minutes = (acts[-1]["t"] - acts[0]["t"]) / 60
    edges = sum(len((g - p) & {"E"}) for n in sorted(groups) for p, g in
                zip([groups[n - 1][-1] if n - 1 in groups else set()] + groups[n][:-1], groups[n]))
    summary = {"flashes": len(out), "flashes_per_min": round(len(out) / max(minutes, 1e-9), 3),
               "inventory_flashes": sum(f["kind"] == "inventory" for f in out),
               "pause_flashes": sum(f["kind"] == "pause" for f in out),
               "median_flash_open_s": med([f["open_s"] for f in out]),
               "one_frame_inventory": one_frame, "E_presses_per_min": round(edges / max(minutes, 1e-9), 3),
               "inventory_frames": mean([float(cls.get(n) == "inventory") for n in ns if cls.get(n)]),
               "menu_frames": mean([float(cls.get(n) in ("inventory", "menu")) for n in ns if cls.get(n)])}
    return summary, out


def _in_world():
    """tools/probes/menu_share.py's HUD test (hearts and a bright hotbar drawn = in the world)."""
    import importlib.util

    path = Path(__file__).parent / "probes" / "menu_share.py"
    spec = importlib.util.spec_from_file_location("menu_share", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.in_world


in_world = _in_world()


def frame_class(path: Path) -> str | None:
    """"inventory" (its light grey panel), "death" (the red overlay), "menu" (any other screen that hides the
    HUD: pause, advancements, options, chat, ...), or "play" (the HUD is drawn). Until 2026-12-11 there was no
    "menu": the pause menu and every other screen without the grey panel counted as play."""
    try:
        im = np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    except OSError:
        return None
    h, w, _ = im.shape
    c = im[h // 6:5 * h // 6, w // 4:3 * w // 4]
    if (np.abs(c - 198).max(-1) < 12).mean() >= 0.08:
        return "inventory"
    if in_world(path):
        return "play"
    # the death screen's red overlay covers the hotbar strip too (red / green-blue 2.0-2.25 there)
    z = im[int(h * 0.91):int(h * 0.99), int(w * 0.36):int(w * 0.64)].astype(float)
    r, g, b = (float(z[..., i].mean()) for i in range(3))
    return "death" if r / ((g + b) / 2 + 1e-9) >= 1.7 else "menu"


def deaths_of(run: Path, t0: float, t1: float) -> list[tuple[float, str]]:
    log = run / "game_latest.log"
    src = log if log.exists() else GAME_LOG
    out = []
    for ln in open(src, errors="replace"):
        m = re.match(r"\[(\d+\w+\d+ [\d:.]+)\].*\[CHAT\] \S+ (.*)", ln)
        if m and DEATH_RE.search(m.group(2)):
            t = dt.datetime.strptime(m.group(1), "%d%b%Y %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
            if t0 <= t <= t1:
                out.append((t, m.group(2).strip()))
    return out


def med(v):
    return round(st.median(v), 4) if v else None


def mean(v):
    return round(sum(v) / len(v), 4) if v else None


def analyse(run: Path, window: float, stride: int) -> dict:
    acts = [json.loads(ln) for ln in open(run / "actor.jsonl")]
    acts = [a for a in acts if a.get("t") and a.get("text")]
    t0, t1 = acts[0]["t"], acts[-1]["t"]
    cls = {}
    for a in acts[::stride]:
        cls[a["n"]] = frame_class(run / "replay" / f"{a['n']:06d}.jpg")
    trainer = [json.loads(ln) for ln in open(run / "trainer.jsonl")] if (run / "trainer.jsonl").exists() else []
    trainer = [r for r in trainer if not r.get("warm")]
    stats = [json.loads(ln) for ln in open(run / "stats.jsonl")] if (run / "stats.jsonl").exists() else []
    deaths = deaths_of(run, t0, t1)

    windows = []
    k = 0
    while t0 + k * window < t1:
        a0, a1 = t0 + k * window, t0 + (k + 1) * window
        w = [a for a in acts if a0 <= a["t"] < a1]
        p = [x for x in (parse_action(a["text"]) for a in w) if x]
        c = [cls[a["n"]] for a in w if cls.get(a["n"])]
        mv = [abs(dx) + abs(dy) for dx, dy, *_ in p]
        # trainer rows cover decisions by their window end: decision_end
        tr = [r for r in trainer if w and w[0]["n"] <= (r.get("decision_end") or -1) <= w[-1]["n"]]
        sw = [s for s in stats if a0 <= s["t"] < a1]
        dist = None
        if len(sw) >= 2:
            dist = (sw[-1]["stats"]["distance_cm"] - sw[0]["stats"]["distance_cm"]) / 100 / ((sw[-1]["t"] - sw[0]["t"]) / 300)
        windows.append({
            "minute": round((a0 - t0) / 60), "decisions": len(w),
            "no_input": mean([float(m == 0 and sc == 0 and not keys) for m, (dx, dy, sc, keys, _) in zip(mv, p)]),
            "mouse_px": med(mv), "big_moves": mean([float(m > 50) for m in mv]),
            "keys": mean([len(keys) for *_, keys, _ in p]), "clicks": mean([cl for *_, cl in p]),
            "inventory": mean([float(x == "inventory") for x in c]), "death_screen": mean([float(x == "death") for x in c]),
            "m_per_5min": round(dist, 1) if dist is not None else None,
            "energy_gap": mean([r["energy_gap"] for r in tr if r.get("energy_gap") is not None]),
            "screen_change": med([r["tether_raw_copy_mse"][0] for r in tr if r.get("tether_raw_copy_mse")]),
            "flashes": None,
        })
        k += 1

    # every frame classified for the deaths: runs of death-screen frames (gaps up to 3 decisions joined)
    for a in acts:
        if a["n"] not in cls:
            cls[a["n"]] = frame_class(run / "replay" / f"{a['n']:06d}.jpg")
    runs, cur, gap = [], [], 0
    for a in acts:
        if cls.get(a["n"]) == "death":
            cur.append(a)
            gap = 0
        elif cur:
            gap += 1
            if gap > 3:
                runs.append(cur)
                cur, gap = [], 0
    if cur:
        runs.append(cur)
    runs = [r for r in runs if r[-1]["t"] - r[0]["t"] >= 1.0]  # a flash under a second is not the screen
    per_death = []
    for r in runs:
        ts, te = r[0]["t"], r[-1]["t"]
        chat = [(td, why) for td, why in deaths if ts - 60 <= td <= ts + 2]
        td, why = chat[-1] if chat else (ts, "unknown (no chat message)")
        pd = [x for x in (parse_action(a["text"]) for a in r) if x]
        per_death.append({"minute": round((td - t0) / 60, 1), "cause": why,
                          "to_respawn_s": round(te - td, 1), "death_screen_s": round(te - ts, 1),
                          "mouse_px_on_screen": med([abs(dx) + abs(dy) for dx, dy, *_ in pd]),
                          "clicks_on_screen": mean([cl for *_, cl in pd])})
    menus, flashes = menu_flashes(acts, cls)
    menus.update(menu_bursts(acts))
    for w in windows:
        w["flashes"] = sum(w["minute"] * 60 <= f["t"] - t0 < w["minute"] * 60 + window for f in flashes)
    confirmed = [d for d in per_death if not d["cause"].startswith("unknown")]
    resp = [d["to_respawn_s"] for d in confirmed]
    return {"run": run.name, "minutes": round((t1 - t0) / 60), "decisions": len(acts), "deaths": len(confirmed), "unconfirmed_red_screens": len(per_death) - len(confirmed),
            "chat_deaths": len(deaths),
            "median_to_respawn_s": med(resp), "windows": windows, "deaths_detail": per_death,
            "menus": menus}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--window", type=float, default=600.0, help="seconds per window")
    ap.add_argument("--stride", type=int, default=2, help="classify every Nth decision's frame (deaths: every frame)")
    ap.add_argument("--json", default=None, help="append one JSON line per run here")
    a = ap.parse_args()
    cols = ("minute", "decisions", "no_input", "mouse_px", "big_moves", "keys", "clicks", "inventory", "death_screen",
            "m_per_5min", "energy_gap", "screen_change", "flashes")
    for r in a.runs:
        res = analyse(Path(r).expanduser(), a.window, a.stride)
        print(f"\n== {res['run']}: {res['minutes']} min, {res['decisions']} decisions, {res['deaths']} deaths, "
              f"(chat: {res['chat_deaths']}; red screens without a death message: {res['unconfirmed_red_screens']}), "
              f"median death to respawn {res['median_to_respawn_s']} s")
        print("  ".join(f"{c:>12}" for c in cols))
        for w in res["windows"]:
            print("  ".join(f"{str(w[c]):>12}" for c in cols))
        print("  menus:", json.dumps(res["menus"]))
        for d in res["deaths_detail"]:
            print(f"  death at {d['minute']} min ({d['cause']}): respawn after {d['to_respawn_s']} s, "
                  f"{d['death_screen_s']} s on the death screen, mouse {d['mouse_px_on_screen']} px, "
                  f"clicks {d['clicks_on_screen']} per decision")
        if a.json:
            with open(Path(a.json).expanduser(), "a") as fh:
                fh.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
