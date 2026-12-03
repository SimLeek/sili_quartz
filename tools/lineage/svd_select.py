"""Overall winner + SVD outliers over the evaluated nodes (standardized metrics).
usage: python svd_select.py [--min-healthy 0.8]  (outliers among nodes healthy in at least that share of windows)"""
import json, os, glob, statistics as st, sys
import numpy as np
E = os.path.expanduser("~/runs/eval")
def last(p):
    try: return json.loads(open(p).readlines()[-1])
    except Exception: return None
rows = {}
for p in sorted(glob.glob(f"{E}/*_scorecard.jsonl")):
    tag = os.path.basename(p)[:-len("_scorecard.jsonl")]
    if tag.startswith(("reinit", "scrambled", "tiny", "fake")): continue
    sc, rp = last(p), last(f"{E}/{tag}_repertoire.jsonl")
    if not sc or not rp or "coherence" not in rp or not sc.get("windows"): continue
    g, pw = sc["game"], sc["per_window"]
    rows[tag] = {"coherence": rp["coherence"], "healthy": sc["healthy_windows"] / sc["windows"],
                 "deviation": sc["median_deviation"], "probe_keys": rp["distinct_keys"], "probe_H": rp["key_entropy_bits"],
                 "lb": rp["lb_share"], "probe_mouse": rp["mouse_median"] or 0, "deaths_h": g["deaths_per_h"],
                 "mined_h": g["mined_per_h"], "picked_h": g["picked_per_h"], "metres_h": g["metres_per_h"],
                 "blocks": g["distinct_blocks"], "play_H": st.median(w["key_entropy"] for w in pw),
                 "noop": st.median(w.get("noop_share") or 0 for w in pw)}
MIN = float(sys.argv[sys.argv.index("--min-healthy") + 1]) if "--min-healthy" in sys.argv else 0.0
rows = {t: r for t, r in rows.items() if r["healthy"] >= MIN}
tags = list(rows); feats = list(rows[tags[0]])
X = np.array([[rows[t][f] for f in feats] for t in tags], float)
Z = (X - X.mean(0)) / (X.std(0) + 1e-9)
U, S, Vt = np.linalg.svd(Z, full_matrices=False)
var = S**2 / (S**2).sum()
print(f"{len(tags)} nodes, {len(feats)} metrics; variance explained", np.round(var[:4], 2).tolist())
for c in range(3):
    load = sorted(zip(feats, Vt[c]), key=lambda x: -abs(x[1]))[:4]
    sc = U[:, c] * S[c]; i = int(np.argmax(np.abs(sc)))
    print(f"PC{c+1}: top loadings {[(f, round(v, 2)) for f, v in load]} -> outlier {tags[i]} (score {sc[i]:+.2f})")
win = max(tags, key=lambda t: (rows[t]["healthy"] >= 0.8, rows[t]["coherence"], rows[t]["healthy"]))
print("overall winner (healthy >= 80% of windows, then coherence, then healthy share):", win)
print("\nnode".ljust(44), "coh   healthy dev   keys  mined/h picked/h m/h")
for t in sorted(tags, key=lambda t: -rows[t]["coherence"]):
    r = rows[t]; print(t.ljust(43), f"{r['coherence']:.3f} {r['healthy']:.2f}    {r['deviation']:.3f} {r['probe_keys']:4d}  {r['mined_h']:6.1f}  {r['picked_h']:6.1f}  {r['metres_h']:5.0f}")
