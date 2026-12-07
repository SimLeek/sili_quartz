# Menu share per run (2026-12-06)

The user noticed live that the agent finds Minecraft's menus more interesting than the game,
which is correct by its own objective: a new menu gives big, cheap, learnable screen changes.
Some menu play may be wanted (curiosity about a new screen). The question is whether it
habituates, so the reading is the trend, not the level.

**Measure** (`tools/probes/menu_share.py`, CPU, every 2nd replay frame): a frame is in the world when
the HUD is drawn at full brightness, i.e. red heart pixels in the health row and a bright hotbar
region. Every menu dims or hides the HUD. Checked against frames by eye: the hotbar alone is
fooled by menu buttons in the same place (mods list, Open to LAN, credits); the crosshair shows
faintly behind the dimmed pause menu. Together the two cues disagree on 2 of 3607 frames of B1c_n2.

## Raw results

Timeline: menu share in 20 equal parts of the run, 0 = none, 10 = all.

| run | menu share | first fifth → last fifth | entries / 1k frames | longest stay (frames) | timeline |
|---|---|---|---|---|---|
| B1 | 0.55 | 0.86 → 0.00 | 3.9 | 4019 | 5 10 10 10 10 10 10 10 10 10 10 4 1 0 0 0 0 0 0 0 |
| B1a | 0.70 | 0.50 → 1.00 | 4.2 | 1081 | 2 9 5 4 10 10 10 10 10 10 8 0 0 0 2 10 10 10 10 10 |
| B1b | 0.50 | 0.22 → 0.93 | 27.1 | 463 | 1 0 5 3 7 3 5 2 0 2 2 9 8 3 7 8 10 10 10 7 |
| B1c | 0.59 | 0.60 → 0.36 | 25.6 | 490 | 4 7 6 7 5 7 6 5 6 5 6 9 9 6 8 7 3 5 4 2 |
| B1c_n2 | 0.60 | 0.53 → 0.94 | 14.6 | 1698 | 5 6 5 5 6 10 6 0 6 9 7 9 4 4 1 0 8 10 10 10 |
| B2 | 0.72 | 0.58 → 0.87 | 17.1 | 585 | 5 7 6 5 8 10 9 5 5 7 6 6 5 10 6 10 9 8 9 9 |
| B3 | 0.57 | 0.53 → 0.56 | 13.5 | 566 | 6 4 4 8 6 1 4 7 9 10 9 2 6 4 5 6 9 2 2 10 |
| B3v | 0.59 | 0.57 → 0.53 | 23.8 | 722 | 8 9 2 4 5 3 5 7 7 6 10 8 4 3 7 10 2 3 10 7 |
| B3v48 | 0.44 | 0.33 → 0.43 | 32.1 | 338 | 6 3 3 1 2 4 6 7 5 7 6 7 5 2 2 5 4 3 6 4 |
| R1 | 0.49 | 0.46 → 0.47 | 25.8 | 374 | 4 3 6 5 2 5 7 8 10 7 6 5 5 1 5 1 5 2 2 10 |
| R2 | 0.56 | 0.57 → 0.68 | 20.5 | 568 | 0 7 7 8 7 7 7 6 10 7 6 0 4 6 0 0 1 6 10 10 |
| R3 | 0.59 | 0.61 → 0.59 | 16.0 | 652 | 7 9 6 2 2 8 10 5 7 9 3 6 6 3 4 8 10 1 6 7 |
| R4 | 0.50 | 0.61 → 0.13 | 32.6 | 428 | 4 6 6 8 6 4 4 3 7 6 8 7 5 4 9 8 0 1 1 2 |
| R5 | 0.53 | 0.65 → 0.58 | 27.5 | 279 | 7 7 5 7 5 5 5 5 1 4 5 3 4 8 8 3 6 4 7 6 |
| B4 | 0.63 | 0.57 → 0.51 | 28.2 | 541 | 3 7 9 4 8 9 7 9 8 5 6 7 10 7 5 4 4 7 2 7 |

Data: [data/2026-12-06-menu-share.jsonl](data/2026-12-06-menu-share.jsonl).

## Observations (one run each; no verdict yet)

- Every run spends 0.44-0.72 of its frames in menus.
- No run shows a steady fall over two hours. B1c, R4 and B1 end lower than they start; B1a, B1b,
  B1c_n2 and B2 end higher; the rest are flat. B1c and B1c_n2 share all settings and go opposite
  ways (0.36 against 0.94), so a single run's trend is within the noise.
- None of these runs has action-aware prediction (10b). Until it lands, an opened menu is
  unpredictable from the frame alone, so it keeps paying surprise. The user expects menus to
  become boring once prediction can see the action; the comparison is this table before and
  after 10b.
