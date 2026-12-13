# Twitching from frustration and from LC tonic mode: what the literature gives (2026-12-13)

**Question (user).** Trap-gated twitching (drive rising when the agent is stuck) resembles mammalian
behaviour under thwarting. Which phenomena match, and what do they say about the trigger and time course?
Fear trembling does not match (user). "Blocked" in the strict sense (an action's expected effect not
happening) needs action-based prediction (AQ), so it is left for later.

| finding | source | used as |
|---|---|---|
| Displacement activities: short out-of-context acts under motivational conflict, frustration of consummatory acts, or physical thwarting | Tinbergen & Kortlandt (1940); [Nature 1967 letter](https://www.nature.com/articles/2141259a0.pdf) | a twitch is an out-of-context act, triggered by thwarting |
| Extinction bursts sit at extinction onset: 21 of 106 applications burst in the first minute, 0 of 106 over a whole session (Katz & Lattal 2020); Skinner's (1938) rats pressed 6-17 times per minute in the first 1-3 min | [Fisher, Greer, Shahan & Norris 2022 review](https://pmc.ncbi.nlm.nih.gov/articles/PMC9868065) | a burst starts at frustration onset; time constant 60 s |
| Repeated extinction: modelled responding 120 -> 51.2 -> 33.3 -> 20.2 -> 17.1 over sessions (ratios ~0.4-0.65) | same review | each further burst in an episode 0.6 x the previous |
| Bursts are unreliable: 24% of 113 data sets (12% with alternative procedures, 36% extinction alone) | [Lerman & Iwata 1995](https://pubmed.ncbi.nlm.nih.gov/16795857/) | a modest effect; do not over-drive |
| Extinction raises variability modestly: rare sequences become more frequent, common ones stay common | [Neuringer, Kornell & Olufs 2001](https://www.apa.org/monitor/jan01/sw) | twitches add variability on top of the policy |
| The frustration effect appears only once reward is expected (absent early in acquisition) and needs to follow the omission closely | Amsel & Ward (1965); [Amsel](https://en.wikipedia.org/wiki/Abram_Amsel) | gate only once the critic predicts (explained variance > 0.5); react at once |
| LC tonic mode (elevated, irregular 2-6 Hz) when utility wanes; drives disengagement and exploration; tonic LC stimulation causes disengagement from a foraging patch | [Aston-Jones & Cohen 2005](https://pages.ucsd.edu/~jpineda/COGS260/monoamines/LC-NE%20review.pdf); Kane et al. (2017) | the LC arm: drive scaled by 1 - engagement |

No source gave a within-session time constant or a number for how quickly displacement acts habituate; the
60 s time constant is "bursts sit in the first minute", and the reset after 3 time constants (180 s) of
no frustration (spontaneous recovery) is our choice, stated as such.

**Arms (one piece each, against PG1 and PG1_gate):**

- `PG1_frustrate`: the learner writes frustration (the critic predicts, explained variance > 0.5, and a
  10-step average of its advantage is below -0.69, 3 noise standard deviations of that average) to
  `RUN/drive.json`; the actor turns each onset into a burst (`sili_quartz/rl/twitch.FrustrationBursts`):
  twitch drive 10/min x amplitude x exp(-t / 60 s), amplitude 0.6^k for the k-th burst of an episode.
- `PG1_lc`: twitch drive scaled by (E0 - engagement) / E0, engagement from the self-predictor's learning
  progress over 10 and 100 learner steps (Aston-Jones & Cohen's equation, `controllers.engagement`).

Every burst is logged once (`burst_start`: id, start, index in its episode, amplitude, trigger) and every
twitch is attributed to the burst that drove it (`twitch_burst`), so a burst's effect can be traced.
