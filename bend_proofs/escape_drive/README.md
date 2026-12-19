# A stuck agent needs a tonic drive floor; decaying frustration can leave it stuck forever

Question (user, 2026-12-14): the AI should be able to escape even a trap it has forgotten how to leave.
In the chat-trap batch, agents sat on Minecraft's death screen for an hour (leaving it needs Tab then Space,
or aim and a click). The frustration-gated twitches had stopped: frustration starts a burst only while
the critic is surprised by a bad outcome, and once it expects the stuck state, no burst comes.

**Setting.** A trap is a state some finite action sequence leaves. The policy no longer produces it;
twitches remain. A twitch column charges by its drive each period and fires at a fixed threshold
(`sili_quartz/rl/twitch.py`: energy fires at 2, then restarts from 0). So how many twitches come is set
by the total charge the drive delivers.

**Laws (`LAWS.bend`, `bend PROOF.bend --check-only`: both check, under a second; false variants
(the floor firing once more than it does; the geometric sum without its d^n term) fail).**

1. **`geo_sum`**: e S(n) + d^n = (d+e)^n for every n, where S(n) = sum over t < n of d^t (d+e)^(n-1-t).
   - *Decaying drive (necessity).* A drive that keeps the fraction r = d/(d+e) of itself each period
     delivers in total less than 1/(1 - r) times its first period's, however long the agent stays stuck.
     Bounded charge gives boundedly many twitches. If none of those few produces the escape, the agent
     stays stuck forever, and that has positive probability.
   - *Constant hazard (sufficiency).* Staying with weight q and escaping with weight a each period, the
     still-stuck mass q^n and the escaped mass a S(n) make up the whole (q+a)^n: the stuck share
     (q/(q+a))^n goes to 0.
2. **`floor_fires_forever`**: a column with a constant drive fires once every 2 periods, for every n.
   Under a floor the twitches never stop, so with a per-twitch chance p > 0 of escaping, the chance of
   still being stuck after k twitches is (1 - p)^k, which goes to 0.

**The numbers in the actor (71 twitch columns, 10 twitches a minute at drive 1, TRAP_B_n2's log).**
Each column charges 2 x 10 / (60 x 71) = 0.0047 per second at drive 1.

| drive | charge per column | twitches |
|---|---|---|
| one frustration burst (level decays as e^(-t/60 s)) | at most 0.0047 x 60 = 0.28 | |
| a whole frustration episode (bursts 1, 0.6, 0.36, ...: sum 2.5) | at most 0.70, against the 2 it takes to fire | each column at most once, and only if it was nearly charged |
| tonic floor (lc_scale 0.43 while nothing is learned) | 0.0020 per second, without end | one per column every ~16 min, about 4.3 a minute in all, forever |

This matches the batch: the frustration arms twitched 2-23 times in two hours, almost all in the first
minutes after a burst, and none once the death screen was expected.

**What follows.** Frustration (phasic bursts) is right for a new block: it reacts at once and fades.
It cannot get the agent out of a lasting trap, so it needs the tonic floor with it (`--tonic`, with
`--twitch-mouse` so twitches can aim). The floor guarantees escape eventually; how fast is a rate, set by
the twitch rate or by tonic drive rising with time disengaged, and measured by the stuck-escape probe
(`--sim-death-screen`, checkpoints that ended stuck on the death screen).

**What these laws assume.** That some finite sequence of twitches leaves the trap, each with a chance of
escaping that does not shrink toward 0 (the death screen: Tab twitched then Space, which the policy
already presses; or mouse twitches walking the cursor onto Respawn). Twitches are not independent of the
policy, and the laws do not say how long escape takes: only that a floor makes the stuck chance go to 0,
and that a decaying drive cannot.
