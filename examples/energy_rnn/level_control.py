"""The layer level (ScanSite.level: a multiplier on all of a site's setpoints, one per model) moved by
the task's loss, so the layer mean needs no reference and no fixed default. It is kept in log space
(it has to stay > 0: activity is read relative to it) and can start near 0 (e.g. 1e-4), where energy
shuts every ordinary activity off and only the task loss can pull it up. No upper bound.

Two controllers, both on each model's own training loss, averaged over windows of `window` steps:

- jitter: a finite-difference (SPSA) estimate of d loss / d log level. Windows come in pairs, the
  level at exp(theta + s sigma) then exp(theta - s sigma), s = +-1 drawn per pair (so a loss that falls
  over time biases neither way on average); theta -= lr * s (L+ - L-) / (2 sigma E), E the running
  loss (scale free). Has a direction; flat where the loss does not depend on the level.
- frustration: theta += lr * tanh((L - E) / E), E the running expectation of the window loss: above
  expectation raises the level, below lowers it (the RNN's analog of track A's frustration, with the
  loss's running average as the critic). Has no direction of its own; zero drift while L ~ E.

E: an exponential average of window losses over `expect_windows` windows. Neither controller reads
energy's own forcing or reward (energy is never tied to its own performance).
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


class LevelController:
    def __init__(self, site, m: int, mode: str, start: float, window: int = 50, sigma: float = 0.5,
                 lr: float = 0.2, expect_windows: float = 20.0, seed: int = 0, device="cpu"):
        assert mode in ("fixed", "jitter", "frustration"), mode
        assert start > 0, "the level is read in log space: start near 0 (e.g. 1e-4), not at 0"
        self.site, self.mode, self.window, self.sigma, self.lr = site, mode, window, sigma, lr
        self.alpha = 1.0 / expect_windows
        self.theta = torch.full((m,), math.log(start), device=device)
        self.g = torch.Generator(device="cpu").manual_seed(55_000 + seed)
        self.sign = torch.ones(m, device=device)
        self.phase = 0  # jitter: 0 = the + window of a pair, 1 = the - window
        self.l_plus = None
        self.E: Tensor | None = None
        self.acc = torch.zeros(m, device=device)
        self.n = 0
        if mode == "jitter":
            self._draw()
        self._apply()

    def _draw(self) -> None:
        self.sign = (torch.randint(0, 2, self.sign.shape, generator=self.g) * 2 - 1).float().to(self.theta.device)

    def _apply(self) -> None:
        th = self.theta
        if self.mode == "jitter":
            th = th + (1 if self.phase == 0 else -1) * self.sign * self.sigma
        self.site.level = th.exp()

    @torch.no_grad()
    def step(self, loss_m: Tensor) -> None:
        """One training step's per-model loss (M,)."""
        if self.mode == "fixed":
            return
        self.acc += loss_m.detach().float()
        self.n += 1
        if self.n < self.window:
            return
        L = self.acc / self.n
        self.acc.zero_()
        self.n = 0
        if self.E is None:
            self.E = L.clone()
        scale = self.E.clamp_min(1e-8)
        if self.mode == "frustration":
            self.theta += self.lr * torch.tanh((L - self.E) / scale)
        elif self.phase == 0:
            self.l_plus = L
            self.phase = 1
        else:
            grad = self.sign * (self.l_plus - L) / (2 * self.sigma * scale)
            self.theta -= self.lr * grad.clamp(-10, 10)
            self.phase = 0
            self._draw()
        self.E = self.E + self.alpha * (L - self.E)
        self._apply()

    def center(self) -> None:
        """Testing: the level at theta, without the jitter (resume() puts the training level back)."""
        self.site.level = self.theta.exp()

    def resume(self) -> None:
        self._apply()

    def stats(self) -> dict:
        lv = self.theta.exp().cpu()
        q = torch.quantile(lv.log10(), torch.tensor([0.1, 0.5, 0.9]))
        return {"level_log10_q10_med_q90": [round(float(v), 3) for v in q],
                "level": [round(float(v), 6) for v in lv]}
