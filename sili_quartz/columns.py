"""Columns: next-input prediction read from averages of a model's own neurons.

A column at one token is the average of a chunk of consecutive layers' outputs there (across depth), each
group of `group` contiguous neurons averaged again into one value (across width). Each value is trained to
predict one value of the next input at the token's own place. A layer is never read alone, and there is no
prediction head: the predicting neurons are the model's own. Why several neurons per value, why the target
must be the raw next input, why a loss weight must not read the target: bend_proofs/column_input_prediction.
Users: sili_quartz/vision/column_encoder.py. The language-model version (PerTokenTether,
sili_quartz/rl/actor_objective.py) came first and keeps its own copy.

Does this make a separate world model unnecessary? What the columns learn to represent (e.g. orientation,
motion) sits in the same neurons that later layers, an action output, or an RL method read, and their
prediction error is there for a learner to use. Measured so far (docs/results/2026-12-21-column-encoder.md,
UCF101 at 64 x 64, a small Qwen3.5 vision tower):
- random init: a linear readout of the merged tokens predicts the action class 13.0-16.5% of the time,
  against 11.5% for pixels and 10.7% for the untrained tower (zero init: 7-10.6%);
- every block-0 MLP neuron is active (768 of 768), and 0.5-9.8% of them are orientation selective
  (OSI > 0.3).

Not measured: whether a policy reading these tokens still gains from a separate world model. The test is the
same RL run, on top of the column-trained encoder, with and without one.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn


def column(outs: Sequence[Tensor], group: int, members: Sequence[Tensor] = (), per_neuron: bool = False) -> Tensor:
    """One column at every token. outs: the depth members, each (tokens, width), averaged; then each `group`
    contiguous neurons averaged into one value, (tokens, width / group). members: more members of the depth
    average, already one entry per value, (tokens, width / group) each (e.g. the input itself, which is then
    on each of the value's neurons). per_neuron: skip the average over the group, (tokens, width / group,
    group): each neuron's depth average (with the members); its mean over the last axis is the column."""
    avg = torch.stack(list(outs)).mean(0)
    col = avg.reshape(avg.shape[0], -1, group)
    if members:
        col = (col * len(outs) + sum(m[..., None] for m in members)) / (len(outs) + len(members))
    return col if per_neuron else col.mean(-1)


class DepthColumns:
    """Columns over a stack of layers. Forward hooks keep each layer's output (the first element of a tuple
    output) on every forward; calling the object afterwards returns one column per chunk of `chunk`
    consecutive layers and releases the kept outputs, so each forward is read at most once."""

    def __init__(self, layers: Sequence[nn.Module], chunk: int, group: int):
        assert len(layers) % chunk == 0, (len(layers), chunk)
        self.chunk, self.group = chunk, group
        self._outs: list[Tensor | None] = [None] * len(layers)
        self._handles = [layer.register_forward_hook(self._keep(i)) for i, layer in enumerate(layers)]

    def _keep(self, i: int):
        def hook(_module, _args, out):
            self._outs[i] = out[0] if isinstance(out, tuple) else out
        return hook

    def __call__(self, members: Sequence[Tensor] = (), per_neuron: bool = False) -> list[Tensor]:
        """The last forward's columns, chunk by chunk, each with `members` added (see column)."""
        assert all(o is not None for o in self._outs), "call once after each forward of the model"
        outs, self._outs = self._outs, [None] * len(self._outs)
        return [column(outs[c:c + self.chunk], self.group, members, per_neuron)
                for c in range(0, len(outs), self.chunk)]

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
