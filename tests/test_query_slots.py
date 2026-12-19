"""Action-aware prediction: query slots (sili_quartz/streaming/query_slots.py) and the tether's slot mode."""

import torch
from torch import nn

from sili_quartz.streaming.query_slots import SLOT_TOKEN, QuerySlots, n_slots, pool_cells, runs_of

IMG, SLOT, D = 7, 9, 4


def test_pool_cells_averages_each_cell_in_raster_order():
    rows, cols = 3, 5
    x = torch.arange(rows * cols, dtype=torch.float32)[:, None].repeat(1, 2)  # value = raster index
    p = pool_cells(x, rows, cols, 2)
    assert p.shape == (2 * 3, 2) and n_slots((1, 2 * rows, 2 * cols), 2) == 6
    g = torch.arange(15.0).reshape(3, 5)
    want = [g[0:2, 0:2].mean(), g[0:2, 2:4].mean(), g[0:2, 4:5].mean(),
            g[2:3, 0:2].mean(), g[2:3, 2:4].mean(), g[2:3, 4:5].mean()]  # edge cells: what they have
    assert torch.allclose(p[:, 0], torch.stack(want))


class _Tok:
    def convert_tokens_to_ids(self, t):
        assert t == SLOT_TOKEN
        return SLOT


class _LM(nn.Module):
    def forward(self, input_ids=None, inputs_embeds=None):
        return inputs_embeds


class _MM(nn.Module):
    """Stands in for Qwen3_5Model: image tokens get the frame's patch vectors, then the language model."""

    def __init__(self):
        super().__init__()
        self.language_model = _LM()
        self.frames: list[torch.Tensor] = []  # patch vectors of the images in the next call

    def forward(self, input_ids=None, image_grid_thw=None):
        emb = torch.zeros(1, input_ids.shape[1], D)
        pos = (input_ids[0] == IMG).nonzero().flatten()
        if len(pos):
            emb[0, pos] = torch.cat(self.frames)
        return self.language_model(input_ids=None, inputs_embeds=emb)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _MM()
        self.config = type("C", (), {"image_token_id": IMG})()


def _frame(seed, rows=2, cols=4):
    return torch.randn(rows * cols, D, generator=torch.Generator().manual_seed(seed))


def test_slots_get_the_previous_frame_pooled_in_one_call_and_across_calls():
    m = _Model()
    q = QuerySlots(m, _Tok(), k=2)
    grid = (1, 4, 8)  # merged 2 x 4 -> 1 x 2 cells at k = 2
    assert q.text(grid) == SLOT_TOKEN * 2
    f0, f1 = _frame(0), _frame(1)
    # the trainer's window: frame 0, action, slots of frame 0, frame 1
    ids = torch.tensor([[1] + [IMG] * 8 + [2, 3] + [SLOT] * 2 + [IMG] * 8])
    m.model.frames = [f0, f1]
    out = m.model(input_ids=ids, image_grid_thw=torch.tensor([grid, grid]))
    assert torch.allclose(out[0, 11:13], pool_cells(f0, 2, 4, 2))
    # the actor's next streamed call: slots of frame 1 first, then frame 2 (source kept from the last call)
    f2 = _frame(2)
    m.model.frames = [f2]
    out = m.model(input_ids=torch.tensor([[3] + [SLOT] * 2 + [IMG] * 8]), image_grid_thw=torch.tensor([grid]))
    assert torch.allclose(out[0, 1:3], pool_cells(f1, 2, 4, 2))
    # a call without input_ids (the decoder's own steps) leaves embeddings alone
    e = torch.ones(1, 3, D)
    assert torch.equal(m.model.language_model(inputs_embeds=e), e)
    q.reset()
    m.model.frames = [f2]
    try:
        m.model(input_ids=torch.tensor([[SLOT] * 2 + [IMG] * 8]), image_grid_thw=torch.tensor([grid]))
        raise AssertionError("slots with no frame before them must raise")
    except ValueError:
        pass
    q.remove()


def test_tether_reads_the_slots_against_the_next_frame_pooled():
    from sili_quartz.rl.actor_objective import PerTokenTether

    grid = (1, 4, 8)
    f0, f1 = _frame(0), _frame(1)
    L = 1 + 8 + 2 + 2 + 8
    h0 = torch.zeros(1, L, D)
    h0[0, 1:9], h0[0, 13:21] = f0, f1
    h0[0, 11:13] = pool_cells(f0, 2, 4, 2)  # slots start as copy of frame 0
    perfect = h0.clone()
    perfect[0, 11:13] = pool_cells(f1, 2, 4, 2)  # the column at the slots = the next frame's cells
    tether = PerTokenTether(4, chunk=4, n_tethered=1, norm="none", weight="uniform", d_model=D)
    hs = [h0] + [perfect] * 4
    res = tether(hs, [(1, 9), (13, 21)], slots=[(11, 13)], grids=[grid, grid], pool=2)
    assert res["tether_tokens"] == 2 and res["tether_mse"] < 1e-6 and abs(res["tether_copy_mse"] - 1.0) < 1e-6
    copy = tether(hs[:1] + [h0] * 4, [(1, 9), (13, 21)], slots=[(11, 13)], grids=[grid, grid], pool=2)
    assert abs(copy["tether_mse"] - 1.0) < 1e-5  # reading the slot's own input = copy


def test_slots_in_the_user_turn_leave_action_and_state_positions_alone():
    from sili_quartz.rl.actor_objective import turn_positions

    class Tok:
        ids = {"<|im_start|>": 1, "<|im_end|>": 2}

        def convert_tokens_to_ids(self, t):
            return self.ids[t]

        def decode(self, ids):
            m = {1: "<|im_start|>", 2: "<|im_end|>", 3: "user", 4: "assistant", 5: "P", 6: "a", SLOT: "S", IMG: "I"}
            return "".join(m[i] for i in ids)

    seq = [1, 3, IMG, IMG, 2, 1, 4, 5, 6, 6, 2, 1, 3, SLOT, SLOT, IMG, IMG, 2, 1, 4, 5, 6, 2]
    turns = turn_positions(seq, Tok(), prefill="P")
    assert turns == [{"state": 4, "action": [8, 9]}, {"state": 17, "action": [21]}]
    assert runs_of(seq, SLOT) == [(13, 15)]
