"""A mouse twitch is written as the model's own X/Y tokens (gamescaling.mouse_force_token), so the learner
credits it like a key twitch's token."""

import math
import random

import torch

from sili_quartz.streaming.gamescaling import action_prefix_state, mouse_force_token

# a small vocabulary with the awkward cases: the action-opening '>' merged with a minus, multi-digit tokens
VOCAB = [">", ">-", " ", "  ", "0", "1", "2", "5", "-", "00", "10", "25", " ;", ";", " W", " Space", "<"]


def _decode(targets, seed):
    """Sample like the actor: grammar-masked random logits (the model's preference), the twitch forcing
    a token wherever it applies. Returns the text."""
    rng = random.Random(seed)
    g = ""
    for _ in range(40):
        logits = torch.tensor([rng.gauss(0, 1) if action_prefix_state(g + s) is not None else -math.inf for s in VOCAB])
        f = mouse_force_token(g, targets, VOCAB, logits)
        i = f if f is not None else int(logits.argmax())
        g += VOCAB[i]
        if action_prefix_state(g) == "done" or g.count(";") >= 2:
            break
    return g


def test_x_twitch_writes_the_value_whatever_the_model_prefers():
    for seed in range(30):
        g = _decode({0: "100"}, seed)
        head = g[1:].split(";")[0].split()
        assert head[0] == "100", g


def test_negative_x_uses_the_merged_minus_and_y_alone_leaves_x_free():
    xs = set()
    for seed in range(30):
        g = _decode({0: "-25"}, seed)
        assert g[1:].split(";")[0].split()[0] == "-25", g
        g = _decode({1: "-100"}, seed)
        head = g[1:].split(";")[0].split()
        assert head[1] == "-100", g
        xs.add(head[0])
    assert len(xs) > 1  # X stays the model's own choice when only Y twitches


def test_no_target_forces_nothing_and_keys_are_never_touched():
    logits = torch.zeros(len(VOCAB))
    assert mouse_force_token("", {}, VOCAB, logits) is None
    assert mouse_force_token(">0 0 0 ;", {0: "100"}, VOCAB, logits) is None  # past the mouse fields


def test_both_fields_twitched_parse_as_numbers():
    g = _decode({0: "100", 1: "-25"}, 3)
    x, y = g[1:].split(";")[0].split()[:2]
    assert (float(x), float(y)) == (100.0, -25.0)
