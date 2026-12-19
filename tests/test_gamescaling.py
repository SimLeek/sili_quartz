"""GameScaling actor: prompt, action parsing and robonet execution (no GPU)."""

import os
import re
from pathlib import Path

import pytest

from sili_quartz.streaming.gamescaling import (
    KEY_VOCAB, MINECRAFT_KEYS, MINECRAFT_RULES, NOOP_TEXT, TO_ROBONET, RobonetExecutor,
    build_system_prompt, parse_action,
)

MODEL_DIR = Path(os.environ.get("GS_MODEL_DIR", os.path.expanduser("~/models/GameScaling-0.8B-work")))


def _card_doom_example() -> str | None:
    readme = MODEL_DIR / "README.md"
    if not readme.exists():
        return None
    text = readme.read_text()
    m = re.search(r"### Complete example: Doom Battle-1.*?```text\n(.*?)\n```", text, re.DOTALL)
    return m.group(1) if m else None


def test_system_prompt_matches_the_model_cards_doom_example_byte_for_byte():
    card = _card_doom_example()
    if card is None:
        pytest.skip(f"no model card at {MODEL_DIR}")
    rules = card.split("**Game Rules**\n", 1)[1].split("\n**Common Keys in", 1)[0]
    keys = [("W", "Move forward"), ("A", "Strafe left"), ("S", "Move backward"), ("D", "Strafe right"),
            ("LB", "Fire weapon"), ("Ctrl", "Fire weapon (keyboard alternative)"), ("Shift", "Run"),
            ("Space", "Open doors / use switches"), ("one", "Select weapon slot 1"),
            ("two", "Select weapon slot 2"), ("three", "Select weapon slot 3")]
    assert build_system_prompt("Doom Battle-1", rules, keys) == card


def test_minecraft_prompt_uses_only_training_key_names_and_states_no_goal():
    prompt = build_system_prompt("Minecraft", MINECRAFT_RULES, MINECRAFT_KEYS)
    assert all(k in KEY_VOCAB for k, _ in MINECRAFT_KEYS)
    assert "**Common Keys in Minecraft**" in prompt and prompt.count("Minecraft") >= 2
    for word in ("goal", "score", "task", "objective"):
        assert word not in MINECRAFT_RULES.lower()


def test_parses_the_model_cards_reply():
    a = parse_action("<think>\n\n</think>\n\n<|action_start|>-37 -3 0 ; LB S ; LB ; LB ; LB ; LB ; LB<|action_end|>")
    assert a.parsed and not a.truncated
    assert a.mouse == (-37, -3, 0)
    assert a.steps == [["LB", "S"], ["LB"], ["LB"], ["LB"], ["LB"], ["LB"]]


def test_unclosed_think_is_a_truncated_noop():
    a = parse_action("<think>I should look left and <|action_start|>1 2 3 ; W")
    assert a.truncated and not a.parsed and a.text == NOOP_TEXT


def test_reads_the_action_after_the_last_think_close_only():
    a = parse_action("<think>format: <|action_start|>9 9 0 ; Q ; ; ; ; ;<|action_end|></think>"
                     "<|action_start|>5 0 0 ; W ; W ; ; ; ;<|action_end|>")
    assert a.mouse == (5, 0, 0) and a.steps[0] == ["W"]


def test_unknown_keys_are_dropped_groups_capped_and_values_clipped():
    a = parse_action("<|action_start|>2000 -5000 9 ; W Foo A S D Space ; ;<|action_end|>")
    assert a.parsed and a.mouse == (1000, -1000, 5)
    assert a.steps[0] == ["W", "A", "S", "D"]  # at most 4
    assert a.dropped == ["Foo"]
    assert len(a.steps) == 6 and a.steps[2:] == [[], [], [], []]  # missing groups are empty


def test_bare_fallback_and_garbage():
    assert parse_action("3 4 0 ; W ; ; ; ; ;").parsed
    assert not parse_action("I like trees").parsed
    assert not parse_action("<|action_start|>a b c ; W<|action_end|>").parsed


def test_history_text_round_trips():
    a = parse_action("<|action_start|>-12 3 0 ; W Space ; W ; ; ; ; LB<|action_end|>")
    b = parse_action(a.text)
    assert (b.mouse, b.steps) == (a.mouse, a.steps)


def test_every_vocab_key_maps_to_robonet_except_the_ones_it_lacks():
    unmapped = {k for k in KEY_VOCAB if k not in TO_ROBONET and k not in ("LB", "RB", "MB")}
    assert unmapped == {"Alt", "Pause", "Caps"}


class _FakeClient:
    def __init__(self):
        self.calls = []

    def send_key(self, key, pressed):
        self.calls.append(("key", key, pressed))

    def send_mouse_button(self, button, pressed, at_current=False):
        assert at_current  # clicks land where the pointer is; nothing re-anchors it
        self.calls.append(("button", button, pressed))

    def send_mouse_move_rel(self, dx, dy):
        self.calls.append(("move", round(dx, 4), round(dy, 4)))

    def send_scroll(self, delta):
        self.calls.append(("scroll", delta))


def test_executor_presses_on_change_and_moves_the_mouse_relatively_over_six_steps():
    c = _FakeClient()
    ex = RobonetExecutor(c, step_s=0.0)
    ex.execute(parse_action("<|action_start|>60 -30 0 ; W ; W LB ; LB ; ; ; Ctrl<|action_end|>"))
    keys = [x for x in c.calls if x[0] != "move"]
    assert keys == [
        ("key", "w", True),
        ("button", "left", True),
        ("key", "w", False),
        ("button", "left", False),
        ("key", "ctrlleft", True),
    ]
    moves = [x for x in c.calls if x[0] == "move"]
    assert moves == [("move", 0.01, -0.005)] * 6  # by 60/1000/6 right and 30/1000/6 up, each step
    ex.release_all()
    assert c.calls[-1] == ("key", "ctrlleft", False)


def test_button_debounce_ignores_short_gaps_across_chunks_and_keeps_clicks():
    c = _FakeClient()
    ex = RobonetExecutor(c, step_s=0.0, button_release_steps=2)
    ex.execute(parse_action("<|action_start|>0 0 0 ; LB ; ; LB ; LB W ; ; LB<|action_end|>"))
    ex.execute(parse_action("<|action_start|>0 0 0 ; ; LB ; ; ; ; <|action_end|>"))  # the 1-step gaps span chunks
    buttons = [x for x in c.calls if x[0] == "button"]
    assert buttons == [("button", "left", True), ("button", "left", False)]  # one hold, released after 2 gap steps
    assert ex.filled == 4  # the four 1-step gaps
    assert ("key", "w", False) in c.calls  # keys are not debounced
    ex.execute(parse_action("<|action_start|>0 0 0 ; LB ; ; ; ; ; <|action_end|>"))  # a 1-step click still clicks
    assert [x for x in c.calls if x[0] == "button"][-2:] == [("button", "left", True), ("button", "left", False)]
    ex.execute(parse_action("<|action_start|>0 0 0 ; RB ; RB ; ; RB ; RB ; <|action_end|>"))
    ex.release_all()  # releases at once, debounce or not
    assert c.calls[-1] == ("button", "right", False) and not ex.held and not ex.absent


def test_button_debounce_off_releases_at_once():
    c = _FakeClient()
    ex = RobonetExecutor(c, step_s=0.0)
    ex.execute(parse_action("<|action_start|>0 0 0 ; LB ; ; LB ; ; ; <|action_end|>"))
    assert [x[2] for x in c.calls if x[0] == "button"] == [True, False, True, False] and ex.filled == 0


def test_action_vocab_covers_every_token_of_valid_actions():
    tok_dir = MODEL_DIR / "tokenizer.json"
    if not tok_dir.exists():
        pytest.skip(f"no tokenizer at {MODEL_DIR}")
    from transformers import AutoTokenizer

    from sili_quartz.streaming.gamescaling import action_vocab

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    vocab = set(action_vocab(tok))
    from sili_quartz.streaming.gamescaling import PREFILL_DIRECT

    # what follows the prefill, tokenized in context: a negative X merges with ">"
    for tail in (">-37 -3 0 ; W ; ; ; ; ;<|action_end|>", ">37 3 0 ; W ; ; ; ; ;<|action_end|>"):
        full = tok.encode(PREFILL_DIRECT + tail, add_special_tokens=False)
        head = tok.encode(PREFILL_DIRECT, add_special_tokens=False)
        assert full[: len(head)] == head, "the prefill must stay a token prefix"
        assert set(full[len(head):]) <= vocab, tail
    for text in ("-37 -3 0 ; LB S ; LB ; LB ; LB ; LB ; LB<|action_end|>",
                 "1000 -1000 5 ; W A S D ; Space Ctrl ; ; ; ; nine<|action_end|>",
                 "0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>"):
        assert set(tok.encode(text, add_special_tokens=False)) <= vocab, text


def test_action_prefix_state_accepts_valid_actions_and_rejects_the_logged_breakages():
    from sili_quartz.streaming.gamescaling import action_prefix_state

    for done in (">0 2 0 ;  ;  ;  ;  ;  ; <", ">-37 -3 0 ; LB S ; LB ; LB ; LB ; LB ; LB<",
                 ">1 16 0 ; W<", ">0 0 0 ; ; ; ; ; ; <|action_end|>"):
        assert action_prefix_state(done) == "done", done
        assert parse_action("<|action_start|" + done.split("<")[0] + "<|action_end|>").parsed, done
        for i in range(1, len(done)):
            assert action_prefix_state(done[:i]) is not None, done[:i]
    for bad in (">-1000 -1000 184 161", ">64; XMB", ">0 0 0 0 0 0 ; Alt", ">100;EJN7JW",
                "><", ">0<", ">1 0;   ; LB", ">0 0 0 ; ; ; ; ; ; ;", ">0 0 0 ; A B C D E",
                ">0 0 0 ; Lb<", ">0 0 0 ;     ", ">0 0 0 ; <|im_end|>", ">-.", ">.", ">8 - ", ">1. "):
        assert action_prefix_state(bad) is None, bad


class _CharTok:
    """Tokenizer stand-in: one token per string in a fixed list."""

    def __init__(self, strings):
        self.strings = strings

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.strings[i] for i in ids)


def test_grammar_sampling_always_parses_within_the_token_budget():
    import random

    from sili_quartz.streaming.gamescaling import ActionGrammar, action_prefix_state

    strings = [">", ">-", "0", "1", "16", "-", " ", "  ", " ;", ";", " ; ", "LB", "W", "A", "S", "Space",
               "X", "MB", "Lb", " <", "<", "<|action_end|>", "<|im_end|>", "1000", ".", "9"]
    g = ActionGrammar(_CharTok(strings), list(range(len(strings))), max_new_tokens=64)
    rng = random.Random(0)
    for _ in range(300):
        text, made = "", 0
        while action_prefix_state(text) != "done":
            ok = [i for i, a in enumerate(g.allowed(text, made)) if a]
            text += strings[rng.choice(ok)]
            made += 1
            assert made <= 64
        body = text[: text.index("<")]
        assert parse_action("<|action_start|" + body + "<|action_end|>").parsed, text


def test_grammar_masks_the_real_action_vocab_and_keeps_the_noop_reachable():
    if not (MODEL_DIR / "tokenizer.json").exists():
        pytest.skip(f"no tokenizer at {MODEL_DIR}")
    import random

    from transformers import AutoTokenizer

    from sili_quartz.streaming.gamescaling import ActionGrammar, action_prefix_state, action_vocab

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    vocab = action_vocab(tok)
    g = ActionGrammar(tok, vocab)
    rng = random.Random(1)
    for _ in range(200):
        text, made = "", 0
        while action_prefix_state(text) != "done":
            ok = [i for i, a in enumerate(g.allowed(text, made)) if a]
            text += g.strings[rng.choice(ok)]
            made += 1
            assert made <= 64, text
        assert parse_action("<|action_start|" + text[: text.index("<")] + "<|action_end|>").parsed, text
    # the untouched policy's commonest action, token by token, is never masked
    ids = tok.encode(">0 0 0 ;  ;  ;  ;  ;  ; <|action_end|>", add_special_tokens=False)
    text = ""
    for j, t in enumerate(ids):
        if action_prefix_state(text) == "done":
            break
        assert g.allowed(text, j)[vocab.index(t)], (text, tok.decode([t]))
        text += g.strings[vocab.index(t)]


def test_masked_log_probs_entropy_and_target_have_finite_gradients():
    torch = pytest.importorskip("torch")
    from sili_quartz.streaming.gamescaling import masked_log_probs

    logits = torch.randn(5, 7, requires_grad=True)
    allowed = torch.rand(5, 7) > 0.5
    allowed[:, 0] = True
    lp, plp = masked_log_probs(logits, allowed)
    loss = -plp.sum(-1).mean() + lp[:, 0].mean()
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.all(plp[~allowed] == 0)
    ref = torch.log_softmax(logits.detach().masked_fill(~allowed, float("-inf")), -1)
    assert torch.allclose(lp.detach()[allowed], ref[allowed], atol=1e-6)


def test_trainer_finds_the_sampled_thought_tokens_in_the_rerendered_window():
    """A turn logged with a short thought renders as <think>\\n thought close action
    through the chat template, and the trainer recovers exactly the sampled
    thought ids (both endings: the close fed by the actor, or the model's own
    </think>), with the action positions unchanged."""
    if not (MODEL_DIR / "tokenizer.json").exists():
        pytest.skip(f"no tokenizer at {MODEL_DIR}")
    import sys

    from transformers import AutoTokenizer

    from sili_quartz.rl.actor_objective import turn_positions
    from sili_quartz.streaming.gamescaling import THINK_AFTER_END, THINK_CLOSE, thought_vocab

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    from gamescaling_trainer import assistant_content, thought_positions

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    allowed = set(thought_vocab(tok))
    end = tok.convert_tokens_to_ids("</think>")
    raw = ">0 0 0 ; LB ; LB ; LB ; LB ; LB ; LB <|action_end|>"
    thoughts = [tok.encode(w, add_special_tokens=False) for w in ("chop", " the tree then go left", "mine stone")]
    thoughts[1] = thoughts[1] + [end]  # the model closed this one itself
    assert all(t in allowed for th in thoughts for t in th)
    rows = [{"parsed": True, "raw": raw, "thought": th,
             "think_text": tok.decode(th, skip_special_tokens=False) + (THINK_AFTER_END if th[-1] == end else THINK_CLOSE)}
            for th in thoughts]
    rows.insert(1, {"parsed": True, "raw": raw})  # a turn without a thought in between
    msgs = [{"role": "system", "content": "sys"}]
    for r in rows:
        msgs += [{"role": "user", "content": "frame"}, {"role": "assistant", "content": assistant_content(r)}]
    ids = tok(tok.apply_chat_template(msgs, tokenize=False), add_special_tokens=False)["input_ids"]
    turns = turn_positions(ids, tok, prefill="<|action_start|")
    assert len(turns) == len(rows)
    for t, r in zip(turns, rows):
        assert tok.decode([ids[q] for q in t["action"]]).startswith(">0 0 0 ; LB")
        pos = thought_positions(ids, t, r.get("thought") or [])
        if r.get("thought"):
            assert pos is not None and [ids[q] for q in pos] == r["thought"], tok.decode(ids[t["state"]:t["action"][0]])
        else:
            assert pos is None


def test_intero_text_and_mark():
    from sili_quartz.streaming.gamescaling import INTERO_MARK, intero_text

    t = intero_text([0.4213, 0.3, 1.0])
    assert t == "energy 0.42 0.30 1.00 (best 0.00, worst 3.00)"
    assert INTERO_MARK not in t


def test_auto_max_len_fits_free_memory_minus_reserve(monkeypatch):
    import types

    import torch

    from sili_quartz.streaming.gamescaling import auto_max_len

    cfg = types.SimpleNamespace(layer_types=["linear_attention"] * 18 + ["full_attention"] * 6,
                                num_key_value_heads=2, num_attention_heads=8, head_dim=256,
                                max_position_embeddings=262144)
    model = types.SimpleNamespace(config=types.SimpleNamespace(get_text_config=lambda: cfg),
                                  dtype=torch.float16, device="cuda:0")
    per_token = 6 * 2 * 2 * 256 * 2  # 12 KiB: 6 attention layers, K and V, fp16
    expand = 2 * 8 * 256 * 2  # 8 KiB: prefill's repeat_kv, one layer's K and V at 8 query heads
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (int(2.3 * 2**30), 6 * 2**30))
    n = auto_max_len(model, reserve_gib=1.5, copies=3)
    cost = 3 * per_token + expand
    assert n % 1024 == 0 and n * cost <= 0.8 * 2**30 < (n + 1024) * cost
    assert auto_max_len(model, reserve_gib=1.5, copies=3, cap=8192) == 8192
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (2**30, 6 * 2**30))  # less than the reserve
    assert auto_max_len(model, reserve_gib=1.5) == 2048


def test_full_window_leaves_room_for_the_next_turn():
    """After a trim to sink + window, the next turn's prefill plus the decoder's 512-token margin
    must still fit max_len (FastDecoder.load raises otherwise; the W1/W2/R2e crash, 2026-12-07)."""
    from sili_quartz.streaming.gamescaling import full_window

    for max_len in (8192, 39936):
        for sink in (900, 1500):
            for per_turn in (None, 300, 450, 600):
                w = full_window(max_len, sink, per_turn)
                n_next = per_turn or 600
                assert sink + w + n_next + 512 <= max_len
                assert w >= max_len - sink - 512 - 2 * n_next  # still uses nearly all of the buffer
