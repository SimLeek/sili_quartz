"""GameScaling-0.8B as an actor: system prompt, action parsing, policy, and
execution through robonet. Follows the GameScaling-0.8B-S3 model card
(Apache 2.0, THUSI-Lab): sections 2 (prompt), 4 (messages), 5 (actions).

One call = one 200 ms decision: the current frame plus up to 5 past
(frame, action) turns in, an action chunk out:

    <|action_start|>X Y Z ; g1 ; g2 ; g3 ; g4 ; g5 ; g6<|action_end|>

X, Y: mouse movement over the chunk in thousandths of the screen (X>0 right,
Y>0 down), Z: scroll notches; g1..g6: keys held in each 33 ms step.
"""

from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field

# -- system prompt (model card section 2; template text byte-for-byte from its example) --

_OPENING = (
    "You are a gaming expert, and you are currently playing {GAME_NAME}. You are proficient in keyboard "
    "and mouse operations. You understand game mechanics and combat pacing, can quickly extract key "
    "information from the current screen, and can think and make precise decisions at critical moments. "
    "Based on the current screen, plan the next 200ms of actions, consisting of 6 steps spaced 33ms apart. "
    "Each step lasts 33ms, until the next step begins. If the current situation continues the previous "
    "strategy, output the action directly. Think only when the situation changes significantly, the "
    "previous analysis is no longer valid, or a new objective appears."
)
_TAIL = """**Output Format**
**Action only (usual)**
<think></think><|action_start|>X Y Z ; k1 k2 k3 ; k4 k5 ; k6 ; k7 ; k8 ; k9 k10<|action_end|>
**Thinking + action (when necessary)**
<think>reasoning</think><|action_start|>X Y Z ; k1 k2 k3 ; k4 k5 ; k6 ; k7 ; k8 ; k9 k10<|action_end|>
**Explanation**
1. **Mouse Movement**: First, specify the relative displacement X, Y (X>0 means move right, Y>0 means move down) and scroll amount Z (Z>0 means scroll up).
2. **Key Sequence**: Then list 6 groups of keys; within each group, keys are separated by spaces, and groups are separated by semicolons.
- Each group can contain up to 4 keys.
- If a group has no keys, leave it empty but keep the `;`.
3. Only output a plain string that conforms to the above format — no line breaks and no quotation marks.
**Key Naming Rules**
- Number keys `0-9`: use lowercase English words, e.g., `zero` for `0`, `one` for `1`, ... `nine` for `9`.
- Function keys `F1-F12`: use capitalized English words, e.g., `One` represents `F1`, `Two` represents `F2`, and so on.
- Mouse buttons: use `LB`, `RB`, `MB` for the left, right, and middle mouse button.
- Letters: use the uppercase letter, e.g., `A`, `D`, `W`, `S`.
- Arrow keys: use `Up`, `Down`, `Left`, `Right`.
- Modifier/special keys: `Shift`, `Ctrl`, `Alt`, `Tab`, `Caps`, `Esc`, `Space`, `Enter`, `Back` (backspace), `Delete`, `Insert`, `Home`, `End`, `Pause`."""
MOUSE_AIM_LINE = "- Mouse X Y -> aim / rotate the camera (X>0 right, Y>0 down)"


def build_system_prompt(game: str, rules: str, key_bindings: list[tuple[str, str]], mouse_aim: bool = True) -> str:
    keys = [f"- {k} -> {v}" for k, v in key_bindings] + ([MOUSE_AIM_LINE] if mouse_aim else [])
    return "\n".join([
        _OPENING.replace("{GAME_NAME}", game),
        "**Game Rules**",
        rules,
        f"**Common Keys in {game}**",
        *keys,
        _TAIL,
    ])


# Track A is reward-free: the rules say what is on screen and how the game
# works, and give no goal or score.
MINECRAFT_RULES = """You are playing Minecraft (Java Edition 1.20.1, survival mode) in a single-player world.

## What you see on screen
- First-person view; the crosshair at screen centre marks the block or creature you would hit or use.
- The hotbar along the bottom shows nine item slots, with health (hearts) and hunger (drumsticks) above it.
- A minimap is in the top-left corner; a box at the top names the block under the crosshair.
- Tutorial hints may appear in the top-right corner.

## Rules
- Holding the attack button on a block breaks it after a moment and drops it as an item; walk over items to pick them up.
- Health falls from falls, drowning, lava, hunger and hostile creatures, which mostly appear at night and in the dark. At zero health you die and respawn.
- Items are crafted from other items in the inventory's crafting grid or at a crafting table.
- If you see a "You Died!" screen, move the mouse onto the Respawn button and click it with LB. Then you can play again.
- On a menu screen the mouse moves an arrow. Move the arrow onto a button and click LB to press it."""

MINECRAFT_KEYS = [
    ("W", "Move forward"), ("A", "Strafe left"), ("S", "Move backward"), ("D", "Strafe right"),
    ("Space", "Jump; swim up"), ("Ctrl", "Sprint"), ("Shift", "Sneak"),
    ("LB", "Attack / break the block under the crosshair"),
    ("RB", "Use the held item / place a block / interact"),
    ("E", "Open or close the inventory"), ("Q", "Drop the held item"),
    ("one", "Select hotbar slot 1"), ("two", "Select hotbar slot 2"), ("three", "Select hotbar slot 3"),
    ("four", "Select hotbar slot 4"), ("five", "Select hotbar slot 5"), ("six", "Select hotbar slot 6"),
    ("seven", "Select hotbar slot 7"), ("eight", "Select hotbar slot 8"), ("nine", "Select hotbar slot 9"),
]

# -- actions (model card section 5) ---------------------------------------------------

_NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
_FKEYS = ["One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]
KEY_VOCAB = frozenset(
    [chr(c) for c in range(ord("A"), ord("Z") + 1)] + _NUMBERS + _FKEYS + ["LB", "RB", "MB"]
    + ["Up", "Down", "Left", "Right"]
    + ["Shift", "Ctrl", "Alt", "Tab", "Caps", "Esc", "Space", "Enter", "Back", "Delete", "Insert",
       "Home", "End", "Pause", "Equal", "Minus", "Period", "Slash", "Quote"]
)
assert len(KEY_VOCAB) == 74
MOUSE_BUTTONS = {"LB": "left", "RB": "right", "MB": "middle"}
# Training token -> robonet (pyautogui) key name. Alt, Pause and Caps have no robonet key.
TO_ROBONET = {
    **{chr(c): chr(c).lower() for c in range(ord("A"), ord("Z") + 1)},
    **{n: str(i) for i, n in enumerate(_NUMBERS)},
    **{f: f"f{i + 1}" for i, f in enumerate(_FKEYS)},
    "Up": "up", "Down": "down", "Left": "left", "Right": "right",
    "Shift": "shiftleft", "Ctrl": "ctrlleft", "Tab": "tab", "Esc": "esc", "Space": "space",
    "Enter": "enter", "Back": "backspace", "Delete": "delete", "Insert": "insert", "Home": "home",
    "End": "end", "Equal": "=", "Minus": "-", "Period": ".", "Slash": "/", "Quote": "'",
}
NOOP_TEXT = "<|action_start|>0 0 0 ; ; ; ; ; ; <|action_end|>"
STEPS = 6
_BLOCK_RE = re.compile(r"<\|action_start\|>(.*?)<\|action_end\|>", re.DOTALL)
_BARE_RE = re.compile(r"^\s*[-+]?\d+(?:\.\d+)?\s+[-+]?\d+(?:\.\d+)?\s+[-+]?\d+(?:\.\d+)?\s*;.*$", re.DOTALL)


@dataclass
class Action:
    mouse: tuple[float, float, float] = (0.0, 0.0, 0.0)
    steps: list[list[str]] = field(default_factory=lambda: [[] for _ in range(STEPS)])
    parsed: bool = False
    truncated: bool = False
    dropped: list[str] = field(default_factory=list)
    text: str = NOOP_TEXT  # what goes into the history (a no-op if unparsed)


def parse_action(response: str) -> Action:
    """Read the action after the last </think>; an unclosed <think> is a cut-off
    generation (no-op, truncated). Falls back to a bare `X Y Z ; ...`."""
    tail = response
    if "</think>" in response:
        tail = response.rsplit("</think>", 1)[1]
    elif "<think>" in response:
        return Action(truncated=True)
    m = _BLOCK_RE.search(tail)
    body = m.group(1) if m else (tail.split("<|action_end|>")[0] if _BARE_RE.match(tail.replace("<|action_start|>", "")) else None)
    if body is None:
        return Action()
    body = body.replace("<|action_start|>", "")
    parts = body.split(";")
    nums = parts[0].split()
    if len(nums) != 3:
        return Action()
    try:
        x, y, z = (float(v) for v in nums)
    except ValueError:
        return Action()
    x, y, z = max(-1000.0, min(1000.0, x)), max(-1000.0, min(1000.0, y)), max(-5.0, min(5.0, z))
    steps, dropped = [], []
    for group in (parts[1:] + [""] * STEPS)[:STEPS]:
        keys = []
        for k in group.split():
            (keys if k in KEY_VOCAB else dropped).append(k)
        steps.append(keys[:4])
    text = (f"<|action_start|>{x:g} {y:g} {z:g} ; " + " ; ".join(" ".join(s) for s in steps)
            + "<|action_end|>")
    return Action((x, y, z), steps, True, False, dropped, text)


def action_vocab(tokenizer, samples: int = 4000, seed: int = 0) -> list[int]:
    """Token ids that valid action text uses, from tokenizing many random
    valid actions (numbers, key groups, single and double spaces) plus the end
    tag and end of turn. Decoding restricted to these is sampling from the
    model's distribution conditioned on staying in the action format."""
    import random

    rng = random.Random(seed)
    keys = sorted(KEY_VOCAB)
    ids: set[int] = set()
    for i in range(samples):
        x, y = rng.randint(-1000, 1000), rng.randint(-1000, 1000)
        z = rng.choice([0, 0, 0, rng.randint(-5, 5)])
        groups = [" ".join(rng.sample(keys, rng.randint(0, 4))) for _ in range(STEPS)]
        sep = rng.choice([" ; ", " ;  ", ";", " ;"])
        text = f"{x} {y} {z}{sep}" + sep.join(groups) + ACTION_END
        ids.update(tokenizer.encode(text, add_special_tokens=False))
    for t in (ACTION_END, "<|im_end|>", ">", ">-"):  # ">" / ">-" finish the prefilled tag
        ids.update(tokenizer.encode(t, add_special_tokens=False))
    if tokenizer.eos_token_id is not None:
        ids.add(tokenizer.eos_token_id)
    return sorted(ids)


_NUM_PARTIAL = re.compile(r"[-+]?(?:\d{1,4}(?:\.\d{0,2})?)?")  # no dead ends: a digit before any "."
_NUM_FULL = re.compile(r"[-+]?\d{1,4}(?:\.\d{1,2})?")
_KEY_PREFIXES = frozenset(k[:i] for k in KEY_VOCAB for i in range(1, len(k) + 1))


def action_prefix_state(s: str) -> str | None:
    """s: decoded text after the '<|action_start|' prefill. None if no valid
    action starts with s, 'done' if s is a complete action (it ends in the
    start of the end tag), else 'open'. Valid: '>' X Y Z ';' then up to STEPS
    ';'-separated groups of at most 4 known keys, closed by '<'."""
    if not s:
        return "open"
    if s[0] != ">" or "    " in s:  # runs of 4+ spaces only spend the token budget
        return None
    r = s[1:]
    head, semi, rest = r.partition(";")
    if any(c not in "0123456789-+. " for c in head):
        return None
    nums = head.split()
    closed = nums if head.endswith(" ") else nums[:-1]  # numbers already ended by a space
    if len(nums) > 3 or not all(_NUM_PARTIAL.fullmatch(n) for n in nums) or \
            not all(_NUM_FULL.fullmatch(n) for n in closed):
        return None
    if not semi:
        return "open"
    if len(nums) != 3 or not all(_NUM_FULL.fullmatch(n) for n in nums):
        return None
    body, lt, tag = rest.partition("<")
    if body.count(";") > STEPS - 1:
        return None
    for group in body.split(";"):
        if any(not (c.isalnum() or c == " ") for c in group):
            return None
        words = group.split()
        if len(words) > 4:
            return None
        closed = words if group.endswith(" ") or not words else words[:-1]
        if any(w not in KEY_VOCAB for w in closed) or (words and words[-1] not in _KEY_PREFIXES):
            return None
    # a word still being typed when the group closes must be a whole key
    for group in body.split(";")[:-1] + ([body.split(";")[-1]] if lt else []):
        if group.split() and group.split()[-1] not in KEY_VOCAB:
            return None
    if not lt:
        return "open"
    return "done" if ACTION_END.startswith("<" + tag) else None


def mouse_force_token(gtext: str, targets: dict[int, str], strings: list[str], logits) -> int | None:
    """A mouse twitch written as the model's own tokens: the allowed token (finite logit) that moves the
    action text toward the mouse field values in `targets` ({0: "100"} for X, {1: "-100"} for Y), the
    model's most likely one among those that fit; None outside a targeted field or if none fits.
    gtext: the vocab strings sampled so far (after the '<|action_start|' prefill)."""
    import math

    def best(fits) -> int | None:
        cand = [i for i, s in enumerate(strings) if math.isfinite(float(logits[i])) and fits(s)]
        return max(cand, key=lambda i: float(logits[i])) if cand else None

    if gtext == "":  # the '>' that opens the action, possibly merged with X's sign (">-")
        if 0 not in targets:
            return None
        return best(lambda s: s.startswith(">") and len(s) > 0 and targets[0].startswith(s[1:]))
    head = gtext[1:]
    if ";" in head:
        return None
    nums = head.split()
    new = head == "" or head.endswith(" ")
    idx = len(nums) if new else len(nums) - 1
    partial = "" if new else nums[-1]
    if idx not in targets:
        return None
    t = targets[idx]
    if partial == t:  # the value is written: close the number (a space), nothing more
        return best(lambda s: s != "" and s.strip() == "")
    def extends(s: str) -> bool:  # more characters of the value: leading spaces only before it starts,
        body = s.strip(" ")       # none inside or after (the closing space is its own step above)
        return (body != "" and " " not in body and s.endswith(body) and (new or s.startswith(body))
                and t.startswith(partial + body))

    return best(extends)


class ActionGrammar:
    """Masks the action vocabulary so every sampled completion parses: a
    token is allowed if the text stays a prefix of a valid action. Sampling
    under the mask is the model's distribution conditioned on the format;
    the trainer applies the same mask, so PPO's ratio and the entropy are
    over the same distribution the actor sampled from."""

    def __init__(self, tokenizer, vocab: list[int], max_new_tokens: int = 64):
        self.strings = [tokenizer.decode([t], skip_special_tokens=False) for t in vocab]
        self.end_ok = [s.lstrip(" ").startswith("<") and ACTION_END.startswith(s.lstrip(" ")) for s in self.strings]
        self.max_new_tokens = max_new_tokens
        self._cache: dict[tuple[str, bool], list[bool]] = {}

    def allowed(self, text: str, made: int) -> list[bool]:
        """Allowed vocab positions after `text` (decoded so far, `made` tokens)."""
        last = made >= self.max_new_tokens - 1  # one token left: it must close the action
        key = (text, last)
        if key not in self._cache:
            ok = []
            for s, end in zip(self.strings, self.end_ok):
                st = action_prefix_state(text + s)
                ok.append(st == "done" if last else (st is not None and (st != "done" or end)))
            if not any(ok):  # cannot happen for a valid prefix; never mask everything
                ok = [True] * len(ok)
            if len(self._cache) > 50_000:
                self._cache.clear()
            self._cache[key] = ok
        return self._cache[key]

    def mask(self, text: str, made: int, device=None):
        import torch

        return torch.tensor(self.allowed(text, made), dtype=torch.bool, device=device)


MASKED_LOGIT = -1e4  # finite: a -inf fill gives exp(lp) * lp = 0 * -inf = NaN in backward


def masked_log_probs(logits, allowed=None):
    """(log p, p log p) over the last dim, restricted to `allowed` (bool, same
    shape) when given. Masked entries get log p = MASKED_LOGIT-ish and
    p log p = 0, both with finite gradients; the distribution over allowed
    tokens matches a -inf mask exactly in fp32."""
    import torch

    if allowed is not None:
        logits = logits.masked_fill(~allowed, MASKED_LOGIT)
    lp = torch.log_softmax(logits, -1)
    plp = lp.exp() * lp
    if allowed is not None:
        plp = torch.where(allowed, plp, torch.zeros_like(plp))
    return lp, plp


# -- policy (model card section 4) --------------------------------------------------------

USER_TEXT = "current game screen"
# interoception: a placeholder after each frame, replaced per decision by the energy reading
# (intero_text, e.g. "energy 0.42 0.31 ... best 0.00"); last in the turn, as it updates every turn
INTERO_MARK = "\u27e6energy\u27e7"


INTERO_WORST = 3.0  # farthest an energy can be from its setpoint (1.0): shut-off at -2, forced firing at +2


def intero_text(distances: list[float]) -> str:
    """The energy reading as text: each layer group's mean distance from the setpoint, then the
    two ends of the scale: every neuron at its setpoint (best) and as far as energy goes (worst)."""
    return "energy " + " ".join(f"{v:.2f}" for v in distances) + f" (best 0.00, worst {INTERO_WORST:.2f})"
# The chat template renders a past turn without reasoning as
# "<think>\n\n</think>\n\n" + action, so prefilling the fixed action tag
# matches training and saves generating it -- but only up to its last
# character: the tokenizer merges the tag's ">" with a negative X ("">-"",
# one token), so a prefill ending in ">" makes moving left impossible.
PREFILL_DIRECT = "<think>\n\n</think>\n\n<|action_start|"
PREFILL_REASONING = "<think>"
# Short thoughts (think_tokens > 0): the turn is prefilled "<think>" (the template trims the
# newline), "\n" is fed, up to think_tokens words are sampled (thought_vocab), then the close and
# the action tag are fed: THINK_CLOSE, or THINK_AFTER_END if the model closed the thought itself.
THINK_OPEN = "\n"
THINK_CLOSE = "\n</think>\n\n<|action_start|"
THINK_AFTER_END = "\n\n<|action_start|"


def thought_vocab(tokenizer) -> list[int]:
    """Token ids a short thought may use: words of ASCII letters with an optional
    leading space, plus </think> (so the length is the model's choice, up to the
    budget). No digits, punctuation or newlines: those merge with neighbours
    when the template's text is tokenized again, and the trainer must see
    exactly the tokens the actor sampled."""
    pat = re.compile(r"^ ?[A-Za-z]+$")
    ids = [i for i in range(len(tokenizer)) if pat.match(tokenizer.decode([i]))]
    return ids + [tokenizer.convert_tokens_to_ids("</think>")]
ACTION_END = "<|action_end|>"


class GameScalingPolicy:
    """Multi-turn: system; (user frame, assistant action) x history; user frame;
    assistant prefill. Past turns keep only the action. Needs a
    Qwen3_5ForConditionalGeneration and its processor (the checkpoint's own
    chat template).

    Every call re-reads the last history_len turns (the model card's setup).
    There is no chunked session cache: rebuilding a cache part-way through
    play would put PPO's log-probs across a rebuilt cache. StreamingPolicy
    carries the state across decisions instead.
    """

    def __init__(self, model, processor, system_prompt: str, history_len: int = 5,
                 reasoning: bool = False, temperature: float = 1.0, max_new_tokens: int | None = None,
                 generator=None, fast_decode: bool = False, max_len: int = 16384,
                 think_tokens: int = 0):
        self.model, self.processor, self.system = model, processor, system_prompt
        self.history_len = history_len
        self.turns: list = []  # (frame, assistant content) for the current session
        self.think_tokens = think_tokens
        self.prefill = PREFILL_REASONING if (reasoning or think_tokens) else PREFILL_DIRECT
        self.temperature = temperature
        self.logit_post = None  # callable(logits) -> logits before sampling, e.g. output energy
        self.twitch = None  # sili_quartz.rl.twitch.Twitch: output energy as twitches (fired / exhausted keys)
        self.mouse_targets: dict[int, str] = {}  # mouse twitches to write this decision: {0: X, 1: Y} values
        self.grammar = None  # ActionGrammar: sample only completions that parse
        self.max_new_tokens = max_new_tokens or (2048 if reasoning else 64)
        self.generator = generator
        self.tok = processor.tokenizer
        self.decoder = None
        if fast_decode:
            from sili_quartz.utils.fast_decode import GraphDecoder

            self.vocab = action_vocab(self.tok)
            ids = list(self.vocab)  # the decoder's head: the action vocabulary first, then thought words
            if think_tokens:
                import torch

                have = set(ids)
                self.thought_ids = thought_vocab(self.tok)
                ids += [t for t in self.thought_ids if t not in have]
                where = {t: i for i, t in enumerate(ids)}
                self.think_idx = torch.tensor([where[t] for t in self.thought_ids], device=model.device)
                self.think_end_id = self.tok.convert_tokens_to_ids("</think>")
                self.open_ids = self.tok.encode(THINK_OPEN, add_special_tokens=False)
                self.close_ids = self.tok.encode(THINK_CLOSE, add_special_tokens=False)
                self.after_end_ids = self.tok.encode(THINK_AFTER_END, add_special_tokens=False)
            self.dvocab = ids
            self.decoder = GraphDecoder(model, max_len=max_len, vocab_ids=ids)
        self._reset_session()
        self.last_seconds: float | None = None
        self.last_prompt_tokens: int | None = None
        self.last_new_tokens: int | None = None
        self.last_reused: bool = False
        self.sampled_logp: list[float] = []  # per sampled token, the last decision
        self.sampled_tokens: list[int] = []
        self.thought_tokens: list[int] = []  # the last decision's sampled thought tokens and log-probs
        self.thought_logp: list[float] = []
        self.think_text: str | None = None  # everything fed after "<think>\n" up to "<|action_start|"

    @property
    def history(self):
        return self.turns[-self.history_len:] if self.history_len else []

    def reset(self) -> None:
        self.turns.clear()
        self._reset_session()

    def _reset_session(self) -> None:
        self.cache = None
        self.cache_text = ""  # the conversation text the cache holds
        self.cache_ids: list[int] = []
        self.grids: list = []  # image_grid_thw rows of the images in the cache
        self.mm_types: list[int] = []

    def messages(self, frame, turns=None) -> list[dict]:
        turns = self.history if turns is None else turns
        msgs = [{"role": "system", "content": [{"type": "text", "text": self.system}]}]
        extra = [{"type": "text", "text": INTERO_MARK}] if getattr(self, "intero", False) else []
        for past_frame, content in turns:
            msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                     {"type": "image", "image": past_frame}] + extra})
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": content}]})
        msgs.append({"role": "user", "content": [{"type": "text", "text": USER_TEXT},
                                                 {"type": "image", "image": frame}] + extra})
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": self.prefill}]})
        return msgs

    def _render(self, msgs) -> str:
        return self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                                  continue_final_message=True)

    def _positions(self, ids: list[int]):
        """M-RoPE positions (3, 1, L) for the whole conversation, and its delta."""
        import torch

        dev = self.model.device
        return self.model.model.get_rope_index(
            torch.tensor([ids], device=dev),
            mm_token_type_ids=torch.tensor([self.mm_types], device=dev),
            image_grid_thw=torch.cat(self.grids).to(dev),
        )

    def _prefill(self, frame) -> tuple:
        """Feed the model whatever the cache lacks. Returns the last logits."""
        import torch

        self._reset_session()
        full_text = self._render(self.messages(frame, self.history))
        frames = [f for f, _ in self.history] + [frame]
        suffix_text = full_text
        inputs = self.processor(text=[suffix_text], images=frames, return_tensors="pt").to(self.model.device)
        new_ids = inputs["input_ids"][0].tolist()
        start = len(self.cache_ids)
        self.cache_ids += new_ids
        self.mm_types += inputs["mm_token_type_ids"][0].tolist()
        self.grids.append(inputs["image_grid_thw"].cpu())
        positions, self.rope_delta = self._positions(self.cache_ids)
        out = self.model(
            input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
            image_grid_thw=inputs["image_grid_thw"], mm_token_type_ids=inputs["mm_token_type_ids"],
            position_ids=positions[:, :, start:], past_key_values=self.cache, use_cache=True,
            logits_to_keep=1,  # only the last position is sampled from
        )
        self.cache = out.past_key_values
        self.cache_text = full_text
        self.last_reused, self.last_new_tokens = False, len(new_ids)
        self.last_prompt_tokens = len(self.cache_ids)
        return out.logits[:, -1]

    def _sample(self, logits, gtext: str = "", made: int = 0) -> int:
        """Sample an index into logits; records its log-probability (at the
        sampling temperature) in self.sampled_logp for PPO's ratio. With a
        grammar, logits outside the action format are masked first (gtext:
        the vocab strings sampled so far, made: how many)."""
        import torch

        if self.logit_post is not None:
            logits = self.logit_post(logits)
        if self.grammar is not None:
            logits = logits.masked_fill(~self.grammar.mask(gtext, made, logits.device), float("-inf"))
        forced = None
        if self.twitch is not None:  # exhausted keys masked; a fired key taken where the grammar allows it
            logits, forced = self.twitch.adjust(logits)
        if self.mouse_targets and self.grammar is not None:  # a mouse twitch, written as the model's tokens
            m_ = mouse_force_token(gtext, self.mouse_targets, self.grammar.strings, logits)
            forced = m_ if m_ is not None else forced
        if self.temperature > 0:
            logp = (logits.float() / self.temperature).log_softmax(-1)
            idx = int(torch.multinomial(logp.exp(), 1, generator=self.generator)) if forced is None else forced
        else:
            logp = logits.float().log_softmax(-1)
            idx = int(logits.argmax(-1)) if forced is None else forced
        # a twitched token keeps the model's own log-probability: the learner credits it as the agent's
        self.sampled_logp.append(float(logp[idx]))
        if self.twitch is not None:
            self.twitch.took(idx)
        return idx

    def _decode_fast(self, logits) -> str:
        """As _decode, on the CUDA-graph decoder, sampling inside the action
        vocabulary, and stopping at the '<' that starts the end tag (the rest
        of the tag reaches the cache with the next prefill)."""
        dec = self.decoder
        dec.load(self.cache, len(self.cache_ids), int(self.rope_delta.flatten()[0]))
        vocab = self.vocab
        logits = logits[0, dec.vocab_ids][:len(vocab)]
        made: list[int] = []
        self.sampled_logp, self.sampled_tokens = [], made
        text = ""
        gtext = ""
        for _ in range(self.max_new_tokens):
            i = self._sample(logits, gtext, len(made))
            token = vocab[i]
            made.append(token)
            text = self.tok.decode(made, skip_special_tokens=False)
            if self.grammar is not None:
                gtext += self.grammar.strings[i]
            if token == self.tok.eos_token_id or ACTION_END in text or (
                    text.count(";") >= STEPS and "<" in text.rsplit(";", 1)[-1]) or (
                    self.grammar is not None and action_prefix_state(gtext) == "done"):
                break
            self.cache_ids.append(token)
            self.mm_types.append(0)
            logits = dec.step(token)[0][:len(vocab)]
        dec.store(self.cache)
        # the final token is not in the cache: keep the text the cache holds
        held = self.tok.decode(made[:-1], skip_special_tokens=False)
        if ACTION_END not in text and ";" in text:
            text = text[: text.rfind("<")] + ACTION_END if "<" in text.rsplit(";", 1)[-1] else text
        self.cache_text += held
        return text

    def _decode(self, logits) -> str:
        """Sample until the action's end tag (or the token budget)."""
        import torch

        if self.decoder is not None:
            return self._decode_fast(logits)
        dev = self.model.device
        made: list[int] = []
        text = ""
        for _ in range(self.max_new_tokens):
            if self.temperature > 0:
                probs = (logits.float() / self.temperature).softmax(-1)
                token = int(torch.multinomial(probs, 1, generator=self.generator))
            else:
                token = int(logits.argmax(-1))
            made.append(token)
            self.cache_ids.append(token)
            self.mm_types.append(0)
            text = self.tok.decode(made, skip_special_tokens=False)
            if ACTION_END in text or token == self.tok.eos_token_id:
                break
            pos = torch.full((3, 1, 1), len(self.cache_ids) - 1, device=dev) + self.rope_delta.to(dev)
            out = self.model(input_ids=torch.tensor([[token]], device=dev), position_ids=pos,
                             past_key_values=self.cache, use_cache=True)
            self.cache, logits = out.past_key_values, out.logits[:, -1]
        self.cache_text += text
        return text

    def act(self, frame) -> tuple[Action, str]:
        """frame: a PIL image. Returns (action, raw completion)."""
        import torch

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self._prefill(frame)
            if self.model.device.type == "cuda":
                torch.cuda.synchronize(self.model.device)
            t1 = time.perf_counter()
            n_before = len(self.cache_ids)
            completion = self._decode(logits)
        self.last_prefill_s, self.last_decode_s = t1 - t0, time.perf_counter() - t1
        self.last_generated = len(self.cache_ids) - n_before + 1
        action = parse_action(self.prefill + completion)
        # Past turns render as "<think>\n\n</think>\n\n" + content: keep what was
        # generated (so the cache still matches) when it parsed, else a no-op.
        if action.parsed and completion.rstrip().endswith(ACTION_END):
            content = self.prefill.split("</think>\n\n", 1)[-1] + completion
        else:
            content = NOOP_TEXT
        self.turns.append((frame, content))
        self.turns = self.turns[-self.history_len:]
        self.last_seconds = time.perf_counter() - t0
        return action, completion


def auto_max_len(model, reserve_gib: float = 1.5, copies: int = 3, cap: int | None = None) -> int:
    """KV length that fits the model's GPU now: (free memory - reserve) / (bytes per token of window).

    Call after the model is loaded. Per token of window: the KV of the full-attention layers, held
    about `copies` times (the HF cache, the decoder's buffers, the trim's temporary copy), plus the
    prefill's grouped-query expansion (SDPA's repeat_kv copies one layer's K and V out to every query
    head while it runs; at a 37888-token window that 146 MiB transient ran the actor out of memory on
    the 2060, 2026-12-11). The reserve covers what grows later and does not scale with the window
    (the game's memory, CUDA graphs, other prefill activations). Rounded down to 1024; capped at the
    model's max positions (or `cap`)."""
    import torch

    cfg = model.config.get_text_config()
    n_attn = sum(1 for t in cfg.layer_types if t != "linear_attention")
    nbytes = torch.finfo(model.dtype).bits // 8
    per_token = n_attn * 2 * cfg.num_key_value_heads * cfg.head_dim * nbytes
    n_q = getattr(cfg, "num_attention_heads", cfg.num_key_value_heads)
    expand = 2 * n_q * cfg.head_dim * nbytes if n_q > cfg.num_key_value_heads else 0  # one layer at a time
    free, _ = torch.cuda.mem_get_info(model.device)
    n = int((free - reserve_gib * 2**30) // (copies * per_token + expand)) // 1024 * 1024
    top = min(cap or cfg.max_position_embeddings, cfg.max_position_embeddings)
    return max(2048, min(n, top))


class StreamingPolicy(GameScalingPolicy):
    """Constant cost per decision, for unbounded play: only the new frame turn
    is run through the model, and decoding is the CUDA-graph decoder.

    Qwen3.5 is mostly recurrent: the 18 linear-attention layers carry the
    whole past in fixed-size state. The 6 full-attention layers keep a
    sliding window of KV: the system prompt (an attention sink) plus the
    last kv_window tokens (about history_len turns); older KV is dropped
    after each decision. Positions keep counting up, so nothing is
    renumbered: each turn's M-RoPE positions are computed on the turn alone
    and shifted (M-RoPE is shift-equivariant). Each turn's text is the
    template's per-turn piece, so no conversation is ever re-rendered.
    """

    MARKER = "\x00CONTENT\x00"

    def __init__(self, model, processor, system_prompt: str, kv_window: int | None = None,
                 history_len: int = 5, temperature: float = 1.0, generator=None, max_len: int = 8192,
                 max_new_tokens: int | None = None, keep_transcript: bool = False, think_tokens: int = 0,
                 kv_turns: int | None = None, intero: bool = False, query_pool: int = 0):
        self.intero = intero  # put the energy reading (intero_text) after each frame; set before rendering
        self.intero_text = intero_text([1.0] * 8)
        super().__init__(model, processor, system_prompt, history_len=history_len, temperature=temperature,
                         max_new_tokens=max_new_tokens, generator=generator,
                         fast_decode=True, max_len=max_len, think_tokens=think_tokens)
        from PIL import Image

        dummy = Image.new("RGB", (64, 64))
        self.first_text = self._render(self.messages(dummy, []))
        two = self._render(self.messages(dummy, [(dummy, self.MARKER)]))
        self.turn_text = two.split(self.MARKER, 1)[1]  # after a past action: end of turn ... new prefill
        system_part = self.first_text.split("<|im_start|>user", 1)[0]
        self.sink = len(self.tok(system_part, add_special_tokens=False).input_ids)
        self.kv_window = kv_window
        self.kv_turns = kv_turns  # attention window in turns (default history_len), if kv_window is not given
        self.per_turn: int | None = None  # tokens one turn adds (measured on the first)
        self.keep_transcript = keep_transcript  # for checks: every text fed, and the frames
        # action-aware prediction (streaming/query_slots.py): after each action, one slot per
        # query_pool x query_pool cell of the previous frame, at the start of the next user turn
        self.query_pool = query_pool
        self.query = None
        if query_pool:
            from sili_quartz.streaming.query_slots import QuerySlots

            self.query = QuerySlots(model, self.tok, query_pool)
        self.last_grid = None
        self.reset()

    def reset(self) -> None:
        if getattr(self, "query", None) is not None:
            self.query.reset()
        self.turns = []
        self.cache = None
        self.kv_len = 0
        self.next_pos = 0
        self.owed = ""  # text of the last action that is not in the cache yet
        self.transcript: list[str] = []
        self.frames: list = []

    def _attention_layers(self):
        return [i for i, t in enumerate(self.decoder.types) if t != "linear_attention"]

    def window_tokens(self) -> int:
        """The attention KV kept after each decision, besides the sink (tokens).

        kv_window (tokens) or kv_turns (turns) override it; otherwise the window
        fills the decoder's KV buffer (full_window), so the memory the GPU
        already holds for it is used instead of clipping early.
        """
        if self.kv_window is not None:
            return self.kv_window
        if self.kv_turns is not None:
            return self.kv_turns * (self.per_turn or 300)
        return full_window(self.decoder.max_len, self.sink, self.per_turn)

    def _trim(self) -> None:
        window = self.window_tokens()
        if self.kv_len <= self.sink + window:
            return
        for i in self._attention_layers():
            layer = self.cache.layers[i]
            layer.keys = torch_cat_keep(layer.keys, self.sink, window)
            layer.values = torch_cat_keep(layer.values, self.sink, window)
        self.kv_len = self.sink + window

    def act(self, frame) -> tuple[Action, str]:
        import torch

        t0 = time.perf_counter()
        dev = self.model.device
        first = self.cache is None
        text = self.first_text if first else self.owed + self.turn_text
        if self.query is not None and not first:  # the previous frame's slots, after the action
            text = self.owed + self.turn_text.replace(USER_TEXT, self.query.text(self.last_grid) + USER_TEXT, 1)
        if self.intero:
            text = text.replace(INTERO_MARK, self.intero_text)
        with torch.no_grad():
            inputs = self.processor(text=[text], images=[frame], return_tensors="pt").to(dev)
            n = int(inputs["input_ids"].shape[1])
            rel, _ = self.model.model.get_rope_index(
                inputs["input_ids"], mm_token_type_ids=inputs["mm_token_type_ids"],
                image_grid_thw=inputs["image_grid_thw"])
            positions = rel + self.next_pos
            out = self.model(
                input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],
                image_grid_thw=inputs["image_grid_thw"], mm_token_type_ids=inputs["mm_token_type_ids"],
                position_ids=positions, past_key_values=self.cache, use_cache=True,
                logits_to_keep=1)  # full-vocab logits for every turn token are ~150 MiB on a 6 GB card
            self.cache = out.past_key_values
            self.last_grid = inputs["image_grid_thw"][0].tolist()
            self.kv_len += n
            self.next_pos = int(positions.max()) + 1
            self.last_positions = positions
            if self.keep_transcript:
                self.transcript.append(text)
                self.frames.append(frame)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            completion, fed = self._decode_stream(out.logits[0, -1])
        action = parse_action(PREFILL_DIRECT + completion)
        self.turns.append((None, action.text))
        self.turns = self.turns[-self.history_len:]
        if first:
            self.per_turn = None
        elif self.per_turn is None:
            self.per_turn = n + fed
        self._trim()
        self.last_prefill_s, self.last_decode_s = t1 - t0, time.perf_counter() - t1
        self.last_seconds = time.perf_counter() - t0
        self.last_new_tokens, self.last_prompt_tokens, self.last_generated = n, self.kv_len, fed + 1
        self.last_reused = not first
        return action, completion

    def _decode_stream(self, logits) -> tuple[str, int]:
        """Sample in the action vocabulary until the '<' of the end tag. The
        last token is not fed; what it and the end tag owe is fed with the
        next turn."""
        dec = self.decoder
        dec.load(self.cache, self.kv_len, self.next_pos - self.kv_len)
        logits = logits[dec.vocab_ids]
        fed_think = 0
        if self.think_tokens:
            logits, fed_think = self._think(logits)
        logits = logits[:len(self.vocab)]
        made: list[int] = []
        self.sampled_logp, self.sampled_tokens = [], made
        text = ""
        gtext = ""
        for _ in range(self.max_new_tokens):
            i = self._sample(logits, gtext, len(made))
            token = self.vocab[i]
            made.append(token)
            text = self.tok.decode(made, skip_special_tokens=False)
            if self.grammar is not None:
                gtext += self.grammar.strings[i]
            if token == self.tok.eos_token_id or ACTION_END in text or (
                    text.count(";") >= STEPS and "<" in text.rsplit(";", 1)[-1]) or (
                    self.grammar is not None and action_prefix_state(gtext) == "done"):
                break
            logits = dec.step(token)[0][:len(self.vocab)]
        fed = len(made) - 1 + fed_think
        dec.store(self.cache)
        self.kv_len += fed
        self.next_pos += fed
        held = self.tok.decode(made[:-1], skip_special_tokens=False)
        if self.keep_transcript:
            self.transcript.append(held)
        if ACTION_END not in text and "<" in text.rsplit(";", 1)[-1]:
            text = text[: text.rfind("<")] + ACTION_END
        elif ACTION_END not in text:
            text = text + ACTION_END  # ran out of tokens: close it so the template stays well-formed
        self.owed = text[len(held):] if text.startswith(held) else ACTION_END
        return text, fed

    def _think(self, logits):
        """The thought phase on the decoder (logits: the decoder head's, after
        "<think>"): feed "\n", sample up to think_tokens words from
        thought_vocab (all fed), then feed the close and the action tag.
        Returns the head's logits for the first action token and how many
        tokens were fed."""
        import torch

        dec = self.decoder
        fed = 0
        for t in self.open_ids:
            logits = dec.step(t)[0]
            fed += 1
        made, lps = [], []
        for _ in range(self.think_tokens):
            lg = logits[self.think_idx].float()
            logp = (lg / self.temperature).log_softmax(-1) if self.temperature > 0 else lg.log_softmax(-1)
            i = int(torch.multinomial(logp.exp(), 1, generator=self.generator)) if self.temperature > 0 else int(lg.argmax())
            token = self.thought_ids[i]
            made.append(token)
            lps.append(float(logp[i]))
            logits = dec.step(token)[0]
            fed += 1
            if token == self.think_end_id:
                break
        closed = bool(made) and made[-1] == self.think_end_id
        for t in (self.after_end_ids if closed else self.close_ids):
            logits = dec.step(t)[0]
            fed += 1
        self.thought_tokens, self.thought_logp = made, lps
        self.think_text = self.tok.decode(made, skip_special_tokens=False) + (THINK_AFTER_END if closed else THINK_CLOSE)
        if self.keep_transcript:
            self.transcript.append(THINK_OPEN + self.think_text)
        return logits, fed


def full_window(max_len: int, sink: int, per_turn: int | None) -> int:
    """The largest KV window (tokens, besides the sink) that still fits the next turn.

    After a trim the cache holds sink + window; the next turn's prefill (about
    per_turn tokens: frame + text) and the decoder's 512-token decoding margin
    must fit on top of that (FastDecoder.load). Two turns are reserved, since a
    turn's length varies with the action text it carries.
    """
    return max(0, max_len - sink - 512 - 2 * (per_turn or 600))


def torch_cat_keep(x, head: int, tail: int):
    """Keep the first `head` and last `tail` positions of a (b, h, L, d) KV tensor."""
    import torch

    return torch.cat([x[:, :, :head], x[:, :, -tail:]], dim=2).contiguous()


# -- execution through robonet ------------------------------------------------------------


class RobonetExecutor:
    """Plays an Action through a robonet RobonetAIClient: 6 steps of 33 ms,
    keys pressed/released on change, the chunk's mouse movement split evenly
    over the steps as relative moves (the pointer moves *by* that much), and
    clicks where the pointer is. In-game Minecraft re-centres the pointer and
    reads each move as camera rotation (needs rawMouseInput:false); on menus
    the moves add up and move the cursor, as with a real mouse. The frame
    must be the screen with no letterbox (brain ai_res 16:9).

    button_release_steps (mouse buttons only; 1 = release as soon as a step
    leaves the button out): a held button is released only once the model has
    left it out of this many steps in a row, across chunk boundaries. Presses
    stay immediate. The model holds a button by repeating it in every step, and
    sampling drops it from single steps (median hold 2 steps, about half of
    all gaps 1-2 steps); a Minecraft client tick (50 ms) that sees the button
    up stops block breaking and resets its progress. 2 = gaps shorter than a
    tick are ignored. `filled` counts the steps a button stayed held for it."""

    def __init__(self, client, step_s: float = 1.0 / 30.0, button_release_steps: int = 1):
        assert button_release_steps >= 1
        self.client, self.step_s, self.button_release_steps = client, step_s, button_release_steps
        self.held: set[str] = set()
        self.absent: dict[str, int] = {}  # held button -> steps in a row the model left it out
        self.filled = 0

    def _set_held(self, tokens: list[str]) -> None:
        want = {t for t in tokens if t in TO_ROBONET or t in MOUSE_BUTTONS}
        for t in want:
            self.absent.pop(t, None)
        for t in sorted(self.held - want):
            if t in MOUSE_BUTTONS:
                self.absent[t] = self.absent.get(t, 0) + 1
                if self.absent[t] < self.button_release_steps:
                    want.add(t)  # still held: a gap shorter than the debounce
                    self.filled += 1
                    continue
                del self.absent[t]
            self._send(t, False)
        for t in sorted(want - self.held):
            self._send(t, True)
        self.held = want

    def _send(self, token: str, pressed: bool) -> None:
        if token in MOUSE_BUTTONS:
            self.client.send_mouse_button(MOUSE_BUTTONS[token], pressed, at_current=True)
        else:
            self.client.send_key(TO_ROBONET[token], pressed)

    def execute(self, action: Action) -> None:
        x, y, z = action.mouse
        dx, dy = x / 1000.0 / STEPS, y / 1000.0 / STEPS
        if z:
            self.client.send_scroll(int(round(z)))
        for keys in action.steps:
            t0 = time.perf_counter()
            self._set_held(keys)
            if dx or dy:
                self.client.send_mouse_move_rel(dx, dy)
            time.sleep(max(0.0, self.step_s - (time.perf_counter() - t0)))

    def release_all(self) -> None:
        for t in sorted(self.held):
            self._send(t, False)
        self.held, self.absent = set(), {}


class PipelinedExecutor(RobonetExecutor):
    """Plays chunks on its own thread, back to back, while the caller
    computes the next one. If the next chunk is late, the last step's keys
    stay held (a step lasts until the next one begins). Records, per chunk,
    when its frame was captured and when its first step ran.

    Queuing actions suits a model that takes 0.2 s or more per decision. It is
    the stand-in for a fast reflex model such as SuperMimic (many trained fast
    responses between the slow model's decisions), which should replace it
    (TODO.md, Latency)."""

    def __init__(self, client, step_s: float = 1.0 / 30.0, button_release_steps: int = 1):
        super().__init__(client, step_s, button_release_steps)
        import queue
        import threading

        self.queue: "queue.Queue" = queue.Queue()
        self.chunk_end = time.perf_counter()  # when the chunk being played finishes
        self.timings: list[dict] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def submit(self, action: Action, frame_time: float) -> None:
        self.queue.put((action, frame_time))

    def _run(self) -> None:
        import queue

        while not self._stop.is_set():
            try:
                action, frame_time = self.queue.get(timeout=0.05)
            except queue.Empty:
                continue
            start = time.perf_counter()
            self.chunk_end = start + STEPS * self.step_s
            prev = self.timings[-1]["start"] if self.timings else None
            self.timings.append({"frame_time": frame_time, "start": start,
                                 "reaction_s": start - frame_time,
                                 "interval_s": None if prev is None else start - prev})
            self.execute(action)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.release_all()


def reasoning_probe(model, processor, system_prompt: str, frame, max_new_tokens: int = 384,
                    temperature: float = 1.0, history=()) -> dict:
    """Evaluation only: let the model think before acting on one frame (the
    model card's reasoning mode, prefill "<think>"), to read what it attends
    to. history: past (frame, action content) turns, as the actor keeps them.
    Returns the thought, the action text after it, and whether it parsed."""
    import torch

    pol = GameScalingPolicy.__new__(GameScalingPolicy)
    pol.system, pol.prefill, pol.history_len = system_prompt, PREFILL_REASONING, len(history)
    pol.turns = list(history)
    msgs = pol.messages(frame)
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False,
                                         continue_final_message=True)
    inputs = processor(text=[text], images=[f for f, _ in history] + [frame], return_tensors="pt").to(model.device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                                 temperature=temperature if temperature > 0 else None, use_cache=True)
    finally:
        model.train(was_training)
    completion = processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    thought, _, after = completion.partition("</think>")
    action = parse_action(PREFILL_REASONING + completion)
    return {"thought": thought.strip(), "after": after.strip()[:200], "parsed": action.parsed,
            "finished_thinking": "</think>" in completion, "tokens": int(out.shape[1] - inputs["input_ids"].shape[1])}
