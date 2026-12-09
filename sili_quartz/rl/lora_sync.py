"""Online learning: the learner's LoRA adapters reach the actor every step, merged layer by layer in the
actor's idle time, so it keeps its decision rate while it learns.

Learner (P40, fp32): `LoraPublisher.publish()` after every optimizer step writes the adapters (A, B per
adapted matrix, fp32, ~30 MB) and the directly trained parameters to shared memory (/dev/shm). Before a
ReLoRA merge it also writes that epoch's final adapters (`final=True`), then merges (B -> 0, A redrawn).

Actor (2060, fp16): `LoraApplier.step(budget_s)` merges a few row blocks of one matrix at a time into
the actor's own weights, while time remains in `budget_s` (the wait before the next decision; at least
one block, so updates never stall). Per matrix it keeps the adapter it last merged (epoch e', A', B')
and moves to the newest (epoch E, A, B):

    W += scale * ( [B_f(e') A_f(e') - B' A']          finish the old epoch (its final adapters)
                   + sum_{e'<e<E} B_f(e) A_f(e)        epochs it missed entirely
                   + B A )                             the new epoch's adapter
    (E == e': W += scale * (B A - B' A'))

computed in fp32 per row block and rounded to the weight's dtype. Round-to-nearest alone drops a 1e-4
relative fp16 update entirely. Default (compensated): each half-precision weight keeps its rounding
remainder R (same dtype, on the same device, +2 bytes per weight); a merge rounds W + R + update to
nearest and keeps the new remainder, so nothing is lost and the error stays under half a unit in the
last place however many merges come. Stochastic rounding (rounding="stochastic") also keeps updates in
expectation, but its error is a random walk: one rounding's noise per merge, growing with the square
root of the merge count (online smoke t_ONs: actor-learner distance 0.27 of the learned change after ~8
merges per matrix). A matrix keeps
the target it started with until all its row blocks are done; the full model refreshes every
(units / blocks per decision) decisions. Directly trained parameters (norms, biases, ...) are copied
whole from each new packet (absolute values, ~0.5 M numbers).

Weight return (actor -> learner, `return_weights=True` / `WeightReturn`): the actor's merged weights are what
it plays (fp16, rounded), so the learner trains its adapters on those. After merging a row block the actor
writes it back (fp16, with the adapter it merged: epoch e', A', B'[rows]) to SYNC_DIR/back/, one file per
block, newest wins. Between optimizer steps the learner (epoch E, fp32) sets its base rows to

    W_base = W_actor - scale * B' A'                                   (e' == E)
    W_base = W_actor + scale * ( [B_f(e') A_f(e') - B' A'] + sum_{e'<e<E} B_f(e) A_f(e) )    (e' < E)

so its effective weight W_base + scale * B A is the actor's played weight plus the update the actor has
not merged yet. The size of each correction, |W_base(new) - W_base(old)|, is the actor-learner drift,
measured all the time. Amortized like the merges: one row block (~8 MB fp16) at a time on both sides.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import torch
from torch import nn

KEEP_FINALS = 16  # epochs of final adapters the learner keeps for returned blocks (older blocks are skipped)
ROW_BLOCK = 4_000_000  # weights per merge unit (the head, 248k x 1024, is ~64 units)
MANTISSA = {torch.float16: 10, torch.bfloat16: 7}
MIN_EXP = {torch.float16: -14, torch.bfloat16: -126}


def lora_sync_dir(run_name: str) -> Path:
    return Path("/dev/shm") / f"sq_lora_{run_name}"


def stochastic_round(x: torch.Tensor, dtype: torch.dtype, generator: torch.Generator | None = None) -> torch.Tensor:
    """fp32 -> dtype, rounding up or down with probability by distance (unbiased). fp32 passes through."""
    if dtype not in MANTISSA:
        return x.to(dtype)
    x = x.float()
    e = torch.floor(torch.log2(x.abs().clamp_min(2.0 ** (MIN_EXP[dtype] - MANTISSA[dtype]))))
    ulp = torch.exp2(e.clamp_min(MIN_EXP[dtype]) - MANTISSA[dtype])  # grid spacing at x (subnormals: fixed)
    q = x / ulp
    f = torch.floor(q)
    u = torch.rand(x.shape, device=x.device, generator=generator) if generator is not None else torch.rand_like(x)
    return ((f + (u < (q - f)).float()) * ulp).to(dtype)


def _save_atomic(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


class LoraPublisher:
    """Learner side. lora: ContinualLoRA (A, B ParameterDicts keyed name.replace('.', '_'), .targets,
    .scale, .merges); direct: name -> parameter (absolute values sent)."""

    def __init__(self, lora, direct: dict[str, nn.Parameter], out_dir: Path):
        self.lora, self.direct = lora, direct
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for p in self.dir.glob("*.pt*"):  # a previous run under the same name
            p.unlink()
        self.names = {name.replace(".", "_"): name for name in lora.targets}
        self.seq = 0
        self.finals: dict[int, dict] = {}  # epoch -> final packet (WeightReturn needs the recent ones)

    @torch.no_grad()
    def packet(self) -> dict:
        return {"seq": self.seq, "epoch": self.lora.merges, "scale": self.lora.scale, "names": self.names,
                # copies, never views of the live tensors (kept as finals; merge() zeroes B and redraws A in place)
                "A": {k: v.detach().to("cpu", torch.float32, copy=True) for k, v in self.lora.A.items()},
                "B": {k: v.detach().to("cpu", torch.float32, copy=True) for k, v in self.lora.B.items()},
                "direct": {n: p.detach().to("cpu", torch.float32, copy=True) for n, p in self.direct.items()}}

    def publish(self, final: bool = False) -> None:
        """The current adapters as the live packet; final=True also keeps them as this epoch's final
        adapters (call right before lora.merge())."""
        self.seq += 1
        pkt = self.packet()
        if final:
            _save_atomic(pkt, self.dir / f"final_{pkt['epoch']:05d}.pt")
            self.finals[pkt["epoch"]] = pkt
            for e in [e for e in self.finals if e < pkt["epoch"] - KEEP_FINALS]:
                del self.finals[e]
        _save_atomic(pkt, self.dir / "live.pt")


class LoraApplier:
    """Actor side: merges the learner's adapters into `model`'s weights in place, a row block at a time."""

    def __init__(self, model: nn.Module, sync_dir: Path, on_applied=None, background: bool = True,
                 generator: torch.Generator | None = None, rounding: str = "compensated",
                 return_weights: bool = False):
        assert rounding in ("compensated", "stochastic"), rounding
        self.returner = _BlockWriter(Path(sync_dir) / "back") if return_weights else None
        self.returned = 0
        self.rounding = rounding
        self.resid: dict[int, torch.Tensor] = {}  # id(param) -> rounding remainder (compensated, half dtypes)
        self.unit_s = 0.0  # running mean seconds per merge unit (GPU work included)
        self.units_done = 0
        self.params = dict(model.named_parameters(remove_duplicate=False))
        self.dir = Path(sync_dir)
        self.on_applied = on_applied  # on_applied(param name) after a matrix is fully merged
        self.row_block = ROW_BLOCK
        self.deferred: list[str] = []  # stream mode: on_applied names for run_deferred()
        self._worker = None
        self.busy_s = 0.0  # stream mode: worker time spent merging (GPU work included)
        self.gen = generator
        self.live: dict | None = None
        self.finals: dict[int, dict] = {}
        self.lock = threading.Lock()
        self.state: dict[str, tuple[int, torch.Tensor | None, torch.Tensor | None]] = {}  # key -> (epoch, A', B')
        self.keys: list[str] = []
        self.cursor = 0
        self.job = None  # the matrix being merged: (key, param, delta parts, target, next row)
        self.applied_matrices = self.sweeps = self.packets = 0
        self.applied_seq: dict[str, int] = {}
        self._last_mtime = 0.0
        self._last_packet_t = 0.0
        self.packet_s = 0.0
        self._direct_seq = -1
        self._stop = threading.Event()
        self._thread = None
        if background:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    # -- loading -------------------------------------------------------------------------------
    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll()
            except (OSError, RuntimeError, EOFError):
                pass  # a file being replaced; next poll
            self._stop.wait(0.05)

    def poll(self) -> None:
        """Load new final packets and a newer live packet (cheap when nothing changed)."""
        for p in sorted(self.dir.glob("final_*.pt")):
            e = int(p.stem.split("_")[1])
            if e not in self.finals and (not self.state or e >= min(s[0] for s in self.state.values())):
                pkt = torch.load(p, map_location="cpu", weights_only=False)
                with self.lock:
                    self.finals[e] = pkt
        live = self.dir / "live.pt"
        if live.exists():
            m = live.stat().st_mtime
            if m != self._last_mtime:
                pkt = torch.load(live, map_location="cpu", weights_only=False)
                with self.lock:
                    if self.live is None or pkt["seq"] > self.live["seq"]:
                        now = time.perf_counter()
                        if self.live is not None:  # seconds per learner step (mean over the last ~10 packets)
                            gap = (now - self._last_packet_t) / max(1, pkt["seq"] - self.live["seq"])
                            self.packet_s = gap if not self.packet_s else self.packet_s + 0.1 * (gap - self.packet_s)
                        self._last_packet_t = now
                        self.live = pkt
                        self.packets += 1
                self._last_mtime = m

    def stop(self) -> None:
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=10)
            self._worker = None
            self.run_deferred()
        if self.returner is not None:
            self.returner.stop()

    # -- merging -------------------------------------------------------------------------------
    @torch.no_grad()
    def _apply_direct(self, live: dict) -> None:
        for n, v in live["direct"].items():
            p = self.params.get(n)
            if p is not None:
                p.copy_(v.to(p.device, p.dtype))
        self._direct_seq = live["seq"]

    def _start(self, key: str, live: dict):
        """Delta parts (list of (B, A, sign)) taking this matrix from its merged adapter to the live one;
        None if it is already there or a needed final packet is not loaded yet."""
        epoch, A0, B0 = self.state.get(key, (0, None, None))
        E = live["epoch"]
        parts = []
        if E == epoch:
            if self.applied_seq.get(key) == live["seq"]:
                return None
            if B0 is not None:
                parts.append((B0, A0, -1.0))
        else:
            for e in range(epoch, E):
                f = self.finals.get(e)
                if f is None:
                    return None  # wait for it
                if e == epoch and B0 is not None:
                    parts.append((B0, A0, -1.0))
                parts.append((f["B"][key], f["A"][key], 1.0))
        parts.append((live["B"][key], live["A"][key], 1.0))
        name = live["names"][key] + ".weight"
        p = self.params[name]
        dev = p.device
        parts = [(B.to(dev), A.to(dev), s) for B, A, s in parts]
        return {"key": key, "name": name, "param": p, "parts": parts, "row": 0,
                "rows": max(1, self.row_block // p.shape[1]), "target": (E, live["A"][key], live["B"][key], live["seq"]),
                "scale": live["scale"]}

    @torch.no_grad()
    def _unit(self) -> bool:
        """Merge one row block; returns False when there is nothing to do."""
        if self.job is None:
            with self.lock:
                live = self.live
            if live is None:
                return False
            if live["seq"] != self._direct_seq:
                self._apply_direct(live)
            if not self.keys:
                self.keys = sorted(live["A"])
            for _ in range(len(self.keys)):
                key = self.keys[self.cursor]
                self.cursor = (self.cursor + 1) % len(self.keys)
                if self.cursor == 0:
                    self.sweeps += 1
                self.job = self._start(key, live)
                if self.job is not None:
                    break
            if self.job is None:
                return False
        j = self.job
        p, r0 = j["param"], j["row"]
        rows = slice(r0, min(r0 + j["rows"], p.shape[0]))
        d = sum(s * (B[rows] @ A) for B, A, s in j["parts"])
        if self.rounding == "compensated" and p.dtype in MANTISSA:
            R = self.resid.get(id(p))
            if R is None:
                R = self.resid[id(p)] = torch.zeros_like(p)
            x = p[rows].float() + R[rows].float() + j["scale"] * d
            w = x.to(p.dtype)
            R[rows] = (x - w.float()).to(R.dtype)
            p[rows] = w
        else:
            p[rows] = stochastic_round(p[rows].float() + j["scale"] * d, p.dtype, self.gen)
        if self.returner is not None:  # the played rows back to the learner, with the adapter they include
            E, A, B, seq = j["target"]
            self.returner.put(j["key"], rows.start, {"key": j["key"], "row0": rows.start, "epoch": E, "seq": seq,
                                                     "W": p[rows].detach().to("cpu", copy=True), "A": A,
                                                     "B": B[rows].clone()})
            self.returned += 1
        j["row"] = rows.stop
        if j["row"] >= p.shape[0]:
            E, A, B, seq = j["target"]
            self.state[j["key"]] = (E, A, B)
            self.applied_seq[j["key"]] = seq
            self.applied_matrices += 1
            self.job = None
            self._drop_finals()
            if self.on_applied is not None:
                if self._worker is not None:  # stream mode: the decision loop runs it between decisions
                    with self.lock:
                        self.deferred.append(j["name"])
                else:
                    self.on_applied(j["name"])
        return True

    def _drop_finals(self) -> None:
        if not self.state or len(self.state) < len(self.keys):
            return
        lowest = min(s[0] for s in self.state.values())
        with self.lock:  # the loader thread adds finals meanwhile
            old = [e for e in self.finals if e < lowest]
            for e in old:
                del self.finals[e]
        for e in old:
            try:
                (self.dir / f"final_{e:05d}.pt").unlink()
            except OSError:
                pass

    def step(self, budget_s: float = 0.0, min_units: int = 1) -> int:
        """Merge row blocks until budget_s has passed (GPU work included), at least min_units."""
        t0, n = time.perf_counter(), 0
        while True:
            if not self._unit():
                break
            n += 1
            if n >= min_units:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                if time.perf_counter() - t0 >= budget_s:
                    break
        if n:
            dt = (time.perf_counter() - t0) / n
            self.units_done += n
            self.unit_s += (dt - self.unit_s) * min(1.0, n / min(self.units_done, 200))
        return n

    def total_units(self) -> int:
        """Merge units in one full sweep (every adapted matrix once)."""
        live = self.live
        if live is None:
            return 0
        if getattr(self, "_units_cache", (None, 0))[0] == (live["seq"], self.row_block):
            return self._units_cache[1]
        n = sum(-(-self.params[live["names"][k] + ".weight"].shape[0]
                  // max(1, self.row_block // self.params[live["names"][k] + ".weight"].shape[1]))
                for k in live["A"])
        self._units_cache = ((live["seq"], self.row_block), n)
        return n

    def paced_budget(self, decision_s: float, packet_s: float, floor_s: float) -> float:
        """Merge time per decision that finishes a full sweep within one packet interval (so the actor's
        weights are never more than ~2 packets behind): sweep seconds * decision_s / packet_s, at least
        floor_s (before the first measurements: floor_s)."""
        if not self.unit_s or not packet_s:
            return floor_s
        return max(floor_s, self.total_units() * self.unit_s * decision_s / packet_s)

    # -- stream mode: merging continuously beside the decisions -------------------------------
    def start_stream(self, max_duty: float = 0.2, row_block: int = 1_000_000) -> None:
        """Merge in a background thread on its own CUDA stream, overlapping the decisions instead of
        taking time before each one. Paced to one full sweep per learner step (packet interval), never
        busier than max_duty of wall time. Smaller row blocks (1 M weights: ~0.5 ms, ~16 MB of fp32
        temporaries) keep it continuous and light on the actor GPU's memory. on_applied is deferred:
        call run_deferred() from the decision loop (the tied head's refresh touches the decoder's graph)."""
        self.row_block = row_block
        dev = next((p.device for p in self.params.values() if p.is_cuda), None)
        self._stream = torch.cuda.Stream(device=dev) if dev is not None else None
        self._max_duty = max_duty
        self._worker = threading.Thread(target=self._stream_loop, daemon=True)
        self._worker.start()

    def _stream_loop(self) -> None:
        import contextlib

        ctx = torch.cuda.stream(self._stream) if self._stream is not None else contextlib.nullcontext()
        with ctx:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                try:
                    did = self._unit()
                except (RuntimeError, KeyError) as e:  # a packet replaced mid-read; next round
                    print(f"lora stream: {e!r}", flush=True)
                    did = False
                if not did:
                    self._stop.wait(0.02)
                    continue
                if self._stream is not None:  # wait for the GPU without holding the GIL in a spin
                    ev = torch.cuda.Event()
                    ev.record(self._stream)
                    while not ev.query():
                        time.sleep(0.0003)
                dt = time.perf_counter() - t0
                self.busy_s += dt
                self.units_done += 1
                self.unit_s += (dt - self.unit_s) * (1.0 / min(self.units_done, 200))
                # pace: a sweep per packet interval (a little faster, to catch up), duty at most max_duty
                rest = dt * (1.0 / self._max_duty - 1.0)
                if self.packet_s and self.live is not None:
                    rest = max(rest, 0.8 * self.packet_s / max(1, self.total_units()) - dt)
                self._stop.wait(rest)

    def run_deferred(self) -> int:
        """Stream mode: run the deferred on_applied calls (from the decision loop, between decisions)."""
        with self.lock:
            names, self.deferred = self.deferred, []
        for n in names:
            self.on_applied(n)
        return len(names)

    def drain(self) -> None:
        """Merge until every matrix holds the newest packet (tests, shutdown)."""
        while self._unit():
            pass

    def lag(self) -> int | None:
        """Packets between the newest and the oldest matrix's merged one."""
        if self.live is None or not self.applied_seq:
            return None
        return self.live["seq"] - min(self.applied_seq.get(k, 0) for k in self.keys)


class _BlockWriter:
    """Background writer of returned row blocks (newest per block wins; the decision loop never waits on disk)."""

    def __init__(self, out_dir: Path):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.pending: dict[tuple[str, int], dict] = {}
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self._stop = threading.Event()
        self.written = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def put(self, key: str, row0: int, blk: dict) -> None:
        with self.lock:
            self.pending[(key, row0)] = blk
        self.wake.set()

    def _loop(self) -> None:
        while not self._stop.is_set():
            self.wake.wait(0.2)
            self.wake.clear()
            self.flush()

    def flush(self) -> None:
        while True:
            with self.lock:
                if not self.pending:
                    return
                (key, row0), blk = self.pending.popitem()
            _save_atomic(blk, self.dir / f"{key}__{row0:09d}.pt")
            self.written += 1

    def stop(self) -> None:
        self._stop.set()
        self.wake.set()
        self._thread.join(timeout=5)
        self.flush()


class WeightReturn:
    """Learner side of the weight return: loads the actor's returned row blocks in the background and, on
    `apply()` (between optimizer steps), sets the learner's base rows from them (see the module docstring)."""

    def __init__(self, lora, publisher: LoraPublisher, sync_dir: Path, background: bool = True):
        self.lora, self.pub = lora, publisher
        self.dir = Path(sync_dir) / "back"
        self.dir.mkdir(parents=True, exist_ok=True)
        for f in self.dir.glob("*.pt*"):
            f.unlink()
        self.weights = {name.replace(".", "_"): lin.weight for name, lin in lora.targets.items()}
        self.pending: dict[tuple[str, int], tuple[float, dict]] = {}
        self.lock = threading.Lock()
        self.applied = self.skipped = 0
        self._stop = threading.Event()
        self._thread = None
        if background:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll()
            except (OSError, RuntimeError, EOFError):
                pass
            self._stop.wait(0.1)

    def poll(self) -> None:
        for f in self.dir.glob("*.pt"):
            claimed = f.with_name(f.name + ".claimed")
            try:
                os.replace(f, claimed)  # claim it: a newer block written meanwhile gets its own file
                t = claimed.stat().st_mtime
                blk = torch.load(claimed, map_location="cpu", weights_only=False)
                claimed.unlink()
            except (OSError, RuntimeError, EOFError):
                continue
            with self.lock:
                self.pending[(blk["key"], blk["row0"])] = (t, blk)

    def stop(self) -> None:
        self._stop.set()

    @torch.no_grad()
    def apply(self) -> dict:
        """Set the base rows of every pending block. Returns counts, the drift measure (correction norm over
        the base rows' norm, and over the live adapter's norm on those rows) and the blocks' mean age."""
        t0 = time.perf_counter()
        with self.lock:
            items, self.pending = list(self.pending.values()), {}
        E, s = self.lora.merges, self.lora.scale
        corr2 = base2 = adapt2 = 0.0
        ages, now, n = [], time.time(), 0
        for t, blk in items:
            key, e = blk["key"], blk["epoch"]
            W = self.weights.get(key)
            if W is None or e > E or any(x not in self.pub.finals for x in range(e, E)):
                self.skipped += 1
                continue
            dev = W.device
            rows = slice(blk["row0"], blk["row0"] + blk["W"].shape[0])
            new = blk["W"].to(dev, torch.float32) - s * (blk["B"].to(dev) @ blk["A"].to(dev))
            for x in range(e, E):  # epochs merged into the learner's base since: their final adapters
                f = self.pub.finals[x]
                new += s * (f["B"][key][rows].to(dev) @ f["A"][key].to(dev))
            old = W[rows]
            corr2 += float((new - old.float()).pow(2).sum())
            base2 += float(old.float().pow(2).sum())
            adapt2 += float((s * (self.lora.B[key][rows] @ self.lora.A[key])).pow(2).sum())
            W[rows] = new.to(W.dtype)
            ages.append(now - t)
            n += 1
        self.applied += n
        return {"ret_blocks": n, "ret_skipped": self.skipped,
                "ret_corr_rel": round((corr2 / base2) ** 0.5, 7) if base2 else None,
                "ret_corr_vs_adapter": round((corr2 / adapt2) ** 0.5, 4) if adapt2 else None,
                "ret_age_s": round(sum(ages) / len(ages), 2) if ages else None,
                "ret_s": round(time.perf_counter() - t0, 3)}
