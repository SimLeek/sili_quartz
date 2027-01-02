"""Save a training run's whole state mid-run and load it into the same program built afresh.

Modules hold hook closures (energy sites, depth columns), which pickle cannot save, and state lives outside the
state dicts (energy setpoints and meters, a critic's running statistics, an optimizer kept on a module). So the
program builds everything as at the start, then `restore` loads into it. `snapshot` saves every module's
parameters and buffers and its other attributes, the state of every object that owns hooks (its handles left
out), and the loose objects (meters, optimizers, carries) by value; inside all of these a module, a parameter or
a hook owner is saved as its path from the roots or the loose objects, and loaded as the freshly built object at
that path. The fresh hooks, bound to the fresh objects, go on working on the loaded state.
"""

from __future__ import annotations

import io
import pickle
import types
from collections import deque
from pathlib import Path

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

_FRESH: dict[str, object] = {}  # path -> the freshly built object, while restore loads

_LEAF = (str, bytes, int, float, bool, complex, type(None), type, types.FunctionType, types.MethodType,
         types.BuiltinFunctionType, types.ModuleType, torch.Generator, torch.device, torch.dtype)


def _ref(path: str):
    return _FRESH[path]


def _none():
    return None


def _is_handles(v) -> bool:
    return isinstance(v, RemovableHandle) or (isinstance(v, (list, tuple)) and len(v) > 0
                                              and all(isinstance(x, RemovableHandle) for x in v))


def _registry(roots: dict[str, nn.Module], objs: dict) -> dict[str, object]:
    """path -> object for every module, parameter and hook owner reachable from roots and objs (breadth first,
    so each gets its shortest path, the same in the program built afresh)."""
    obj: dict[str, object] = {}
    seen: set[int] = set()
    todo: deque = deque([(f"r.{k}", m) for k, m in roots.items()] + [(f"o.{k}", v) for k, v in objs.items()])
    while todo:
        path, v = todo.popleft()
        if id(v) in seen or isinstance(v, _LEAF):
            continue
        seen.add(id(v))
        if isinstance(v, nn.Module):
            for mn, m in v.named_modules(remove_duplicate=False):
                p = f"{path}.{mn}" if mn else path
                if p == path or id(m) not in seen:
                    seen.add(id(m))
                    obj[p] = m
                    todo += [(f"{p}:{k}", x) for k, x in m.__dict__.items() if not k.startswith("_")]
            for pn, prm in v.named_parameters(remove_duplicate=False):
                if id(prm) not in seen:
                    seen.add(id(prm))
                    obj[f"{path}.{pn}"] = prm
        elif isinstance(v, torch.Tensor):
            continue  # a tensor outside the modules' parameters: saved by value
        elif isinstance(v, (list, tuple, set, frozenset, deque)):
            todo += [(f"{path}[{i}]", x) for i, x in enumerate(v)]
        elif isinstance(v, dict):
            todo += [(f"{path}[{k!r}]", x) for k, x in v.items()]
        elif hasattr(v, "__dict__"):
            if any(_is_handles(x) for x in v.__dict__.values()):
                obj[path] = v
            todo += [(f"{path}:{k}", x) for k, x in v.__dict__.items()]
    return obj


def snapshot(path: Path, roots: dict[str, nn.Module], objs: dict, data: dict | None = None) -> None:
    """Write roots' whole state, objs (meters, optimizers, carries: loaded back by value, pointing at the fresh
    models) and data (no models in it: worlds, RNG states) to path, atomically."""
    obj = _registry(roots, objs)
    tok = {id(o): p for p, o in obj.items()}

    class RefPickler(pickle.Pickler):
        def reducer_override(self, o):
            p = tok.get(id(o))
            if p is not None:
                return _ref, (p,)
            if isinstance(o, RemovableHandle):
                return _none, ()
            return NotImplemented

    class Mod:
        Pickler, Unpickler, load, loads = RefPickler, pickle.Unpickler, pickle.load, pickle.loads

    attrs = {p: {k: x for k, x in o.__dict__.items() if not k.startswith("_")}
             for p, o in obj.items() if isinstance(o, nn.Module)}
    owners = {p: {k: x for k, x in o.__dict__.items() if not _is_handles(x)}
              for p, o in obj.items() if not isinstance(o, (nn.Module, torch.Tensor))}
    state = {"sd": {k: r.state_dict() for k, r in roots.items()}, "attrs": attrs, "owners": owners,
             "objs": objs, "data": data}
    buf = io.BytesIO()
    torch.save(state, buf, pickle_module=Mod)
    tmp = Path(str(path) + ".tmp")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(path)  # whole or absent: a stop mid-save leaves the old one


def restore(path: Path, roots: dict[str, nn.Module], objs: dict, map_location) -> tuple[dict, dict | None]:
    """Load a snapshot into roots and the hook owners, given the freshly built roots and objs (the same
    structure as saved); returns the saved objs and data."""
    obj = _registry(roots, objs)
    _FRESH.clear()
    _FRESH.update(obj)
    try:
        state = torch.load(path, map_location=map_location, weights_only=False)
    finally:
        _FRESH.clear()
    for k, r in roots.items():
        r.load_state_dict(state["sd"][k])
    for p, a in {**state["attrs"], **state["owners"]}.items():
        obj[p].__dict__.update(a)
    return state["objs"], state["data"]
