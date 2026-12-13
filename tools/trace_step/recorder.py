"""Record one call tree with line-level locals, values summarized."""

import ast
import dataclasses
import inspect
import sys
import textwrap

import numpy as np
import torch

INCLUDE = (
    "/spyre_inference/",
    "/vllm/v1/worker/gpu/",
    "/vllm/model_executor/",
    "/vllm/v1/sample/",
    "/vllm/forward_context.py",
    "/vllm/v1/attention/",
    "/vllm/v1/core/sched/output.py",
)
EXCLUDE = (
    "/spyre_inference/v1/worker/spyre/_vendored/",
    "/spyre_inference/v1/worker/compile_guard.py",
)
MAX_FRAMES = 30000
MAX_EVENTS = 3000
PREVIEW = 8


def _fmt_num(x):
    if isinstance(x, float):
        return f"{x:.4g}"
    return str(x)


def _tensor(v):
    dt = str(v.dtype).replace("torch.", "")
    shape = list(v.shape)
    dev = str(v.device)
    s = f"{dt}{shape}" + ("" if dev == "cpu" else f" @{dev}")
    try:
        t = v.detach()
        if t.device.type != "cpu":
            if t.numel() > (1 << 20):
                return s
            t = t.to("cpu")
        n = t.numel()
        if n == 0:
            return s
        flat = t.reshape(-1)
        lim = 32 if not t.is_floating_point() else PREVIEW
        vals = flat[:lim].tolist()
        s += " [" + ", ".join(_fmt_num(x) for x in vals) + (", …" if n > lim else "") + "]"
    except Exception as e:  # noqa: BLE001
        s += f" <{type(e).__name__}>"
    return s


def _ndarray(v):
    s = f"np.{v.dtype}{list(v.shape)}"
    n = v.size
    if n:
        lim = 32
        vals = v.reshape(-1)[:lim].tolist()
        s += " [" + ", ".join(_fmt_num(x) for x in vals) + (", …" if n > lim else "") + "]"
    return s


def summ(v, depth=0):
    try:
        if isinstance(v, torch.Tensor):
            return _tensor(v)
        if isinstance(v, np.ndarray):
            return _ndarray(v)
        if v is None or isinstance(v, (bool, int, float)):
            return _fmt_num(v) if not isinstance(v, bool) else repr(v)
        if isinstance(v, str):
            return repr(v if len(v) <= 60 else v[:60] + "…")
        if isinstance(v, (np.integer, np.floating)):
            return _fmt_num(v.item())
        if isinstance(v, torch.dtype):
            return str(v)
        if isinstance(v, torch.device):
            return f"device({v})"
        if isinstance(v, (list, tuple, set, frozenset)):
            name = type(v).__name__
            items = list(v)
            if depth >= 2:
                return f"{name}(len={len(items)})"
            inner = ", ".join(summ(x, depth + 1) for x in items[:6])
            return f"{name}[{len(items)}]({inner}{', …' if len(items) > 6 else ''})"
        if isinstance(v, dict):
            if depth >= 2:
                return f"dict(len={len(v)})"
            items = list(v.items())[:6]
            inner = ", ".join(f"{summ(k, 2)}: {summ(x, depth + 1)}" for k, x in items)
            return f"dict[{len(v)}]{{{inner}{', …' if len(v) > 6 else ''}}}"
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            name = type(v).__name__
            if depth >= 1:
                return name
            fs = [f.name for f in dataclasses.fields(v)][:14]
            inner = ", ".join(f"{f}={summ(getattr(v, f, None), depth + 1)}" for f in fs)
            return f"{name}({inner})"
        if isinstance(v, torch.nn.Module):
            return type(v).__name__
        if inspect.isfunction(v) or inspect.ismethod(v):
            return f"<fn {getattr(v, '__qualname__', '?')}>"
        return type(v).__name__
    except Exception as e:  # noqa: BLE001
        return f"{type(v).__name__} <{type(e).__name__}>"


def key(v):
    if isinstance(v, torch.Tensor):
        try:
            return ("t", id(v), v._version, tuple(v.shape))
        except Exception:  # noqa: BLE001
            return ("t", id(v))
    if isinstance(v, np.ndarray):
        if v.size <= 4096:
            return ("a", id(v), hash(v.tobytes()))
        return ("a", id(v))
    if v is None or isinstance(v, (bool, int, float, str)):
        return ("s", type(v).__name__, v)
    if isinstance(v, (list, dict, tuple, set)):
        return ("c", id(v), len(v))
    return ("o", id(v))


class Recorder:
    def __init__(self):
        self.codes = {}
        self.frames = []
        self.live = {}  # id(frame) -> rec
        self.active = False

    def wanted(self, code):
        f = code.co_filename
        return (
            any(p in f for p in INCLUDE)
            and not any(p in f for p in EXCLUDE)
            and not code.co_name.startswith("<")
        )

    def code_key(self, code):
        k = f"{code.co_filename}:{code.co_firstlineno}:{code.co_qualname}"
        if k not in self.codes:
            info = {
                "file": code.co_filename,
                "qual": code.co_qualname,
                "name": code.co_name,
                "first": code.co_firstlineno,
                "lines": {},
                "spans": {},
            }
            try:
                src, start = inspect.getsourcelines(code)
                info["start"] = start
                info["src"] = [ln.rstrip("\n") for ln in src]
                tree = ast.parse(textwrap.dedent("".join(src)))
                best = {}
                for node in ast.walk(tree):
                    if not isinstance(node, ast.stmt):
                        continue
                    s = node.lineno
                    e = node.end_lineno
                    body = getattr(node, "body", None)
                    if isinstance(body, list) and body and isinstance(body[0], ast.stmt):
                        decos = getattr(node, "decorator_list", [])
                        if decos:
                            s = min(d.lineno for d in decos)
                        e = body[0].lineno - 1
                        while e > s and not src[e - 1].strip():
                            e -= 1
                    for ln in range(s, e + 1):
                        if ln not in best or (e - s) < (best[ln][1] - best[ln][0]):
                            best[ln] = (s, e)
                info["spans"] = {
                    str(ln + start - 1): [s + start - 1, e + start - 1]
                    for ln, (s, e) in best.items()
                }
            except Exception as ex:  # noqa: BLE001
                info["err"] = repr(ex)
            self.codes[k] = info
        return k

    def stmt(self, rec, line):
        sp = self.codes[rec["code"]]["spans"].get(str(line))
        return sp[0] if sp else line

    def parent_of(self, frame):
        f = frame.f_back
        while f is not None:
            r = self.live.get(id(f))
            if r is not None:
                return r
            f = f.f_back
        return None

    def snapshot(self, frame):
        return {k: key(v) for k, v in frame.f_locals.items()}

    def diff(self, rec, frame):
        loc = frame.f_locals
        changed = {}
        prev = rec["_snap"]
        for k, v in loc.items():
            if k == "self":
                continue
            kv = key(v)
            if prev.get(k) != kv:
                changed[k] = summ(v)
        rec["_snap"] = {k: key(v) for k, v in loc.items()}
        return changed

    def trace(self, frame, event, arg):
        if event != "call" or not self.active:
            return None
        if not self.wanted(frame.f_code) or len(self.frames) >= MAX_FRAMES:
            return None
        parent = self.parent_of(frame)
        rec = {
            "id": len(self.frames),
            "code": self.code_key(frame.f_code),
            "parent": parent["id"] if parent else None,
            "pev": (len(parent["ev"]) - 1) if parent else None,
            "args": {},
            "ev": [],
            "ret": None,
        }
        code = frame.f_code
        nargs = code.co_argcount + code.co_kwonlyargcount
        nargs += bool(code.co_flags & inspect.CO_VARARGS) + bool(
            code.co_flags & inspect.CO_VARKEYWORDS
        )
        for name in code.co_varnames[:nargs]:
            if name in frame.f_locals:
                v = frame.f_locals[name]
                rec["args"][name] = type(v).__name__ if name == "self" else summ(v)
        rec["_snap"] = self.snapshot(frame)
        self.frames.append(rec)
        self.live[id(frame)] = rec
        if parent is not None:
            if parent["ev"]:
                parent["ev"][-1][2].append(rec["id"])
            else:
                parent.setdefault("pre", []).append(rec["id"])
        return self.local

    def local(self, frame, event, arg):
        rec = self.live.get(id(frame))
        if rec is None:
            return None
        if event == "line":
            ch = self.diff(rec, frame)
            if rec["ev"]:
                rec["ev"][-1][1].update(ch)
            s = self.stmt(rec, frame.f_lineno)
            if rec["ev"] and rec["ev"][-1][0] == s and not rec["ev"][-1][2]:
                return self.local
            if len(rec["ev"]) >= MAX_EVENTS:
                rec["trunc"] = True
                return self.local
            rec["ev"].append([s, {}, []])
        elif event == "return":
            ch = self.diff(rec, frame)
            if rec["ev"]:
                rec["ev"][-1][1].update(ch)
            rec["ret"] = summ(arg)
            del self.live[id(frame)]
            rec.pop("_snap", None)
        elif event == "exception":
            rec["exc"] = summ(arg[1])
        return self.local

    def start(self):
        self.active = True
        sys.settrace(self.trace)

    def stop(self):
        sys.settrace(None)
        self.active = False
