"""Record the serving path of one offline run without editing the source.

Wraps the functions in TARGETS (args, return, a few probes of `self`), runs a
script in-process (VLLM_ENABLE_V1_MULTIPROCESSING=0, so the engine core, the
worker and the runner are in this process), and writes one JSON trace.

    python record.py --out trace.json [--steps 1-6,30] -- <script.py> <script args>

Only calls made inside LLM.generate are kept; warmup and profiling are not.
"""

import argparse
import dataclasses
import enum
import functools
import importlib
import inspect
import json
import os
import runpy
import sys
import time

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_PLUGINS", "spyre_inference")

PREVIEW = 24
TAIL = 8
MAX_DEPTH = 4
STEP_FNS = ("LLMEngine.step", "EngineCore.step", "EngineCore.step_with_batch_queue")


def _scheduler_probe(s):
    return {
        "waiting": len(s.waiting),
        "running": [r.request_id for r in s.running],
        "free_kv_blocks": s.kv_cache_manager.block_pool.get_num_free_blocks(),
    }


def _engine_config_probe(llm):
    c = llm.llm_engine.vllm_config
    return {
        "model": c.model_config.model,
        "dtype": str(c.model_config.dtype),
        "max_model_len": c.model_config.max_model_len,
        "max_num_seqs": c.scheduler_config.max_num_seqs,
        "max_num_batched_tokens": c.scheduler_config.max_num_batched_tokens,
        "async_scheduling": c.scheduler_config.async_scheduling,
        "enable_chunked_prefill": c.scheduler_config.enable_chunked_prefill,
        "block_size": c.cache_config.block_size,
        "num_gpu_blocks": c.cache_config.num_gpu_blocks,
        "enable_prefix_caching": c.cache_config.enable_prefix_caching,
        "compilation_mode": str(c.compilation_config.mode),
        "executor": str(c.parallel_config.distributed_executor_backend),
        "tensor_parallel_size": c.parallel_config.tensor_parallel_size,
    }


V = "vllm."
S = "spyre_inference."
# (module, qualname, probe of self or None)
TARGETS = [
    (
        V + "entrypoints.common.offline",
        "OfflineInferenceMixin._run_completion",
        _engine_config_probe,
    ),
    (V + "entrypoints.common.offline", "OfflineInferenceMixin._add_request", None),
    (V + "entrypoints.common.offline", "OfflineInferenceMixin._run_engine", None),
    (V + "v1.engine.llm_engine", "LLMEngine.add_request", None),
    (V + "v1.engine.llm_engine", "LLMEngine.step", None),
    (V + "v1.engine.input_processor", "InputProcessor.process_inputs", None),
    (V + "v1.engine.output_processor", "OutputProcessor.add_request", None),
    (V + "v1.engine.output_processor", "OutputProcessor.process_outputs", None),
    (V + "v1.engine.core_client", "InprocClient.add_request", None),
    (V + "v1.engine.core_client", "InprocClient.get_output", None),
    (V + "v1.engine.core", "EngineCore.add_request", None),
    (V + "v1.engine.core", "EngineCore.step", None),
    (V + "v1.engine.core", "EngineCore.step_with_batch_queue", None),
    (V + "v1.core.sched.scheduler", "Scheduler.add_request", _scheduler_probe),
    (V + "v1.core.sched.scheduler", "Scheduler.schedule", _scheduler_probe),
    (S + "v1.core.scheduler", "TorchSpyreScheduler.schedule", _scheduler_probe),
    (V + "v1.core.sched.scheduler", "Scheduler.update_from_output", _scheduler_probe),
    (V + "v1.core.sched.scheduler", "Scheduler._free_request", None),
    (V + "v1.core.kv_cache_manager", "KVCacheManager.get_computed_blocks", None),
    (V + "v1.core.kv_cache_manager", "KVCacheManager.allocate_slots", None),
    (V + "v1.core.kv_cache_manager", "KVCacheManager.free", None),
    (V + "v1.executor.uniproc_executor", "UniProcExecutor.execute_model", None),
    (V + "v1.executor.uniproc_executor", "UniProcExecutor.sample_tokens", None),
    (V + "v1.worker.gpu_worker", "Worker.execute_model", None),
    (V + "v1.worker.gpu_worker", "Worker.sample_tokens", None),
    (V + "v1.worker.gpu.model_runner", "GPUModelRunner.execute_model", None),
    (V + "v1.worker.gpu.model_runner", "GPUModelRunner.finish_requests", None),
    (V + "v1.worker.gpu.model_runner", "GPUModelRunner.add_requests", None),
    (S + "v1.worker.spyre.model_runner", "SpyreModelRunnerV2.update_requests", None),
    (V + "v1.worker.gpu.model_runner", "GPUModelRunner.gather_batch_req_state", None),
    (V + "v1.worker.gpu.model_runner", "dispatch_cg_and_sync_dp", None),
    (V + "v1.worker.gpu.model_runner", "GPUModelRunner.prepare_inputs", None),
    (V + "v1.worker.gpu.model_runner", "GPUModelRunner.prepare_attn", None),
    (V + "v1.worker.gpu.model_states.default", "DefaultModelState.prepare_attn", None),
    (S + "v1.attention.backends.spyre_attn", "SpyreAttentionMetadataBuilder.build", None),
    (S + "v1.worker.spyre.model_wrapper", "_SpyreModelWrapper.__call__", None),
    (S + "v1.worker.spyre.model_wrapper", "_SpyreModelWrapper.compute_logits", None),
    (V + "v1.worker.gpu.model_runner", "GPUModelRunner.sample_tokens", None),
    (V + "v1.worker.gpu.model_runner", "GPUModelRunner.sample", None),
    (V + "v1.worker.gpu.model_runner", "GPUModelRunner.postprocess_sampled", None),
]

ARG_SKIP = {"self", "cls"}


def summarize(v, depth=0):
    """Bounded, type-aware summary of a value (structure, not a dump)."""
    import numpy as np
    import torch

    if v is None or isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, str):
        return v if len(v) <= 80 else v[:77] + "..."
    if isinstance(v, torch.Tensor):
        d = {
            "T": "tensor",
            "shape": list(v.shape),
            "dtype": str(v.dtype).removeprefix("torch."),
            "device": str(v.device),
        }
        if v.device.type == "cpu" and v.numel():
            flat = v.detach().reshape(-1)
            d["preview"] = flat[:PREVIEW].tolist()
            d["numel"] = v.numel()
            if v.numel() > PREVIEW:
                d["tail"] = flat[-TAIL:].tolist()
        return d
    if isinstance(v, np.ndarray):
        flat = v.reshape(-1)
        d = {
            "T": "ndarray",
            "shape": list(v.shape),
            "dtype": str(v.dtype),
            "preview": flat[:PREVIEW].tolist(),
            "numel": int(v.size),
        }
        if v.size > PREVIEW:
            d["tail"] = flat[-TAIL:].tolist()
        return d
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, enum.Enum):
        return {"T": type(v).__name__, "value": v.name}
    name = type(v).__name__
    if depth and name.endswith("Config"):
        return {"T": name}
    if name == "TokenBuffer":
        seq = list(v)
        return {"T": name, "len": len(seq), "preview": seq[:PREVIEW]}
    if name == "SamplingParams":
        return {
            "T": name,
            "fields": {
                f: getattr(v, f, None)
                for f in ("max_tokens", "temperature", "top_p", "top_k", "ignore_eos")
            },
        }
    if isinstance(v, tuple) and hasattr(v, "_fields") and depth < MAX_DEPTH:
        return {"T": name, "fields": {f: summarize(getattr(v, f), depth + 1) for f in v._fields}}
    if depth >= MAX_DEPTH:
        return (
            {"T": type(v).__name__, "len": len(v)}
            if hasattr(v, "__len__")
            else {"T": type(v).__name__}
        )
    if isinstance(v, dict):
        items = list(v.items())
        return {
            "T": "dict",
            "len": len(v),
            "items": {str(k): summarize(x, depth + 1) for k, x in items[:12]},
        }
    if isinstance(v, (list, tuple, set, frozenset)):
        seq = list(v)
        d = {"T": type(v).__name__, "len": len(seq)}
        if seq and all(isinstance(x, (int, float, str, bool)) or x is None for x in seq):
            d["preview"] = seq[:PREVIEW]
        else:
            d["items"] = [summarize(x, depth + 1) for x in seq[:6]]
        return d
    fields = None
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        fields = [f.name for f in dataclasses.fields(v)]
    elif hasattr(type(v), "__struct_fields__"):
        fields = list(type(v).__struct_fields__)
    elif type(v).__name__ in (
        "Request",
        "RequestOutput",
        "CompletionOutput",
        "KVCacheBlocks",
        "FutureWrapper",
        "AsyncOutputFuture",
    ):
        fields = [k for k in vars(v) if not k.startswith("_")][:40]
    if fields is not None:
        return {
            "T": type(v).__name__,
            "fields": {f: summarize(getattr(v, f, None), depth + 1) for f in fields},
        }
    if type(v).__name__ == "CpuGpuBuffer":
        return {"T": "CpuGpuBuffer", "np": summarize(getattr(v, "np", None), depth + 1)}
    return {"T": type(v).__name__}


class Recorder:
    def __init__(self, steps):
        self.events = []
        self.stack = []
        self.on = False
        self.step = 0
        self.in_step = 0
        self.steps = steps
        self.t0 = time.perf_counter()

    def keep(self):
        return self.on and (self.steps is None or self.step in self.steps)

    def wrap(self, name, fn, probe):
        rec = self

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if name == "OfflineInferenceMixin._run_completion":
                rec.on = True
            if name in STEP_FNS and rec.on and not rec.in_step:
                rec.step += 1
            if name in STEP_FNS:
                rec.in_step += 1
                try:
                    return rec._call(name, fn, probe, args, kwargs)
                finally:
                    rec.in_step -= 1
            return rec._call(name, fn, probe, args, kwargs)

        return wrapper

    def _call(self, name, fn, probe, args, kwargs):
        if not self.keep():
            return fn(*args, **kwargs)
        ev = {
            "id": len(self.events),
            "fn": name,
            "step": self.step,
            "depth": len(self.stack),
            "parent": self.stack[-1] if self.stack else None,
        }
        self.events.append(ev)
        try:
            bound = inspect.signature(fn).bind(*args, **kwargs)
            ev["args"] = {k: summarize(x) for k, x in bound.arguments.items() if k not in ARG_SKIP}
        except Exception as e:  # noqa: BLE001
            ev["args_error"] = repr(e)
        if probe is not None and args:
            ev["probe_in"] = summarize(probe(args[0]))
        self.stack.append(ev["id"])
        t = time.perf_counter()
        try:
            out = fn(*args, **kwargs)
        finally:
            self.stack.pop()
            ev["t_ms"] = round((t - self.t0) * 1e3, 3)
            ev["dur_ms"] = round((time.perf_counter() - t) * 1e3, 3)
        ev["ret"] = summarize(out)
        if probe is not None and args:
            ev["probe_out"] = summarize(probe(args[0]))
        return out

    def install(self):
        missing = []
        for mod_name, qual, probe in TARGETS:
            try:
                mod = importlib.import_module(mod_name)
                owner, attr = mod, qual
                if "." in qual:
                    cls_name, attr = qual.split(".")
                    owner = getattr(mod, cls_name)
                fn = owner.__dict__[attr] if isinstance(owner, type) else getattr(owner, attr)
                setattr(owner, attr, self.wrap(qual, fn, probe))
            except (ImportError, AttributeError, KeyError) as e:
                missing.append(f"{mod_name}:{qual} ({e!r})")
        return missing


def parse_steps(s):
    if not s:
        return None
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--steps", default=None, help="engine steps to keep, e.g. 1-6,30 (default: all)")
    p.add_argument("script")
    p.add_argument("script_args", nargs=argparse.REMAINDER)
    a = p.parse_args()
    rec = Recorder(parse_steps(a.steps))
    missing = rec.install()
    for m in missing:
        print(f"[record] not wrapped: {m}", file=sys.stderr)
    sys.argv = [a.script, *a.script_args]
    try:
        runpy.run_path(a.script, run_name="__main__")
    finally:
        with open(a.out, "w") as f:
            json.dump(
                {
                    "argv": sys.argv,
                    "not_wrapped": missing,
                    "num_steps": rec.step,
                    "events": rec.events,
                },
                f,
                default=str,
            )
        print(f"[record] {len(rec.events)} events, {rec.step} steps -> {a.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
