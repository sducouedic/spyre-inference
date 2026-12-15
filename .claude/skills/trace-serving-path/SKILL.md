---
name: trace-serving-path
description: Record what each function of the vLLM serving path (LLM.generate -> engine core -> scheduler -> executor -> worker -> model runner -> model -> sampler -> output processor) receives and returns during a real offline run on Spyre, without editing the source, as one JSON trace per run. Use when building or refreshing a code-trace page, or to answer "what does X hand Y in a mixed/decode step" from real values instead of breakpoints or prints.
---

# Trace the serving path

`record.py` (next to this file) wraps the functions in its `TARGETS` list from the outside, runs a script in-process
with `VLLM_ENABLE_V1_MULTIPROCESSING=0`, and writes every call made inside `LLM.generate` (warmup excluded) as an event:
`fn`, engine `step`, `depth`, `parent`, `args`, `ret`, `dur_ms`, and the `probe_in`/`probe_out` of `self` where a
target has a probe (scheduler queue lengths and free KV blocks, the engine config).

```bash
source ~/spyre-libs/env.sh   # when the image's RPMs differ from spyre-rpms.lock (CLAUDE.md)
uv run --no-sync python .claude/skills/trace-serving-path/record.py --out trace.json [--steps 1-4,30] -- \
  examples/offline_inference/torch_spyre_inference.py --max-num-batched-tokens 128 --max-num-seqs 8 --num-prompts 5
```

- **Add a function:** append `(module, "Class.method" or "function", probe or None)` to `TARGETS`. Wrap the class
  that defines the method (`Class.__dict__`), and the subclass too when it overrides it. A function imported by name
  into another module is wrapped where it is used (`dispatch_cg_and_sync_dp` in `gpu.model_runner`).
- **Values are summaries**, never dumps: tensors give shape/dtype/device and, on the host only, the first 24 values;
  containers their length and first items; dataclasses and msgspec structs their fields, three levels deep. Device
  tensors are not copied back, so the run's numerics and timing are not touched beyond the wrapper's overhead.
- **Inside a compiled block** the wrapper sees only the block's inputs and outputs; trace inside the model on an
  `--enforce-eager` run, and say so on the page.
- Wrapping cannot see a local in the middle of a function: for that, add the function that computes it, or add a
  temporary print in your worktree, run, and remove it yourself before committing (`git diff` of the source must be
  empty): prints are fine, as long as the owner never has to add or remove them.
- One Spyre process at a time (CLAUDE.md): never run this next to another Spyre-backed command.
