import json
import os
import sys
import time

os.environ["VLLM_PLUGINS"] = "spyre_inference"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
sys.path.insert(0, os.path.dirname(__file__))
from recorder import Recorder  # noqa: E402

TARGET_STEP = int(os.environ.get("TRACE_STEP", "2"))
OUT = os.environ.get("TRACE_OUT", "trace.json")
MODEL = "ibm-ai-platform/micro-g3.3-8b-instruct-1b"

import vllm  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

from spyre_inference.v1.worker.spyre.model_runner import SpyreModelRunnerV2  # noqa: E402

rec = Recorder()
state = {"armed": False, "step": -1, "roots": [], "sched": None}
orig_exec = SpyreModelRunnerV2.execute_model
orig_sample = SpyreModelRunnerV2.sample_tokens


def execute_model(self, scheduler_output, *a, **kw):
    if not state["armed"] or kw.get("dummy_run"):
        return orig_exec(self, scheduler_output, *a, **kw)
    state["step"] += 1
    if state["step"] != TARGET_STEP:
        return orig_exec(self, scheduler_output, *a, **kw)
    rec.start()
    try:
        return orig_exec(self, scheduler_output, *a, **kw)
    finally:
        rec.stop()


def sample_tokens(self, grammar_output):
    if not state["armed"] or state["step"] != TARGET_STEP or state.get("sampled"):
        return orig_sample(self, grammar_output)
    state["sampled"] = True
    rec.start()
    try:
        return orig_sample(self, grammar_output)
    finally:
        rec.stop()


SpyreModelRunnerV2.execute_model = execute_model
SpyreModelRunnerV2.sample_tokens = sample_tokens

template = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request. Be polite in your response to the "
    "user.\n\n### Instruction:\n{}\n\n### Response:"
)
with open(os.path.join(os.path.dirname(__file__), "long_prompt.txt")) as f:
    long_instr = f.read().strip()
prompts = [
    "What are IBMs main businesses?",
    template.format("Provide instructions for preparing chicken soup."),
    template.format(long_instr),
]
llm = LLM(
    model=MODEL,
    tokenizer=MODEL,
    max_model_len=2048,
    max_num_seqs=4,
    max_num_batched_tokens=128,
    dtype="float16",
    enforce_eager=True,
)
sp = SamplingParams(max_tokens=6, temperature=0.0, ignore_eos=True)
state["armed"] = True
t0 = time.time()
outs = llm.generate(prompts, sp)
print("generate", time.time() - t0)
for o in outs:
    print(len(o.prompt_token_ids), o.outputs[0].token_ids)
meta = {
    "model": MODEL,
    "vllm": vllm.__version__,
    "step": TARGET_STEP,
    "prompts": prompts,
    "prompt_lens": [len(o.prompt_token_ids) for o in outs],
    "out_tokens": [list(o.outputs[0].token_ids) for o in outs],
    "llm": {
        "max_model_len": 2048,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 128,
        "dtype": "float16",
        "enforce_eager": True,
    },
    "sampling": {"max_tokens": 6, "temperature": 0.0, "ignore_eos": True},
}
for r in rec.frames:
    r.pop("_snap", None)
with open(OUT, "w") as f:
    json.dump({"meta": meta, "codes": rec.codes, "frames": rec.frames}, f)
print("frames", len(rec.frames), "codes", len(rec.codes))
