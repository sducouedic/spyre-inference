"""Render the serving-path page of a code-trace effort from a record.py trace.

    python render.py trace.json page.html --steps 1,3,6,20 --spyre-sha <sha> --vllm-sha <sha>

Fills the page's <!-- trace:timeline --> and <!-- trace:tabs --> blocks in place; the rest of the
page is hand-written.

Every value on the page comes from the trace; the glosses (a few words per row) are in HOPS below.
"""

import argparse
import html
import json
from pathlib import Path

VLLM = "https://github.com/vllm-project/vllm/blob/{sha}/vllm/{path}#L{line}"
SPYRE = "https://github.com/torch-spyre/spyre-inference/blob/{sha}/spyre_inference/{path}#L{line}"

# fn -> (repo, path, line, short label, what goes in / out)
CODE = {
    "LLMEngine.step": (
        "v",
        "v1/engine/llm_engine.py",
        319,
        "LLMEngine.step",
        "one engine step for the offline loop",
    ),
    "InprocClient.get_output": (
        "v",
        "v1/engine/core_client.py",
        424,
        "InprocClient.get_output",
        "in-process engine core: calls step() directly",
    ),
    "EngineCore.step": (
        "v",
        "v1/engine/core.py",
        713,
        "EngineCore.step",
        "schedule → execute → sample → update",
    ),
    "TorchSpyreScheduler.schedule": (
        "s",
        "v1/core/scheduler.py",
        52,
        "TorchSpyreScheduler.schedule",
        "caps prefilling seqs, then upstream schedule()",
    ),
    "Scheduler.schedule": (
        "v",
        "v1/core/sched/scheduler.py",
        716,
        "Scheduler.schedule",
        "token budget → SchedulerOutput",
    ),
    "KVCacheManager.get_computed_blocks": (
        "v",
        "v1/core/kv_cache_manager.py",
        288,
        "KVCacheManager.get_computed_blocks",
        "prefix-cache lookup for a new request",
    ),
    "KVCacheManager.allocate_slots": (
        "v",
        "v1/core/kv_cache_manager.py",
        401,
        "KVCacheManager.allocate_slots",
        "pages for this step's tokens",
    ),
    "UniProcExecutor.execute_model": (
        "v",
        "v1/executor/uniproc_executor.py",
        119,
        "UniProcExecutor.execute_model",
        "SchedulerOutput → worker, returns a Future",
    ),
    "Worker.execute_model": (
        "v",
        "v1/worker/gpu_worker.py",
        1449,
        "SpyreWorkerV2.execute_model",
        "inherited from upstream Worker",
    ),
    "GPUModelRunner.execute_model": (
        "v",
        "v1/worker/gpu/model_runner.py",
        1826,
        "SpyreModelRunnerV2.execute_model",
        "upstream MRV2 forward half",
    ),
    "GPUModelRunner.finish_requests": (
        "v",
        "v1/worker/gpu/model_runner.py",
        1255,
        "finish_requests",
        "drop finished req states",
    ),
    "GPUModelRunner.add_requests": (
        "v",
        "v1/worker/gpu/model_runner.py",
        1284,
        "add_requests",
        "new reqs → req-state slots",
    ),
    "SpyreModelRunnerV2.update_requests": (
        "s",
        "v1/worker/spyre/model_runner.py",
        98,
        "SpyreModelRunnerV2.update_requests",
        "cached reqs: new blocks",
    ),
    "GPUModelRunner.gather_batch_req_state": (
        "v",
        "v1/worker/gpu/model_runner.py",
        1376,
        "gather_batch_req_state",
        "per-req counts for the batch",
    ),
    "dispatch_cg_and_sync_dp": (
        "v",
        "v1/worker/gpu/dp_utils.py",
        232,
        "dispatch_cg_and_sync_dp",
        "token count → padded bucket",
    ),
    "GPUModelRunner.prepare_inputs": (
        "v",
        "v1/worker/gpu/model_runner.py",
        1458,
        "prepare_inputs",
        "flat token batch",
    ),
    "GPUModelRunner.prepare_attn": (
        "v",
        "v1/worker/gpu/model_runner.py",
        1665,
        "prepare_attn",
        "block tables + slot mapping",
    ),
    "DefaultModelState.prepare_attn": (
        "v",
        "v1/worker/gpu/model_states/default.py",
        166,
        "DefaultModelState.prepare_attn",
        "per-group metadata builders",
    ),
    "SpyreAttentionMetadataBuilder.build": (
        "s",
        "v1/attention/backends/spyre_attn.py",
        935,
        "SpyreAttentionMetadataBuilder.build",
        "once per step, read by every layer",
    ),
    "_SpyreModelWrapper.__call__": (
        "s",
        "v1/worker/spyre/model_wrapper.py",
        186,
        "_SpyreModelWrapper.__call__",
        "host inputs → model on spyre → hidden states",
    ),
    "GPUModelRunner.sample_tokens": (
        "v",
        "v1/worker/gpu/model_runner.py",
        2216,
        "sample_tokens",
        "second half: sample, build ModelRunnerOutput",
    ),
    "GPUModelRunner.sample": (
        "v",
        "v1/worker/gpu/model_runner.py",
        1703,
        "sample",
        "rows → logits → tokens",
    ),
    "_SpyreModelWrapper.compute_logits": (
        "s",
        "v1/worker/spyre/model_wrapper.py",
        241,
        "_SpyreModelWrapper.compute_logits",
        "LM head on spyre, logits to host",
    ),
    "GPUModelRunner.postprocess_sampled": (
        "v",
        "v1/worker/gpu/model_runner.py",
        1782,
        "postprocess_sampled",
        "write tokens back to req states",
    ),
    "UniProcExecutor.sample_tokens": (
        "v",
        "v1/executor/uniproc_executor.py",
        134,
        "UniProcExecutor.sample_tokens",
        "→ worker.sample_tokens",
    ),
    "Scheduler.update_from_output": (
        "v",
        "v1/core/sched/scheduler.py",
        2301,
        "Scheduler.update_from_output",
        "tokens → requests, stop checks, frees",
    ),
    "Scheduler._free_request": (
        "v",
        "v1/core/sched/scheduler.py",
        3170,
        "Scheduler._free_request",
        "finished request leaves",
    ),
    "OutputProcessor.process_outputs": (
        "v",
        "v1/engine/output_processor.py",
        731,
        "OutputProcessor.process_outputs",
        "detokenize, finished → RequestOutput",
    ),
}

# Rows shown per hop: (path into the event, label, gloss, real-length path or None). A path is
# dotted keys into the event ("ret.input_ids" looks through "fields"/"items" wrappers on its own).
HOPS = [
    (
        "TorchSpyreScheduler.schedule",
        [
            ("probe_in", "queues before", "self.waiting / running / free KV pages", None),
            ("ret.num_scheduled_tokens", "num_scheduled_tokens", "req → tokens this step", None),
            (
                "ret.total_num_scheduled_tokens",
                "total_num_scheduled_tokens",
                "≤ max_num_batched_tokens",
                None,
            ),
            ("ret.scheduled_new_reqs", "scheduled_new_reqs", "first time on the worker", None),
            ("ret.scheduled_cached_reqs.req_ids", "cached.req_ids", "already on the worker", None),
            (
                "ret.scheduled_cached_reqs.num_computed_tokens",
                "cached.num_computed_tokens",
                "tokens already in KV",
                None,
            ),
            (
                "ret.scheduled_cached_reqs.new_block_ids",
                "cached.new_block_ids",
                "pages added this step (None = none)",
                None,
            ),
            (
                "ret.finished_req_ids",
                "finished_req_ids",
                "finished last step: the worker frees them",
                None,
            ),
            ("probe_out", "queues after", "", None),
        ],
    ),
    (
        "KVCacheManager.allocate_slots",
        [
            ("args.request.request_id", "request", "", None),
            ("args.num_new_tokens", "num_new_tokens", "", None),
            ("ret", "→ new blocks", "empty = still fits its last page", None),
        ],
    ),
    (
        "GPUModelRunner.gather_batch_req_state",
        [
            ("ret.0", "BatchReqState", "per-req counts, batch order", None),
        ],
    ),
    (
        "dispatch_cg_and_sync_dp",
        [
            ("args.num_tokens", "num_tokens in", "real tokens", None),
            (
                "ret.0",
                "→ BatchExecutionDescriptor",
                "num_tokens = padded bucket the model runs",
                None,
            ),
        ],
    ),
    (
        "GPUModelRunner.prepare_inputs",
        [
            ("ret.req_ids", "req_ids", "batch order", None),
            ("ret.idx_mapping", "idx_mapping", "batch row → req-state slot", None),
            ("ret.num_scheduled_tokens", "num_scheduled_tokens", "query length per req", None),
            ("ret.query_start_loc", "query_start_loc", "cumulative query rows", None),
            ("ret.num_computed_tokens_np", "num_computed_tokens", "context already in KV", None),
            ("ret.seq_lens", "seq_lens", "context + this step", None),
            ("ret.is_prefilling_np", "is_prefilling", "", None),
            ("ret.num_tokens", "num_tokens", "real flat tokens", None),
            (
                "ret.num_tokens_after_padding",
                "num_tokens_after_padding",
                "rows the model runs",
                None,
            ),
            ("ret.input_ids", "input_ids", "flat tokens, padded", "ret.num_tokens"),
            ("ret.positions", "positions", "absolute position per token", "ret.num_tokens"),
            ("ret.is_padding", "is_padding", "", "ret.num_tokens"),
            (
                "ret.logits_indices",
                "logits_indices",
                "rows that get sampled: each req's last token",
                None,
            ),
        ],
    ),
    (
        "GPUModelRunner.prepare_attn",
        [
            (
                "ret.0.0",
                "block_tables[0]",
                "req → physical pages, flat: row i starts at i×16",
                None,
            ),
            ("ret.1", "slot_mappings", "token → page×128+offset, −1 = padding", None),
        ],
    ),
    (
        "SpyreAttentionMetadataBuilder.build",
        [
            ("ret.num_decode_seqs", "num_decode_seqs", "", None),
            ("ret.aligned_query_lens", "aligned_query_lens", "per-seq query bucket", None),
            ("ret.padded_num_blocks", "padded_num_blocks", "per-seq pages walked", None),
        ],
    ),
    (
        "_SpyreModelWrapper.__call__",
        [
            ("args.kwargs.input_ids", "input_ids", "host → spyre", None),
            ("ret", "→ hidden_states", "stays on device", None),
        ],
    ),
    (
        "_SpyreModelWrapper.compute_logits",
        [
            ("args.hidden_states", "hidden_states", "rows at logits_indices", None),
            ("ret", "→ logits", "vocab 49159, back on host", None),
        ],
    ),
    (
        "GPUModelRunner.sample",
        [
            ("ret.0.sampled_token_ids", "sampled_token_ids", "greedy, temperature 0", None),
        ],
    ),
    (
        "UniProcExecutor.sample_tokens",
        [
            ("ret", "→ ModelRunnerOutput", "what the scheduler gets back", None),
        ],
    ),
    (
        "Scheduler.update_from_output",
        [
            (
                "ret.0.outputs",
                "EngineCoreOutputs.outputs",
                "one per req; finish_reason 1 = LENGTH (max_tokens)",
                None,
            ),
            ("probe_out", "queues after", "", None),
        ],
    ),
    (
        "Scheduler._free_request",
        [
            ("args.request.request_id", "request", "", None),
            (
                "args.request.num_computed_tokens",
                "num_computed_tokens",
                "prompt + output − 1",
                None,
            ),
        ],
    ),
    (
        "OutputProcessor.process_outputs",
        [
            (
                "ret.request_outputs",
                "→ request_outputs",
                "finished requests only (offline: FINAL_ONLY)",
                None,
            ),
        ],
    ),
]

GROUPS = [
    (
        "sched",
        "Engine core → scheduler",
        ["TorchSpyreScheduler.schedule", "KVCacheManager.allocate_slots"],
    ),
    (
        "runner",
        "Executor → worker → runner: execute_model",
        [
            "GPUModelRunner.gather_batch_req_state",
            "dispatch_cg_and_sync_dp",
            "GPUModelRunner.prepare_inputs",
            "GPUModelRunner.prepare_attn",
            "SpyreAttentionMetadataBuilder.build",
            "_SpyreModelWrapper.__call__",
        ],
    ),
    (
        "sample",
        "Runner: sample_tokens",
        [
            "_SpyreModelWrapper.compute_logits",
            "GPUModelRunner.sample",
            "UniProcExecutor.sample_tokens",
        ],
    ),
    (
        "update",
        "Scheduler.update_from_output → output processor",
        [
            "Scheduler.update_from_output",
            "Scheduler._free_request",
            "OutputProcessor.process_outputs",
        ],
    ),
]

E = html.escape


class Ctx:
    def __init__(self, trace, a):
        self.ev = trace["events"]
        self.a = a
        self.by_step = {}
        for e in self.ev:
            self.by_step.setdefault(e["step"], []).append(e)
        rids = []
        for e in self.ev:
            if e["fn"] == "EngineCore.add_request":
                rid = get(e, "args.request.request_id")
                if rid and rid not in rids:
                    rids.append(rid)
        self.rid = {r: f"r{i}" for i, r in enumerate(rids)}

    def link(self, fn):
        repo, path, line, label, what = CODE[fn]
        url = (VLLM if repo == "v" else SPYRE).format(
            sha=self.a.vllm_sha if repo == "v" else self.a.spyre_sha, path=path, line=line
        )
        return url, label, what

    def short(self, s):
        return self.rid.get(s, s) if isinstance(s, str) else s


def unwrap(v):
    if isinstance(v, dict) and "T" in v:
        for k in ("fields", "items"):
            if k in v:
                return v[k]
    return v


def get(obj, path):
    cur = obj
    for key in path.split("."):
        cur = unwrap(cur)
        if isinstance(cur, dict):
            cur = cur.get(key)
        elif isinstance(cur, list) and key.isdigit():
            cur = cur[int(key)] if int(key) < len(cur) else None
        else:
            return None
        if cur is None:
            return None
    return cur


def nums(vals, real, ctx, pad_from=None):
    out = []
    for i, x in enumerate(vals):
        cls = "n"
        if real is not None and i >= real:
            cls += " pad"
        if x == -1 or x == -65504.0:
            cls += " neg"
        out.append(f'<span class="{cls}">{E(str(ctx.short(x)))}</span>')
    return ", ".join(out)


def chips(*xs):
    return "".join(f'<span class="chip">{E(str(x))}</span>' for x in xs if x is not None)


def render_value(v, ctx, real=None, depth=0):
    """(chips html, data html, sub-rows html)"""
    if v is None:
        return chips("None"), "", ""
    if isinstance(v, (bool, int, float, str)):
        return chips(type(v).__name__), f'<span class="n">{E(str(ctx.short(v)))}</span>', ""
    T = v.get("T")
    if T in ("tensor", "ndarray"):
        c = chips(f"({', '.join(map(str, v['shape']))})", v["dtype"], v.get("device"))
        prev = v.get("preview")
        if prev is None:
            return c, '<span class="muted">device tensor: shape only</span>', ""
        numel = v.get("numel", len(prev))
        data = "[" + nums(prev, real, ctx)
        if "tail" in v:
            tail_start = numel - len(v["tail"])
            r = None if real is None else max(real - tail_start, 0)
            data += (
                f', <span class="muted">… {numel - len(prev) - len(v["tail"])} more …</span> '
                + nums(v["tail"], r, ctx)
            )
        data += "]"
        bar = ""
        if real is not None and numel:
            pct = round(100 * min(real, numel) / numel)
            bar = f'<span class="bar" title="{real} real / {numel}"><i style="width:{pct}%"></i></span><span class="muted"> {real}/{numel} real</span>'  # noqa: E501
        return c, data + bar, ""
    if T in ("list", "tuple", "set", "frozenset") and "fields" not in v:
        c = chips(T, f"len {v['len']}")
        if "preview" in v:
            return c, "[" + nums(v["preview"], None, ctx) + "]", ""
        sub = "".join(
            render_row(f"[{i}]", "", x, ctx, depth + 1) for i, x in enumerate(v.get("items", []))
        )
        return c, "", sub
    if T == "dict":
        keys = list(v.get("items", {}))
        c = chips("dict", f"len {v['len']}")
        items = v.get("items", {})
        if items and all(not isinstance(x, dict) for x in items.values()):
            data = ", ".join(
                f'<span class="k">{E(str(ctx.short(k)))}</span>: <span class="n">{E(str(ctx.short(x)))}</span>'  # noqa: E501
                for k, x in items.items()
            )
            return c, "{" + data + "}", ""
        sub = "".join(
            render_row(str(ctx.short(k)), "", x, ctx, depth + 1) for k, x in items.items()
        )
        return c, "" if keys else "{}", sub
    if "fields" in v:
        f = v["fields"]
        if depth >= 2:
            return (
                chips(T),
                E(
                    ", ".join(
                        f"{k}={ctx.short(x)}"
                        for k, x in f.items()
                        if not isinstance(x, dict) and x is not None
                    )
                ),
                "",
            )
        sub = "".join(
            render_row("." + k, "", x, ctx, depth + 1)
            for k, x in f.items()
            if x is not None and k not in SKIP_FIELDS
        )
        none = [k for k, x in f.items() if x is None]
        if none:
            more = f" +{len(none) - 4} more" if len(none) > 4 else ""
            sub += f'<div class="vrow sub{depth + 1} none"><span class="name">None</span><span class="data muted">{E(", ".join(none[:4]) + more)}</span></div>'  # noqa: E501
        return chips(T), "", sub
    if "value" in v:
        return chips(T), f'<span class="n">{E(v["value"])}</span>', ""
    return chips(T), "", ""


SKIP_FIELDS = {
    "mm_features",
    "replay_start",
    "client_index",
    "priority",
    "arrival_time",
    "events",
    "kv_cache_report_mode",
    "num_output_placeholders",
    "num_stale_output_tokens",
    "drop_stale_output",
    "num_in_flight_tokens",
    "next_decode_eligible_step",
    "last_sched_seq",
    "spec_token_ids",
    "shared_prefix_boundary",
    "pool",
    "num_nans_in_logits",
    "engine_index",
    "timestamp",
    "prompt_logprobs_dict",
    "prompt_token_id_logprobs_dict",
}


def render_row(name, gloss, v, ctx, depth=0, real=None, rid=None):
    c, d, sub = render_value(v, ctx, real, depth)
    g = f' <span class="loc">{E(gloss)}</span>' if gloss else ""
    rid_attr = f' id="{rid}"' if rid else ""
    return (
        f'<div class="vrow sub{depth}"{rid_attr}><span class="name">{E(name)}{g}</span>'
        f'<span class="sig">{c}</span><span class="data">{d}</span></div>{sub}'
    )


def hop_block(ctx, step, fn, rows, events):
    url, label, what = ctx.link(fn)
    if not events:
        return ""
    out = []
    for n, e in enumerate(events):
        body = []
        for path, lab, gloss, real_path in rows:
            v = get(e, path)
            if v is None and get(e, path.rsplit(".", 1)[0] if "." in path else path) is None:
                continue
            real = get(e, real_path) if real_path else None
            body.append(
                render_row(
                    lab,
                    gloss,
                    v,
                    ctx,
                    real=real,
                    rid=f"s{step}-{slug(fn)}-{slug(lab)}{'-' + str(n) if n else ''}",
                )
            )
        many = f" #{n + 1}" if len(events) > 1 else ""
        out.append(
            f'<details class="fn" open id="s{step}-{slug(fn)}{"-" + str(n) if n else ""}"><summary><a href="{url}"><code>{E(label)}</code></a>{many}'  # noqa: E501
            f' <span class="loc">{E(what)}</span><span class="dur">{e["dur_ms"]:.2f} ms</span></summary>{"".join(body)}</details>'  # noqa: E501
        )
    return "".join(out)


def slug(s):
    return "".join(ch if ch.isalnum() else "-" for ch in s.lower()).strip("-")


def step_kind(ctx, step):
    d = {e["fn"]: e for e in ctx.by_step[step]}
    pi = get(d["GPUModelRunner.prepare_inputs"], "ret")
    pre = get(pi, "is_prefilling_np.preview") or []
    n = len(pre)
    p = sum(pre)
    if p and p == n:
        return f"{p} prefill"
    if p:
        return f"{n - p} decode + {p} prefill"
    return f"{n} decode"


def tab(ctx, step):
    evs = ctx.by_step[step]
    by = {}
    for e in evs:
        by.setdefault(e["fn"], []).append(e)
    d = {fn: es[0] for fn, es in by.items()}
    pi = d["GPUModelRunner.prepare_inputs"]
    nt, ntp = get(pi, "ret.num_tokens"), get(pi, "ret.num_tokens_after_padding")
    qlen = get(pi, "ret.num_scheduled_tokens.preview")
    reqs = [ctx.short(r) for r in get(pi, "ret.req_ids.preview")]
    sub = (
        f"step {step} · {len(reqs)} reqs ({', '.join(f'{r}:{q}' for r, q in zip(reqs, qlen))}) · {nt} tokens → "  # noqa: E501
        f"{ntp} rows · LLMEngine.step {d['LLMEngine.step']['dur_ms']:.1f} ms"
    )
    hops = dict(HOPS)
    body = []
    for gid, gtitle, fns in GROUPS:
        blocks = "".join(hop_block(ctx, step, fn, hops[fn], by.get(fn, [])) for fn in fns)
        body.append(f'<h3 id="s{step}-{gid}">{E(gtitle)}</h3>{blocks}')
    return sub, "".join(body)


def timeline(ctx, focus):
    steps = sorted(s for s in ctx.by_step if s)
    cells = {}
    finish = {}
    tok, pad = {}, {}
    for s in steps:
        d = {e["fn"]: e for e in ctx.by_step[s]}
        pi = get(d["GPUModelRunner.prepare_inputs"], "ret")
        ids = get(pi, "req_ids.preview")
        q = get(pi, "num_scheduled_tokens.preview")
        pre = get(pi, "is_prefilling_np.preview")
        tok[s], pad[s] = get(pi, "num_tokens"), get(pi, "num_tokens_after_padding")
        for r, n, p in zip(ids, q, pre):
            cells[(r, s)] = ("p" if p else "d", n)
        for o in get(d["Scheduler.update_from_output"], "ret.0.outputs") or []:
            if get(o, "finish_reason") is not None:
                finish[get(o, "request_id")] = s
    head = "".join(
        f'<th class="{"focus" if s in focus else ""}"><a href="#tab-{s}" onclick="return pickStep({s})">{s}</a></th>'  # noqa: E501
        if s in focus
        else f"<th>{s}</th>"
        for s in steps
    )
    rows = []
    for r, short in ctx.rid.items():
        tds = []
        for s in steps:
            k = cells.get((r, s))
            if not k:
                tds.append("<td></td>")
                continue
            kind, n = k
            mark = "✓" if finish.get(r) == s else (str(n) if kind == "p" else "")
            tds.append(
                f'<td class="{kind}{" fin" if finish.get(r) == s else ""}" title="{short} step {s}: {"prefill" if kind == "p" else "decode"} {n} tok">{mark}</td>'  # noqa: E501
            )
        rows.append(f'<tr><th class="rh" title="{E(r)}">{short}</th>{"".join(tds)}</tr>')
    rows.append(
        '<tr class="tot"><th class="rh">tokens</th>'
        + "".join(
            f'<td title="step {s}: {tok[s]} real, {pad[s]} rows">{tok[s]}</td>' for s in steps
        )
        + "</tr>"
    )
    rows.append(
        '<tr class="tot"><th class="rh">rows</th>'
        + "".join(
            f'<td class="{"padded" if pad[s] != tok[s] else ""}">{pad[s]}</td>' for s in steps
        )
        + "</tr>"
    )
    return f'<div class="tl-wrap"><table class="tl" id="timeline"><thead><tr><th class="rh">step</th>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'  # noqa: E501


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("out")
    p.add_argument("--steps", default="1,3,6,20", help="tabs: 20 or 20=label")
    p.add_argument("--spyre-sha", required=True)
    p.add_argument("--vllm-sha", required=True)
    a = p.parse_args()
    trace = json.loads(Path(a.trace).read_text())
    ctx = Ctx(trace, a)
    labels = dict((int(k), v) for k, _, v in (x.partition("=") for x in a.steps.split(",")))
    focus = list(labels)
    bar = "".join(
        f'<button {"class=on " if i == 0 else ""}onclick="switchTab(\'{s}\', this)" data-step="{s}">step {s} · {E(labels[s] or step_kind(ctx, s))}</button>'  # noqa: E501
        for i, s in enumerate(focus)
    )
    panels = []
    for i, s in enumerate(focus):
        sub, body = tab(ctx, s)
        panels.append(
            f'<div class="tab-panel{" on" if i == 0 else ""}" id="tab-{s}"><p class="sub">{E(sub)}</p>{body}</div>'  # noqa: E501
        )
    frag = {
        "timeline": timeline(ctx, focus),
        "tabs": f'<div class="tabs-bar" id="step-tabs">{bar}</div>{"".join(panels)}',
    }
    page = Path(a.out).read_text()
    for key, val in frag.items():
        start, end = f"<!-- trace:{key} -->", f"<!-- /trace:{key} -->"
        i, j = page.index(start) + len(start), page.index(end)
        page = page[:i] + val + page[j:]
    with open(a.out, "w") as f:
        f.write(page)


if __name__ == "__main__":
    main()
