"""Fixed one-click performance matrix. No user-controlled benchmark knobs.

Structural choices (memory backing, expert paging or execution) are separated
into workers. Request-local choices reuse one native CLIP. Process isolation
contains failed CUDA kernels and keeps completed stages in the report.
"""
from statistics import median

STARTUP = ("complete_lazy", "complete_mapped", "complete_paged", "complete_native_staged", "complete_allocator")
PERFORMANCE = ("complete_prefill", "complete_decode", "complete_speculation",
               "complete_sampled", "complete_scaling", "complete_vision")
DIAGNOSTICS = ("complete_parity", "complete_profile", "complete_recovery")
SUITES = ("complete_quantization", *STARTUP, *PERFORMANCE, *DIAGNOSTICS)
# Explicitly not a full model-quality benchmark. Same-checkpoint token parity
# and projection-error probes are separate evidence.
UNMEASURED = {
    "bf16_model_quality": "Requires a separately executable original BF16 reference; projection probes are not task accuracy.",
    "prefix_cache": "Native continuation is not implemented; repeated prompt results do not imply prefix-state reuse.",
    "other_model_switch": "Recovery uses native eviction/re-admission of this LLM; a real image/video model must be tested separately.",
    "physical_cold_disk": "New processes do not flush the OS filesystem cache.",
    "multi_gpu": "This suite uses one ComfyUI-selected RTX device."
}


def matrix(suite):
    ordinary = dict(mtp_override="off")
    eager = dict(decode_engine="eager", decode_qsa_graph=False, decode_direct=False,
                 decode_deltanet="reference", decode_fast_sampling=False,
                 decode_fast_ple=False, decode_shared_quant="native")
    plain = dict(prefill_gemm="baseline", prefill_pipeline=False, prefill_shared_quant=False,
                 prefill_deltanet="reference")
    if suite in STARTUP:
        return [("adaptive", ordinary)]
    if suite == "complete_prefill":
        return [("prefill_reference", {**ordinary, **plain, "prefill_chunk_size":256}),
                ("prefill_256", {**ordinary,"prefill_chunk_size":256}),
                ("prefill_512", {**ordinary,"prefill_chunk_size":512}),
                ("prefill_1024", {**ordinary,"prefill_chunk_size":1024}),
                ("no_pipeline", {**ordinary,"prefill_pipeline":False}),
                ("no_shared_quant", {**ordinary,"prefill_shared_quant":False}),
                ("reference_delta", {**ordinary,"prefill_deltanet":"reference"}),
                ("fresh_ple_rows", {**ordinary,"prefill_row_cache":"bypass"})]
    if suite == "complete_decode":
        return [("adaptive", ordinary), ("eager_reference", {**ordinary,**eager}),
                ("allocation_only", {**ordinary,"decode_engine":"allocations","decode_qsa_graph":False}),
                ("graph_4", {**ordinary,"decode_engine":"graph","decode_graph_group_size":4,"decode_qsa_graph":True}),
                ("graph_8", {**ordinary,"decode_engine":"graph","decode_graph_group_size":8,"decode_qsa_graph":True}),
                ("graph_without_qsa", {**ordinary,"decode_engine":"graph","decode_qsa_graph":False}),
                ("no_fast_sampling", {**ordinary,"decode_fast_sampling":False}),
                ("no_fast_ple", {**ordinary,"decode_fast_ple":False}),
                ("resident_kv", {**ordinary,"cache_mode":"resident"}),
                ("preallocated_kv", {**ordinary,"cache_mode":"preallocated"}),
                ("paged_kv", {**ordinary,"cache_mode":"paged"}),
                ("native_projection", {**ordinary,"decode_shared_quant":"native"})]
    if suite in ("complete_speculation","complete_sampled","complete_vision"):
        values = [("ordinary", ordinary), ("pair_legacy", {"mtp_override":"2"}),
                  ("pair_ple", {"mtp_override":"2_graph_ple_stage"}),
                  ("pair_deferred", {"mtp_override":"2_graph_ple_deferred"})]
        if suite == "complete_speculation":
            values += [("block4", {"mtp_override":"block4"}),("block8",{"mtp_override":"block8"})]
        return values
    if suite == "complete_scaling":
        return [("adaptive",ordinary)]
    if suite == "complete_parity":
        return [("eager_reference",{**ordinary,**eager,**plain}),
                ("optimized",ordinary),
                ("graph", {**ordinary,"decode_engine":"graph","decode_qsa_graph":True,
                           "decode_graph_group_size":4})]
    if suite == "complete_profile":
        return [("prefill_profile",{**ordinary,"profile_prefill":True}),
                ("decode_profile",{**ordinary,**eager,"profile_decode":True})]
    if suite == "complete_recovery":
        return [("adaptive",ordinary)]
    raise ValueError(f"No inference matrix for {suite}")


def structural(base, suite):
    settings = dict(base)
    if suite == "complete_lazy":
        settings["host_embedding_mode"] = "lazy"
    elif suite == "complete_mapped":
        settings["host_embedding_mode"] = "mapped"
    elif suite == "complete_paged":
        settings.update(expert_page_size=min(settings["expert_page_size"],32),
                        host_embedding_mode="lazy")
    elif suite == "complete_native_staged":
        settings.update(expert_execution="staged", hyper_fusion=False,
                        ple_batch_lookup=False, ple_convolution="reference")
    return settings


def plan(primary):
    if primary not in ("cudaMallocAsync","native"):
        primary = "cudaMallocAsync"
    other = "native" if primary=="cudaMallocAsync" else "cudaMallocAsync"
    lengths = {
        "complete_quantization": 32, "complete_prefill": 16,
        "complete_decode": 160, "complete_speculation": 192,
        "complete_sampled": 128, "complete_scaling": 96, "complete_vision": 96,
        "complete_parity": 24, "complete_profile": 16, "complete_recovery": 96
    }
    return [dict(suite=s, allocator=other if s=="complete_allocator" else primary,
                 max_new_tokens=lengths.get(s,96),
                 repeats=2 if s in ("complete_decode","complete_speculation") else 1,
                 timeout_minutes=90 if s in ("complete_prefill","complete_scaling","complete_speculation") else 45)
            for s in SUITES]


def contexts(suite):
    # Paragraph counts, not claimed token counts. Worker logs actual token IDs.
    if suite=="complete_prefill":
        return (("medium",64),("long",256))
    if suite=="complete_scaling":
        return (("short",0),("medium",64),("long",256),("extended",512))
    if suite=="complete_speculation":
        return (("short",0),("medium",64))
    return (("short",0),)


def schedule(suite, repeats, seed):
    import random
    entries=matrix(suite)
    if suite=="complete_parity":
        for n,cfg in entries:
            yield n,cfg,1,"diagnostic"
        return
    if suite=="complete_profile":
        for n,cfg in entries:
            yield n,cfg,1,"diagnostic"
        return
    if suite=="complete_recovery":
        yield "adaptive",entries[0][1],0,"warmup"
        yield "adaptive",entries[0][1],1,"measured"
        yield "adaptive",entries[0][1],1,"recovery"
        return
    if suite in STARTUP:
        # A true first request in a new worker, then a warm repeat.
        yield "adaptive",entries[0][1],1,"cold"
        yield "adaptive",entries[0][1],1,"measured"
        return
    if suite=="complete_scaling":
        yield entries[0][0],entries[0][1],1,"measured"
        return
    rng=random.Random(seed)
    order=list(entries); rng.shuffle(order)
    for n,cfg in order:
        yield n,cfg,0,"warmup"
    for i in range(1,repeats+1):
        order=list(entries[1:]); rng.shuffle(order)
        if i==1:
            order.insert(0,entries[0])
        else:
            order.append(entries[0]); rng.shuffle(order)
        for n,cfg in order:
            yield n,cfg,i,"measured"


def planned_runs(job, seed):
    if job["suite"]=="complete_quantization":
        return 1
    return len(contexts(job["suite"])) * len(list(schedule(job["suite"],job["repeats"],seed)))


def recommendations(workers):
    """Rank only successful, matched measured cases; never suggest a fallback
    that silently substituted ordinary decode for requested speculation.
    Report quality separately and avoid auto-promoting unverified choices.
    """
    groups={}
    failures=[]
    parity=[]
    bottlenecks=[]
    for worker in workers:
        suite=worker["suite"]
        for row in worker.get("result",{}).get("runs",[]):
            if row.get("status")!="ok":
                failures.append(dict(suite=suite,case=row.get("case"),status=row.get("status"),
                                     error=str(row.get("error",""))[-1500:]))
                continue
            if suite=="complete_parity":
                parity.append(dict(case=row["case"],match=row.get("exact_match_to_eager_reference"),
                                   logits=row.get("logit_comparison")))
            if suite=="complete_profile":
                bottlenecks.append(dict(case=row["case"],profiles=row.get("phase_profiles"),
                                        steady=row.get("steady_token_phases")))
            if row.get("phase")!="measured":
                continue
            key=(suite,worker["allocator"],row["context"],row.get("prompt_sha256"),row["case"])
            groups.setdefault(key,[]).append(row)
        if worker.get("status") not in ("ok","running"):
            failures.append(dict(suite=suite,status=worker.get("status"),error=worker.get("log_tail","")[-1500:]))
    ranked={}
    for (suite,allocator,context,prompt,case),rows in groups.items():
        relevant=rows[0].get("settings",{}).get("mtp_override","off")
        if relevant!="off" and not all(r.get("mtp_active") or r.get("block_speculation") for r in rows):
            continue
        # A short EOS can artificially favor a variant that emitted fewer tokens.
        counts={r.get("generated_tokens") for r in rows}
        if len(counts)!=1 or None in counts:
            continue
        metric="prompt_processing_tokens_per_second" if suite=="complete_prefill" else "wall_tokens_per_second"
        values=[r.get(metric) for r in rows]
        if any(v is None or v<=0 for v in values):
            continue
        group=(suite,allocator,context,prompt,next(iter(counts)))
        ranked.setdefault(group,[]).append(dict(case=case,median=median(values),metric=metric,
          repeats=len(rows),settings=rows[0].get("settings",{}),token_match=all(r.get("exact_match_to_first_measured_case",False) for r in rows)))
    winners=[dict(suite=k[0],allocator=k[1],context=k[2],prompt_sha256=k[3],generated_tokens=k[4],
                  candidates=sorted(rows,key=lambda r:r["median"],reverse=True))
             for k,rows in ranked.items()]
    return dict(ranked_candidates=winners, failures=failures, parity=parity,
                bottleneck_profiles=bottlenecks, unmeasured=UNMEASURED,
                policy="Timing candidates are provisional; require same-prompt correctness and actual optimized dispatch before promotion.")
