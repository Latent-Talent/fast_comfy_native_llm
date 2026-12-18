"""Portable RTX defaults: policy only, never reserves or owns GPU memory.

ComfyUI's native patcher remains the authority at admission. A capacity estimate
cannot guarantee residency; it merely selects scratch-efficient algorithms and
expert-bank granularity before constructing a model.
"""
from .memory import GIB


def hardware_policy(capability, total_bytes, memory_plan, dynamic=True):
    """Pure policy, independently testable on machines without CUDA."""
    cc = tuple(capability)
    total = int(total_bytes)
    text = int(memory_plan.get("text_weights_bytes", 0))
    mtp = int(memory_plan.get("mtp_bytes", 0))
    # Leave room for CUDA context, activations, recurrent and attention state.
    headroom = max(1024 << 20, total // 8)
    usable = max(0, total - headroom)
    known = total > 0 and text > 0
    coverage = min(1., usable / text) if known else 0.
    full = known and text <= usable
    draft = mtp > 0 and text + mtp <= usable
    if full:
        page, chunk = 256, 1024 if usable - text >= 2 * GIB else 512
    elif coverage >= .65:
        page, chunk = 64, 256
    elif coverage >= .35:
        page, chunk = 32, 128
    else:
        page, chunk = 16, 128
    if cc < (8, 0):
        chunk = min(chunk, 256)
    fast = dynamic and full and cc >= (8, 0)
    return dict(compute_capability=list(cc), total_bytes=total,
                estimated_weight_capacity_bytes=usable, headroom_bytes=headroom,
                text_weight_bytes=text, mtp_bytes=mtp, estimated_coverage=coverage,
                estimated_full_text_fit=full, estimated_mtp_fit=draft,
                expert_page_size=page, prefill_chunk_size=chunk,
                graph_candidate=fast, fast_mtp_candidate=fast and draft,
                compute_dtype="float16" if cc < (8, 0) else "bfloat16",
                native_dynamic=dynamic)


def settings_for_device(policy):
    from .loader_settings import stock_performance_settings
    settings = stock_performance_settings()
    settings.update(expert_page_size=policy["expert_page_size"],
                    prefill_chunk_size=policy["prefill_chunk_size"])
    if not policy["graph_candidate"]:
        # Demand-paged banks cannot safely be assumed resident in capture.
        # Prefer no graph setup and smaller packed expert transfers.
        settings.update(decode_engine="eager", decode_qsa_graph=False,
                        decode_graph_group_size=1, decode_direct=False,
                        cache_mode="resident", decode_deltanet="reference",
                        prefill_gemm="baseline", prefill_pipeline=False,
                        prefill_shared_quant=False, prefill_deltanet="reference",
                        decode_fast_sampling=False, decode_fast_ple=False)
    return settings
