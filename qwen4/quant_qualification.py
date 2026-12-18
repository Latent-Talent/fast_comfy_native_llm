"""Real-weight projection tests, isolated from model inference and conversion.

The deterministic input probes are synthetic activations, not corpus-derived
activations or model-quality scores. No complete BF16 model is loaded. Each
sample is bounded to one actual expert or one compatible projection matrix.
"""
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter

from .convert_w3a8 import source_plan, estimate_plan, CORE, MTP_CORE, _int8_quantize, _grouped_quantize
import re


def select_samples(records):
    experts = [r for r in records if r[-1].startswith("expert-") and CORE.match(r[2])]
    def layer(r):
        return int(re.search(r"\.layers\.(\d+)\.",r[2]).group(1))
    result=[]
    for suffix in ("gate_up_proj","down_proj"):
        matches=sorted((r for r in experts if suffix in r[2]),key=layer)
        for idx in sorted({0,len(matches)//2,len(matches)-1} if matches else set()):
            r=matches[idx]
            result.append((r,(r[3]["shape"][0]//2+idx)%r[3]["shape"][0]))
    # One dense projection plus the updated official MTP bank.
    dense=[r for r in records if r[-1]=="linear-int8" and r[3]["shape"][-1]%256==0]
    if dense:
        result.append((dense[len(dense)//2],None))
    draft=[r for r in records if r[-1].startswith("expert-") and MTP_CORE.match(r[2])]
    if draft:
        result.append((draft[0],0))
    return result


def _timing(fn, device, steps=6, rounds=3):
    import torch
    # First-call time includes any dispatch/compilation; steady events do not.
    torch.cuda.synchronize(device)
    start=perf_counter()
    output=fn()
    torch.cuda.synchronize(device)
    cold=perf_counter()-start
    times=[]
    stream=torch.cuda.current_stream(device)
    for _ in range(rounds):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record(stream)
        for _ in range(steps):
            fn()
        b.record(stream)
        b.synchronize()
        times.append(a.elapsed_time(b)/steps)
    return output,dict(first_call_seconds=cold,median_gpu_ms=median(times),gpu_ms=times)


def _error(actual, ref):
    import torch
    a=actual.float().reshape(-1)
    b=ref.float().reshape(-1)
    if not torch.isfinite(a).all().item() or not torch.isfinite(b).all().item():
        raise ValueError("Non-finite output in projection qualification")
    denom=b.norm().clamp_min(1e-30)
    return dict(relative_l2_pct=float((a-b).norm()/denom*100),
                cosine=float(torch.nn.functional.cosine_similarity(a[None],b[None]).item()),
                max_abs=float((a-b).abs().max().item()))


def _quantize(w,bits):
    import torch
    from comfy_kitchen.tensor import QuantizedTensor, AsymW4A8Int8Layout, TensorWiseINT8Layout
    if bits==8:
        parts,cfg,_=_int8_quantize(w.float())
        p=TensorWiseINT8Layout.Params(scale=parts["weight_scale"],orig_dtype=w.dtype,
            orig_shape=tuple(w.shape),is_weight=True,convrot=True,convrot_groupsize=cfg["convrot_groupsize"])
        return QuantizedTensor(parts["packed"],"TensorWiseINT8Layout",p),sum(t.nbytes for t in parts.values())
    parts,_=_grouped_quantize(w,bits)
    p=AsymW4A8Int8Layout.Params(scale=parts["weight_s_rel"],s_channel=parts["weight_s_channel"],
        codebook=parts.get("weight_codebook"),orig_dtype=w.dtype,orig_shape=tuple(w.shape),
        convrot_groupsize=256,group_size=16)
    return QuantizedTensor(parts["packed"],"AsymW4A8Int8Layout",p),sum(t.nbytes for t in parts.values())


def _mma_variant(weight):
    """Benchmark Kitchen's native packing on private, bounded probe storage.
    Production banks retain their native ComfyUI ownership; no runtime copy
    of the complete bank is created. Never mutate canonical bytes.
    """
    import torch
    from comfy_kitchen.tensor import QuantizedTensor
    if not callable(getattr(weight,"optimize_for_gemv",None)):
        return None,0.
    q,p=weight._qdata,weight._params
    storage=torch.empty(q.nbytes+p.scale.nbytes,dtype=torch.uint8,device=q.device)
    qcopy=storage[:q.nbytes].view(q.dtype).reshape_as(q)
    scale=storage[q.nbytes:].view(p.scale.dtype).reshape_as(p.scale)
    qcopy.copy_(q); scale.copy_(p.scale)
    private=QuantizedTensor(qcopy,weight._layout_cls,replace(p,scale=scale))
    torch.cuda.synchronize(q.device); start=perf_counter()
    packed=private.optimize_for_gemv(storage)
    torch.cuda.synchronize(q.device)
    return (packed,perf_counter()-start) if getattr(packed._params,"mma_packed",False) else (None,0.)


def qualification(source,device,checkpoint=lambda report:None,interrupt=lambda:None):
    import torch
    from safetensors import safe_open
    from .kernel_errors import fatal_cuda_error
    records=source_plan(Path(source),True,True,True)
    report=dict(status="running",source=str(source),source_inventory=estimate_plan(records),
                synthetic_activations=True,results=[],
                note="Projection-level tests only. First-call and warmed CUDA timings; no model-quality claim.")
    dtype=torch.float16 if torch.cuda.get_device_capability(device)<(8,0) else torch.bfloat16
    with torch.inference_mode():
        for (path,_,name,meta,mode),expert in select_samples(records):
            interrupt()
            with safe_open(str(path),framework="pt",device="cpu") as reader:
                sl=reader.get_slice(name)
                original=(sl[expert:expert+1][0] if expert is not None else reader.get_tensor(name))
                # Real source weights, with the dtype used by runtime.
                w=original.to(device=device,dtype=dtype)
            del original
            n,k=w.shape
            gen=torch.Generator(device="cpu").manual_seed(42)
            # Fixed random and sparse/outlier probes, identical across formats.
            x=torch.randn((512,k),generator=gen,dtype=torch.float32)
            x[::7,::17]*=4
            x=x.to(device=device,dtype=dtype)
            refs={}
            baselines={}
            for m in (1,2,16,128,512):
                ref=torch.nn.functional.linear(x[:m].float(),w.float())
                refs[m]=ref
                y,timing=_timing(lambda m=m:torch.nn.functional.linear(x[:m],w),device)
                baselines[m]=dict(**timing,**_error(y,ref))
            for bits in (3,4,5,6,8):
                interrupt()
                row=dict(tensor=name,expert=expert,shape=[n,k],bits=bits,mode=mode,status="running")
                report["results"].append(row)
                checkpoint(report)
                qt=packed=None
                try:
                    torch.cuda.synchronize(device); start=perf_counter()
                    qt,size=_quantize(w,bits)
                    torch.cuda.synchronize(device)
                    row.update(storage_bytes=size,conversion_seconds=perf_counter()-start,
                               weight_error=_error(qt.dequantize(),w),baseline=baselines,canonical={},mma={})
                    if bits<8:
                        try:
                            packed,pack_seconds=_mma_variant(qt)
                            row["mma_pack_seconds"]=pack_seconds
                        except Exception as exc:
                            if fatal_cuda_error(exc):
                                raise
                            row["mma_error"]=str(exc)
                    for m,ref in refs.items():
                        interrupt()
                        y,timing=_timing(lambda m=m:torch.nn.functional.linear(x[:m],qt),device)
                        row["canonical"][m]={**timing,**_error(y,ref)}
                        if packed is not None:
                            try:
                                z,ptiming=_timing(lambda m=m:torch.nn.functional.linear(x[:m],packed),device)
                                row["mma"][m]={**ptiming,**_error(z,ref),"packed_vs_canonical":_error(z,y)}
                            except Exception as exc:
                                if fatal_cuda_error(exc):
                                    raise
                                row["mma_error"]=str(exc)
                                packed=None
                    row["status"]="ok"
                except Exception as exc:
                    row.update(status="error",error=str(exc))
                    checkpoint(report)
                    if fatal_cuda_error(exc):
                        raise
                finally:
                    del qt,packed
                checkpoint(report)
            # Distinct activation formats: bounded projection experiments,
            # not claims of full-checkpoint or MoE runtime support.
            if expert is None:
                from comfy_kitchen import tensor as kt
                capability=torch.cuda.get_device_capability(device)
                for label,layout,min_cc in (
                    ("W4A4-ConvRot","TensorCoreConvRotW4A4Layout",(7,5)),
                    ("FP8","TensorCoreFP8Layout",(8,9)),
                    ("NVFP4","TensorCoreNVFP4Layout",(10,0)),
                    ("MXFP8","TensorCoreMXFP8Layout",(10,0)),
                ):
                    row=dict(tensor=name,shape=[n,k],format=label,scope="projection_only",status="running")
                    report["results"].append(row)
                    checkpoint(report)
                    if capability<min_cc or not hasattr(kt,layout):
                        row.update(status="skipped",reason="Layout or hardware capability unavailable")
                        checkpoint(report)
                        continue
                    try:
                        torch.cuda.synchronize(device)
                        start=perf_counter()
                        alt=kt.QuantizedTensor.from_float(w,layout)
                        torch.cuda.synchronize(device)
                        params=vars(alt._params)
                        row.update(storage_bytes=alt._qdata.nbytes+sum(t.nbytes for t in params.values() if isinstance(t,torch.Tensor)),
                                   conversion_seconds=perf_counter()-start,
                                   weight_error=_error(alt.dequantize(),w),baseline=baselines,canonical={})
                        for m,ref in refs.items():
                            y,timing=_timing(lambda m=m:torch.nn.functional.linear(x[:m],alt),device)
                            row["canonical"][m]={**timing,**_error(y,ref)}
                        row["status"]="ok"
                    except Exception as exc:
                        row.update(status="error",error=str(exc))
                        if fatal_cuda_error(exc):
                            checkpoint(report)
                            raise
                    finally:
                        alt=None
                        checkpoint(report)
            del w,x,refs
    report["status"]="completed" if all(r["status"] in ("ok","skipped") for r in report["results"]) else "completed_with_errors"
    checkpoint(report)
    return report
