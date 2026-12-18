# Native Qwen4 performance program

## One queue action

Source: https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3
(the source model card identifies the BF16 checkpoint and updated MTP tensors).
Keep the complete source folder, including tokenizer, config, model code and
all shards, in `ComfyUI/models/LLM/Qwen4-35B-A3B-Uncensored-Heretic-v3`.

After restarting ComfyUI on this branch, add **Qwen4 Build and Benchmark
(Fixed)** from Native LLM API / Qwen4. Choose the source_folder dropdown or leave it on (use source_directory)
to use the typed path. The converter nodes offer the same dropdown.
Qwen4 Performance Suite (Fixed) also accepts [HF folder] entries in
clip_name and runs the build first. Only indexed, unquantized qwen4_moe
folders under models/LLM are listed. Refresh ComfyUI after adding a folder.
Queue it alone. It writes a canonical mixed checkpoint and launches the entire
suite. If the completed checkpoint already exists, select it in **Qwen4
Performance Suite (Fixed)** instead: never overwrite a completed export.
Partial conversions resume with identical settings. Neither node downloads
the original source or changes ComfyUI's launch configuration.

**Qwen4 Mixed Precision Converter** optionally makes alternate full-model
W3A8/W4A8/W5A8/W6A8/W8A8-first checkpoints. **Qwen4 Adaptive CLIP Loader**
loads a converted checkpoint and hands a CLIP to normal native consumers.
These are experimental options; they need not be used for the fixed suite.

## Design decisions

* Use Comfy Kitchen's portable canonical representation, not a private
  GPU-specific file or a duplicated GPU-wide packed cache. Shared W3/W4
  codebook chosen using held-out spread rows per bank. W5/W6 grouped uniform
  formats with no codebook. W8 rowwise INT8 ConvRot.
* Fixed reconstruction fallback thresholds, in percentage relative L2:
  W3 ≤20, W4 ≤10, W5 ≤6, W6 ≤4, W8 ≤2, then original. The converter logs
  all attempts, exact precision distribution and checksum validation.
  Per-bank weight error is not task quality; the default is W3-first,
  not a promise that every expert is W3.
* Keep tokenizer, vision, recurrent state parameters and routing intact;
  quantize eligible dense projections, untied head and large host
  embedding/PLE tables to INT8. MTP routed banks start W4; other draft
  weights remain original.
* Use ComfyUI ModelPatcher and, where available, dynamic AIMDO weight leases.
  Do not install a private all-model CUDA allocator. Page and chunk
  granularity selected from compute capability and estimated text-weight
  coverage, not a GPU name. Actual admission remains native. Turing uses
  FP16, newer RTX BF16; optional kernels must qualify independently.
* Keep grouped canonical decode/prefill kernels, including new W5/W6
  packed paths, with existing numerical dispatch guards; compare native
  Kitchen resident MMA layout with canonical format on bounded projections.
  Do not automatically promote a faster probe to a production backend.
* Keep both ordinary and speculative decoding; measure target/draft
  prefill, acceptance, total wall time, steady output rate and parity.
  Small VRAM/older GPUs receive conservative eager defaults. The suite
  deliberately tests alternatives, including ones that may fail or fall
  back. This is not a guarantee a 35B model fits every RTX system.
* Workload: fixed seed 42, short text, variable deterministic medium,
  long and extended contexts, greedy and sampled generation, one
  deterministic synthetic image. Fixed warmups (up to 32 generation
  tokens), multiple measurements of decode and speculation, randomized
  alternative ordering after the first baseline.

## One report, all methods

15 isolated stages, 143 slots (142 inference requests + one multi-projection
qualification stage). Some requests can be skipped, fail or time out.
Workers have fixed 45/90-minute limits; the suite may take hours, especially
on small cards. An unavailable/failing worker is contained; later stages
still run unless the parent is cancelled. A GPU fault stops that worker.

| Stage | Candidate methods and evidence |
|---|---|
| Quantization | Real individual expert gate/up and down from early/mid/late layers, draft bank and dense projection; W3/W4/W5/W6/W8, raw FP32 reference, FP16/BF16 baseline, native packed/canonical; 1/2/16/128/512 rows. Hardware-conditional W4A4, FP8, MXFP8, NVFP4 dense probes only. |
| Startup ×5 | lazy versus mapped PLE; smaller expert-bank paging; staged/native expert execution; other CUDA allocator; isolated first request and warm repeat. |
| Prefill | chunk 256/512/1024, untuned baseline, no pipeline, no shared activation quantization, reference recurrence, fresh PLE rows; medium and long. |
| Decode | adaptive, eager reference, allocation reuse, graph 4/8, graph without QSA capture, plain sampler, plain PLE, resident/preallocated/paged KV, native projection. |
| Speculation | ordinary, legacy pair, staged PLE pair, deferred repair pair, block4/block8, two contexts. |
| Sampled | ordinary and three pair paths with fixed temperature/top-k/top-p/min-p. |
| Scaling | short, medium, long, extended; actual token count logged. |
| Vision | synthetic RGB image; ordinary and three MTP paths. |
| Parity | teacher-forced eager vs optimized vs graph; compare logits and argmax. |
| Profile | separate prefill and decode timings; never mix synchronization-heavy diagnostics into throughput ranking. |
| Recovery | warm repeat, native model eviction, re-admission and generation. |

The report begins immediately after conversion, at
`ComfyUI/output/qwen4_benchmarks/<run-id>/report.json`. Conversion time,
precision counts and exact storage placement are embedded when using the
combined node. Individual JSON/logs remain beside it. Send the **report.json**
from the run, even if a stage timed out. It contains versions, revision,
capability, allocator, actual token counts, phase metrics, PLE admission,
first accepted token time, memory/telemetry, parity, failure status and
provisional ranked candidates. No manually chosen tuning settings.

## Interpretation / boundaries

Compare equal prompt, emitted token count and sampling method, and look at
actual dispatch (a fallback must not win as MTP). Long context and low-VRAM
results can favor different methods. "Cold" means a new worker's first
request, not OS disk-cache flushing. Warm prompts are not prefix KV reuse.
The projection qualification is not full BF16 task-quality evaluation;
FP8/W4A4/MXFP8/NVFP4 are not full-model exports in this branch. Neither
real diffusion-model coexistence, multi-GPU execution, nor persistent
prefix continuation is qualified. Sampled-path equal text is not a
distributional test. Do not infer universal throughput from another
runtime's result. No automatic replacement of a production profile until
actual GPU data and correctness checks exist.

## Research references

- Comfy Kitchen native layout and kernels: https://github.com/Comfy-Org/comfy-kitchen
- ComfyUI native AIMDO setup: https://github.com/Comfy-Org/ComfyUI/blob/master/main.py
- NVIDIA compute capability: https://developer.nvidia.com/cuda/gpus
- Model source and MTP update: https://huggingface.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3
