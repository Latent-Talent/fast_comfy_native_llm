"""Fixed workflows: select a source or checkpoint, queue once."""
from pathlib import Path
from time import perf_counter

from .benchmark_node import Qwen4Benchmark, DEFAULT_PROMPT
from .converter_node import Qwen4W3A8Converter, model_paths
from .source_folders import MANUAL, PREFIX, folder_input, resolve_source, suite_choices
from .loader_node import LLM_PREFIX, model_names, checkpoint_path

SOURCE = "Qwen4-35B-A3B-Uncensored-Heretic-v3"


def run_suite(clip_name, source=None, conversion=None):
    import torch
    return Qwen4Benchmark().benchmark(
        clip_name, "comprehensive", torch.cuda.get_allocator_backend(),
        DEFAULT_PROMPT, 192, 2, 42, 35,
        source_override=source, conversion_summary=conversion)


class Qwen4PerformanceSuite:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        choices = suite_choices(folder_paths.models_dir, model_names(folder_paths))
        return {"required": {"clip_name": (choices, {"tooltip": "Select a converted checkpoint or [HF folder] to build a mixed checkpoint and benchmark it."})}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("report_path", "report_json")
    FUNCTION = "run"
    CATEGORY = "Native LLM API/Qwen4"
    OUTPUT_NODE = True
    DESCRIPTION = "Fixed multi-method suite with isolated workers and incremental JSON. Select a checkpoint or [HF folder] and queue alone. Folder selections run conversion first. No tuning widgets."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, clip_name):
        if clip_name.startswith(PREFIX):
            built = Qwen4BuildAndBenchmark().run("", source_folder=clip_name[len(PREFIX):])
            return {"ui": built["ui"], "result": built["result"][1:]}
        return run_suite(clip_name)


class Qwen4BuildAndBenchmark:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source_directory": ("STRING", {"default": SOURCE,
            "tooltip": "Original local Hugging Face model folder under models/LLM, or absolute path."})},
                "optional": {"source_folder": folder_input()}}

    RETURN_TYPES = ("STRING", "STRING", "STRING")
    RETURN_NAMES = ("checkpoint_path", "report_path", "report_json")
    FUNCTION = "run"
    CATEGORY = "Native LLM API/Qwen4"
    OUTPUT_NODE = True
    DESCRIPTION = "Convert W3-first mixed W3/W4/W5/W6/W8 A8 with native memory handling, then run the entire fixed performance suite. Existing completed checkpoints are never overwritten."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, source_directory, source_folder=MANUAL):
        import folder_paths
        source_directory = resolve_source(folder_paths.models_dir, source_directory, source_folder)
        source, destination = model_paths(folder_paths.models_dir, source_directory, "")
        destination = destination.with_name(source.name + "-W3A8-Mixed.safetensors")
        if destination.exists():
            raise FileExistsError(f"Already converted or name in use. Select [LLM] {destination.name} in Qwen4 Performance Suite (Fixed) to benchmark the existing file.")
        converter = Qwen4W3A8Converter()
        start = perf_counter()
        result = converter.run(str(source), destination.name, True, 20.0, False,
                               mtp_w4a8=True, int8_output_head=True,
                               expert_bits=3, progressive=True)
        converted = result["result"][0]
        conversion = dict(getattr(converter, "last_conversion", {}) or {})
        conversion["node_wall_seconds"] = perf_counter() - start
        report = run_suite(LLM_PREFIX + Path(converted).name, str(source), conversion)
        return {"ui": {"text": [converted,*report["ui"]["text"]]},
                "result": (converted,*report["result"])}


class Qwen4MixedPrecisionConverter:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"source_directory": ("STRING", {"default": SOURCE}),
                             "expert_precision": (["W3A8", "W4A8", "W5A8", "W6A8", "W8A8"],)},
                "optional": {"source_folder": folder_input()}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("checkpoint_path",)
    FUNCTION = "run"
    CATEGORY = "Native LLM API/Qwen4"
    OUTPUT_NODE = True
    DESCRIPTION = "Build a canonical mixed checkpoint beginning at the selected routed-expert bit width; progressively retain higher-precision experts when reconstruction exceeds the fixed limits."

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def run(self, source_directory, expert_precision, source_folder=MANUAL):
        import folder_paths
        source_directory = resolve_source(folder_paths.models_dir, source_directory, source_folder)
        source, destination = model_paths(folder_paths.models_dir, source_directory, "")
        bits = int(expert_precision[1])
        return Qwen4W3A8Converter().run(
            str(source), source.name + "-" + expert_precision + "-Mixed.safetensors",
            True, 20.0, False, mtp_w4a8=True, int8_output_head=True,
            expert_bits=bits, progressive=True)


class Qwen4AdaptiveCLIPLoader:
    @classmethod
    def INPUT_TYPES(cls):
        import folder_paths
        return {"required": {"clip_name": (model_names(folder_paths),)}}

    RETURN_TYPES = ("CLIP",)
    FUNCTION = "load"
    CATEGORY = "Native LLM API/Qwen4"
    DESCRIPTION = "Native CLIP/ModelPatcher loader with device-dependent defaults. Does not reserve a private GPU pool or require allocator flags."

    def load(self, clip_name):
        import folder_paths
        from ..shared_clip_cache import shared_clip_cache
        from .loader import maybe_load
        path = checkpoint_path(folder_paths, clip_name)
        embeddings = folder_paths.get_folder_paths("embeddings")
        clip = shared_clip_cache.load_configured_qwen4(
            path, embeddings, {"adaptive_policy": 1},
            lambda: maybe_load({"ckpt_paths": [path], "embedding_directory": embeddings}))
        if clip is None:
            raise ValueError("Select a recognized converted Qwen4 checkpoint")
        return (clip,)
