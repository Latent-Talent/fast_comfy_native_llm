"""Discover indexed HF source directories without reading weight payloads."""
import json
from pathlib import Path
import re

MANUAL = "(use source_directory)"
PREFIX = "[HF folder] "


def folders(models_dir):
    root = Path(models_dir) / "LLM"
    names = []
    for index in root.rglob("model.safetensors.index.json"):
        folder = index.parent
        relative = folder.relative_to(root)
        if not relative.parts or any(p.startswith(".") for p in relative.parts):
            continue
        try:
            if not index.is_file() or not folder.resolve().is_relative_to(root.resolve()):
                continue
            cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and cfg.get("model_type") == "qwen4_moe" and not cfg.get("quantization_config"):
                names.append(relative.as_posix())
        except (OSError, ValueError, RuntimeError):
            continue
    return sorted(names, key=str.casefold)


def folder_input():
    import folder_paths
    return ([MANUAL, *folders(folder_paths.models_dir)], {
        "tooltip": "Select an original Qwen4 folder under models/LLM. A selected folder overrides source_directory."
    })


def resolve_source(models_dir, manual, selected):
    if selected == MANUAL:
        return manual
    if selected not in folders(models_dir):
        raise ValueError("Qwen4 folder unavailable. Refresh the model list and select the source again.")
    return selected


def suite_choices(models_dir, checkpoints):
    files = [name for name in checkpoints
             if not re.search(r"-\d+-of-\d+\.safetensors$", name, re.I)
             and not any(p.endswith(".partial") or p.startswith(".") for p in Path(name).parts)]
    return files + [PREFIX + name for name in folders(models_dir)]
