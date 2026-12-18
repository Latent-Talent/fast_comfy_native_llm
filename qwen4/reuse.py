"""Read-only validation of an already published converter output."""
from .bundle import asset_files, read_asset, read_manifest
from .convert_w3a8 import CORE, FORMAT, MIXED_FORMAT, TILED_FORMAT, mode_bits
from .resume import fingerprint


def validate_export(reader, source, destination, records, max_error, tiled, progressive):
    manifest = read_manifest(reader)
    settings = manifest["conversion_settings"]
    mixed = progressive or any(CORE.match(name) and mode.startswith("expert-")
                               and mode_bits(mode) != 3 for _, _, name, _, mode in records)
    fmt = MIXED_FORMAT if mixed else TILED_FORMAT if tiled else FORMAT
    if (mixed and tiled or manifest["format"] != fmt or manifest["source"] != source.name
            or settings.get("progressive_fallback") != progressive
            or settings.get("max_error") != max_error
            or settings.get("codebook_selection") != "spread_probe_v1"):
        raise ValueError("Source name, format or quantization recipe differs")
    assets = asset_files(source)
    keys = set(reader.keys())
    banks = manifest["expert_banks"]
    quant = manifest["quantized"]
    fallback = manifest["fallback_bf16"]
    if set(assets) != set(manifest["assets"]) or not set(manifest["assets"].values()) <= keys:
        raise ValueError("Asset inventory differs")
    for entry in [*quant.values(), *(g for b in banks.values() for g in b["groups"])]:
        if not set(entry["tensors"].values()) <= keys:
            raise ValueError("Missing converted components")
    if "source_fingerprint" in manifest:
        if manifest["source_fingerprint"] != fingerprint(source, records, settings, assets):
            raise ValueError("Source files, tensor plan or converter changed")
        match = "fingerprint"
    else:
        # Legacy v4 has no source checksum. Refuse newer shards and changed assets.
        stamp = destination.stat().st_mtime_ns
        paths = {r[0] for r in records} | {source / "model.safetensors.index.json"}
        if any(p.stat().st_mtime_ns > stamp for p in paths):
            raise ValueError("Source shards or index are newer than the export")
        for name, path in assets.items():
            if read_asset(reader, name, manifest) != path.read_bytes():
                raise ValueError(f"Source asset changed: {name}")
        for _, _, name, meta, mode in records:
            if mode.startswith("expert-"):
                bank = banks[name]
                initial = mode.removeprefix("expert-")
                if (bank["original_shape"] != meta["shape"] or bank["original_dtype"] != meta["dtype"]
                        or not bank["groups"] or any(initial not in attempt for group in bank["groups"]
                        for attempt in group["attempted_error_pct"])):
                    raise ValueError(f"Expert recipe differs for {name}")
            elif mode == "copy":
                if name in quant or name in fallback or name not in keys:
                    raise ValueError(f"Passthrough plan differs for {name}")
            elif name not in fallback and quant.get(name, {}).get("mode") != mode:
                raise ValueError(f"Quantization mode differs for {name}")
        match = "legacy_assets_plan_and_dates"
    return dict(reused=True, match=match, wall_seconds=0.0, output_bytes=destination.stat().st_size,
                expert_precision_counts=manifest.get("expert_precision_counts", {}),
                memory_plan=manifest.get("memory_plan", {}))


def reuse_export(source, destination, records, max_error, tiled, progressive):
    from safetensors import safe_open
    try:
        with safe_open(str(destination), framework="pt", device="cpu") as reader:
            return validate_export(reader, source, destination, records, max_error, tiled, progressive)
    except Exception as exc:
        raise FileExistsError(
            f"Cannot safely reuse {destination.name} ({exc}). Existing file preserved. "
            "Choose a new converter output name or explicitly select the existing checkpoint "
            "in Qwen4 Performance Suite (Fixed).") from exc
