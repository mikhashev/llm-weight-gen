"""Strict unified LoRA adapter loader/saver supporting standard PEFT (lora_A/lora_B) and Diffusers/Kohya (lora_down/lora_up).

Strict mode (default) rejects:
- empty adapters (no valid A/B pairs found),
- incomplete A/B pairs or orphaned .alpha tensors,
- unsupported meaningful tensor keys (e.g., DoRA magnitude vectors, lora biases, modules_to_save),
- unsupported PEFT adapter_config.json variants (alpha_pattern, rank_pattern, use_rslora, use_dora, non-none bias, etc.).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import numpy as np

AdapterDict = dict[str, tuple[np.ndarray, np.ndarray, float]]


@dataclass
class LoadReport:
    source: str
    loaded_modules: list[str] = field(default_factory=list)
    loaded_keys: list[str] = field(default_factory=list)
    skipped_keys: list[str] = field(default_factory=list)
    incomplete_modules: list[str] = field(default_factory=list)
    unsupported_keys: list[str] = field(default_factory=list)
    config_checked: bool = False
    default_alpha: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def validate_peft_config(cfg: dict) -> float | None:
    """Validate that a PEFT adapter_config.json uses the supported standard LoRA subset.

    Returns default lora_alpha (or None if absent). Raises ValueError on unsupported LoRA variants
    whose effective ΔW scaling or parameterization differs from standard (alpha / r) * B @ A.
    """
    peft_type = cfg.get("peft_type")
    if peft_type is not None and str(peft_type).upper() != "LORA":
        raise ValueError(f"Unsupported PEFT adapter type: {peft_type!r} (only standard 'LORA' is supported)")

    if cfg.get("use_rslora"):
        raise ValueError("Unsupported PEFT config: use_rslora=True (uses alpha/sqrt(r) scaling; not yet supported)")
    if cfg.get("use_dora"):
        raise ValueError("Unsupported PEFT config: use_dora=True (DoRA magnitude rescaling is not yet supported)")
    if cfg.get("use_qalora"):
        raise ValueError("Unsupported PEFT config: use_qalora=True is not supported")

    for pattern_key in ("alpha_pattern", "rank_pattern"):
        pat = cfg.get(pattern_key)
        if isinstance(pat, dict) and len(pat) > 0:
            raise ValueError(f"Unsupported PEFT config: non-empty {pattern_key} ({len(pat)} entries) is not yet supported")

    bias = cfg.get("bias")
    if bias is not None and str(bias).lower() != "none":
        raise ValueError(f"Unsupported PEFT config: bias={bias!r} (only bias='none' is supported)")

    modules_to_save = cfg.get("modules_to_save")
    if modules_to_save:
        raise ValueError(f"Unsupported PEFT config: non-empty modules_to_save={modules_to_save!r} is not supported")

    for special_key in ("loftq_config", "eva_config", "corda_config", "megatron_config"):
        val = cfg.get(special_key)
        if val:
            raise ValueError(f"Unsupported PEFT config: non-empty {special_key} is not supported")

    if "lora_alpha" in cfg and cfg["lora_alpha"] is not None:
        return float(cfg["lora_alpha"])
    return None


def _parse_module_key(key: str) -> tuple[str, str] | None:
    for suffix, role in (
        (".lora_B.weight", "B"),
        (".lora_A.weight", "A"),
        (".lora_B.default.weight", "B"),
        (".lora_A.default.weight", "A"),
        (".lora_up.weight", "B"),
        (".lora_down.weight", "A"),
        (".lora.up.weight", "B"),
        (".lora.down.weight", "A"),
    ):
        if key.endswith(suffix):
            return key[: -len(suffix)], role
    if key.endswith(".alpha"):
        return key[: -len(".alpha")], "alpha"
    return None


def load_lora_from_tensors(
    tensors: dict[str, np.ndarray],
    default_alpha: float | None = None,
    strict: bool = True,
    return_report: bool = False,
    source: str = "<in-memory>",
):
    """Group raw LoRA weight tensors into {module_name: (B, A, scale)} without materializing ΔW.

    In strict mode (default), raises ValueError on empty adapters, incomplete A/B pairs,
    orphaned .alpha entries, or unsupported keys.
    """
    grouped: dict[str, dict[str, np.ndarray | float]] = {}
    key_map: dict[str, list[str]] = {}
    unsupported_keys: list[str] = []

    for k in sorted(tensors.keys()):
        arr = tensors[k]
        parsed = _parse_module_key(k)
        if parsed is None:
            unsupported_keys.append(k)
            continue
        mod, role = parsed
        entry = grouped.setdefault(mod, {})
        if role in entry:
            raise ValueError(f"Module {mod}: duplicate role {role!r} from key {k!r}")
        key_map.setdefault(mod, []).append(k)
        if role == "alpha":
            entry["alpha"] = float(np.asarray(arr).reshape(-1)[0])
        else:
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 4 and a.shape[2:] == (1, 1):
                a = a[:, :, 0, 0]
            elif a.ndim > 2:
                a = a.reshape(a.shape[0], -1)
            elif a.ndim != 2:
                raise ValueError(f"Module {mod} ({k}): expected 2D/4D LoRA weight, got shape {a.shape}")
            entry[role] = a

    out: AdapterDict = {}
    loaded_keys: list[str] = []
    skipped_keys: list[str] = list(unsupported_keys)
    incomplete_modules: list[str] = []

    for mod, entry in sorted(grouped.items()):
        if "B" not in entry or "A" not in entry:
            incomplete_modules.append(mod)
            skipped_keys.extend(key_map.get(mod, []))
            continue
        B = entry["B"]
        A = entry["A"]
        assert isinstance(B, np.ndarray) and isinstance(A, np.ndarray)
        r = B.shape[1]
        if A.shape[0] != r:
            raise ValueError(f"Module {mod}: rank mismatch B={B.shape}, A={A.shape}")
        alpha = entry.get("alpha", default_alpha)
        scale = 1.0 if alpha is None else float(alpha) / float(r)
        out[mod] = (B, A, scale)
        loaded_keys.extend(key_map.get(mod, []))

    report = LoadReport(
        source=source,
        loaded_modules=sorted(out.keys()),
        loaded_keys=sorted(loaded_keys),
        skipped_keys=sorted(skipped_keys),
        incomplete_modules=sorted(incomplete_modules),
        unsupported_keys=sorted(unsupported_keys),
        config_checked=False,
        default_alpha=default_alpha,
    )

    if strict:
        problems: list[str] = []
        if unsupported_keys:
            preview = ", ".join(unsupported_keys[:5])
            more = f" (+{len(unsupported_keys) - 5} more)" if len(unsupported_keys) > 5 else ""
            problems.append(f"unsupported tensor keys ({len(unsupported_keys)}): {preview}{more}")
        if incomplete_modules:
            preview = ", ".join(incomplete_modules[:5])
            more = f" (+{len(incomplete_modules) - 5} more)" if len(incomplete_modules) > 5 else ""
            problems.append(f"incomplete LoRA A/B pairs ({len(incomplete_modules)}): {preview}{more}")
        if not out:
            problems.append("no valid LoRA A/B module pairs found (empty adapter)")
        if problems:
            raise ValueError(f"Strict LoRA load failed for {source}: " + "; ".join(problems))

    if return_report:
        return out, report
    return out


def load_lora_safetensors(
    path: Path,
    config_path: Path | None = None,
    strict: bool = True,
    return_report: bool = False,
):
    """Load a PEFT or Diffusers/Kohya LoRA .safetensors file into {module: (B, A, scale)}."""
    from safetensors.numpy import load_file

    path = Path(path)
    default_alpha = None
    config_checked = False
    cfg_p = Path(config_path) if config_path is not None else (path.parent / "adapter_config.json")
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        default_alpha = validate_peft_config(cfg)
        config_checked = True
    elif config_path is not None:
        raise FileNotFoundError(f"Explicit adapter config not found: {cfg_p}")

    tensors = load_file(str(path))
    res = load_lora_from_tensors(
        tensors,
        default_alpha=default_alpha,
        strict=strict,
        return_report=return_report,
        source=str(path),
    )
    if return_report:
        ad, rep = res
        rep.config_checked = config_checked
        return ad, rep
    return res


def save_lora_npz(adapter: AdapterDict, path: Path) -> None:
    """Save canonicalized AdapterDict to lightweight .npz (no extra deps required)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat: dict[str, np.ndarray] = {}
    for mod, (B, A, scale) in adapter.items():
        flat[f"{mod}__B"] = np.asarray(B, dtype=np.float32)
        flat[f"{mod}__A"] = np.asarray(A, dtype=np.float32)
        flat[f"{mod}__scale"] = np.asarray([scale], dtype=np.float32)
    np.savez_compressed(path, **flat)


def load_lora_npz(path: Path, strict: bool = True, return_report: bool = False):
    """Load an AdapterDict saved with save_lora_npz, validating completeness in strict mode."""
    path = Path(path)
    data = np.load(path)
    files = sorted(data.files)
    mods_b = {k[:-3] for k in files if k.endswith("__B")}
    mods_a = {k[:-3] for k in files if k.endswith("__A")}
    mods_s = {k[:-7] for k in files if k.endswith("__scale")}
    all_mods = sorted(mods_b | mods_a | mods_s)
    recognized = {f"{m}__B" for m in mods_b} | {f"{m}__A" for m in mods_a} | {f"{m}__scale" for m in mods_s}
    unsupported_keys = sorted(set(files) - recognized)

    out: AdapterDict = {}
    loaded_keys: list[str] = []
    skipped_keys: list[str] = list(unsupported_keys)
    incomplete_modules: list[str] = []
    for m in all_mods:
        if m not in mods_b or m not in mods_a or m not in mods_s:
            incomplete_modules.append(m)
            for suf in ("__B", "__A", "__scale"):
                if f"{m}{suf}" in data.files:
                    skipped_keys.append(f"{m}{suf}")
            continue
        B = np.asarray(data[f"{m}__B"], dtype=np.float32)
        A = np.asarray(data[f"{m}__A"], dtype=np.float32)
        if B.ndim != 2 or A.ndim != 2 or B.shape[1] != A.shape[0]:
            raise ValueError(f"Module {m} in {path}: invalid shapes B={B.shape}, A={A.shape}")
        sc = float(np.asarray(data[f"{m}__scale"]).reshape(-1)[0])
        out[m] = (B, A, sc)
        loaded_keys.extend([f"{m}__B", f"{m}__A", f"{m}__scale"])

    report = LoadReport(
        source=str(path),
        loaded_modules=sorted(out.keys()),
        loaded_keys=sorted(loaded_keys),
        skipped_keys=sorted(skipped_keys),
        incomplete_modules=sorted(incomplete_modules),
        unsupported_keys=sorted(unsupported_keys),
        config_checked=False,
        default_alpha=None,
    )
    if strict:
        problems: list[str] = []
        if unsupported_keys:
            problems.append(f"unsupported npz keys ({len(unsupported_keys)}): {', '.join(unsupported_keys[:5])}")
        if incomplete_modules:
            problems.append(f"incomplete npz modules ({len(incomplete_modules)}): {', '.join(incomplete_modules[:5])}")
        if not out:
            problems.append("empty npz adapter")
        if problems:
            raise ValueError(f"Strict NPZ load failed for {path}: " + "; ".join(problems))

    if return_report:
        return out, report
    return out


def load_adapter_file(path: Path, strict: bool = True, return_report: bool = False):
    """Auto-dispatch loader for a .safetensors file, .npz file, or PEFT adapter directory."""
    path = Path(path)
    if path.is_dir():
        for name in ("adapter_model.safetensors", "pytorch_lora_weights.safetensors"):
            cand = path / name
            if cand.exists():
                return load_lora_safetensors(cand, strict=strict, return_report=return_report)
        st_files = sorted(path.glob("*.safetensors"))
        if len(st_files) == 1:
            return load_lora_safetensors(st_files[0], strict=strict, return_report=return_report)
        npz_files = sorted(path.glob("*.npz"))
        if len(npz_files) == 1:
            return load_lora_npz(npz_files[0], strict=strict, return_report=return_report)
        raise FileNotFoundError(f"No unambiguous LoRA weight file found in directory: {path}")
    if path.suffix == ".safetensors":
        return load_lora_safetensors(path, strict=strict, return_report=return_report)
    if path.suffix == ".npz":
        return load_lora_npz(path, strict=strict, return_report=return_report)
    raise ValueError(f"Unsupported adapter file extension: {path}")
