"""Unified LoRA adapter loader/saver supporting PEFT (lora_A/lora_B) and Diffusers/Kohya (lora_down/lora_up)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

AdapterDict = dict[str, tuple[np.ndarray, np.ndarray, float]]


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
) -> AdapterDict:
    """Group raw LoRA weight tensors into {module_name: (B, A, scale)} without materializing ΔW."""
    grouped: dict[str, dict[str, np.ndarray | float]] = {}
    for k, arr in tensors.items():
        parsed = _parse_module_key(k)
        if parsed is None:
            continue
        mod, role = parsed
        entry = grouped.setdefault(mod, {})
        if role == "alpha":
            entry["alpha"] = float(np.asarray(arr).reshape(-1)[0])
        else:
            a = np.asarray(arr, dtype=np.float32)
            if a.ndim == 4 and a.shape[2:] == (1, 1):
                a = a[:, :, 0, 0]
            elif a.ndim > 2:
                a = a.reshape(a.shape[0], -1) if role == "B" else a.reshape(a.shape[0], -1)
            entry[role] = a

    out: AdapterDict = {}
    for mod, entry in sorted(grouped.items()):
        if "B" not in entry or "A" not in entry:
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
    return out


def load_lora_safetensors(path: Path, config_path: Path | None = None) -> AdapterDict:
    """Load a PEFT or Diffusers/Kohya LoRA .safetensors file into {module: (B, A, scale)}."""
    from safetensors.numpy import load_file

    default_alpha = None
    cfg_p = config_path or (path.parent / "adapter_config.json")
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        if "lora_alpha" in cfg:
            default_alpha = float(cfg["lora_alpha"])
    tensors = load_file(str(path))
    return load_lora_from_tensors(tensors, default_alpha=default_alpha)


def save_lora_npz(adapter: AdapterDict, path: Path) -> None:
    """Save canonicalized AdapterDict to lightweight .npz (no extra deps required)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    flat: dict[str, np.ndarray] = {}
    for mod, (B, A, scale) in adapter.items():
        flat[f"{mod}__B"] = np.asarray(B, dtype=np.float32)
        flat[f"{mod}__A"] = np.asarray(A, dtype=np.float32)
        flat[f"{mod}__scale"] = np.asarray([scale], dtype=np.float32)
    np.savez_compressed(path, **flat)


def load_lora_npz(path: Path) -> AdapterDict:
    data = np.load(path)
    mods = sorted({k[:-3] for k in data.files if k.endswith("__B")})
    return {
        m: (data[f"{m}__B"], data[f"{m}__A"], float(data[f"{m}__scale"][0]))
        for m in mods
    }
