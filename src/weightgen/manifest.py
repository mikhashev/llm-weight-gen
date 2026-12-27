"""Artifact manifest, lineage deduplication, and zero-leak split verification (Section 11 & 15)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class AdapterRecord:
    repo_id: str
    revision: str
    base_model: str
    license: str
    author: str
    task_family: str
    rank: int
    lora_alpha: float
    target_modules: list[str]
    sha256: str
    dataset_tags: list[str]
    task_prompt: str = ""


def weight_fingerprint(arrays: dict[str, bytes]) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        h.update(k.encode("utf-8"))
        h.update(b"\0")
        h.update(arrays[k])
    return h.hexdigest()


def verify_split_disjointness(
    records: list[AdapterRecord],
    splits: dict[str, list[str]],
) -> dict[str, int]:
    """Assert zero leakage across train/val/test by repo_id, sha256, and task_family."""
    by_id = {r.repo_id: r for r in records}
    seen_sha: dict[str, str] = {}
    seen_fam: dict[str, str] = {}
    counts: dict[str, int] = {}
    for sp, ids in splits.items():
        counts[sp] = len(ids)
        for rid in ids:
            rec = by_id[rid]
            if rec.sha256 in seen_sha and seen_sha[rec.sha256] != sp:
                raise AssertionError(f"Weight SHA256 leak across splits: {rid} ({sp} vs {seen_sha[rec.sha256]})")
            seen_sha[rec.sha256] = sp
            if rec.task_family and rec.task_family in seen_fam and seen_fam[rec.task_family] != sp:
                raise AssertionError(f"Task-family leak across splits: {rec.task_family} ({sp} vs {seen_fam[rec.task_family]})")
            if rec.task_family:
                seen_fam[rec.task_family] = sp
    return counts


def write_manifest_jsonl(records: list[AdapterRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
