"""Artifact manifest, lineage/author/ΔW near-duplicate deduplication, and zero-leak split verification."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable


@dataclass
class AdapterRecord:
    repo_id: str
    revision: str
    base_model: str
    license: str
    author: str  # Source dataset/image author; leave "" for self-trained LoRAs (use lineage_group)
    task_family: str
    rank: int
    lora_alpha: float
    target_modules: list[str]
    sha256: str
    dataset_tags: list[str]
    lineage_group: str = ""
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
    check_author: bool = True,
    check_lineage: bool = True,
    delta_w_cos_fn: Callable[[str, str], float] | None = None,
    near_dup_cos_thresh: float = 0.98,
) -> dict[str, int]:
    """Assert zero leakage across train/val/test by repo_id, sha256, author, lineage, task_family, and ΔW near-dups."""
    by_id = {r.repo_id: r for r in records}
    seen_id: dict[str, str] = {}
    seen_sha: dict[str, str] = {}
    seen_fam: dict[str, str] = {}
    seen_author: dict[str, str] = {}
    seen_lineage: dict[str, str] = {}
    counts: dict[str, int] = {}

    for sp, ids in splits.items():
        counts[sp] = len(ids)
        for rid in ids:
            if rid in seen_id and seen_id[rid] != sp:
                raise AssertionError(f"Repo ID leak across splits: {rid} ({sp} vs {seen_id[rid]})")
            seen_id[rid] = sp
            rec = by_id[rid]
            if rec.sha256 in seen_sha and seen_sha[rec.sha256] != sp:
                raise AssertionError(f"Weight SHA256 leak across splits: {rid} ({sp} vs {seen_sha[rec.sha256]})")
            seen_sha[rec.sha256] = sp
            if rec.task_family and rec.task_family in seen_fam and seen_fam[rec.task_family] != sp:
                raise AssertionError(f"Task-family leak across splits: {rec.task_family} ({sp} vs {seen_fam[rec.task_family]})")
            if rec.task_family:
                seen_fam[rec.task_family] = sp
            if check_author and rec.author:
                if rec.author in seen_author and seen_author[rec.author] != sp:
                    raise AssertionError(f"Author leak across splits: {rec.author} ({sp} vs {seen_author[rec.author]})")
                seen_author[rec.author] = sp
            if check_lineage and rec.lineage_group:
                if rec.lineage_group in seen_lineage and seen_lineage[rec.lineage_group] != sp:
                    raise AssertionError(
                        f"Lineage leak across splits: {rec.lineage_group} ({sp} vs {seen_lineage[rec.lineage_group]})"
                    )
                seen_lineage[rec.lineage_group] = sp

    if delta_w_cos_fn is not None:
        split_names = list(splits.keys())
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1, s2 = split_names[i], split_names[j]
                for r1 in splits[s1]:
                    for r2 in splits[s2]:
                        cos = float(delta_w_cos_fn(r1, r2))
                        if cos >= near_dup_cos_thresh:
                            raise AssertionError(
                                f"Near-duplicate ΔW leak across splits: {r1} ({s1}) vs {r2} ({s2}), cos={cos:.4f}"
                            )
    return counts


def write_manifest_jsonl(records: list[AdapterRecord], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
