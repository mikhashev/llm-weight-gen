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
    local_path: str = ""  # Optional relative path under --adapters-dir for real-data Stage 0 runs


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
    require_delta_w_check: bool = False,
    return_audit: bool = False,
):
    """Assert zero leakage across splits by repo_id, sha256, author, lineage, task_family, and ΔW near-dups.

    Also enforces unique repo_ids inside records and within each split, and optionally requires
    delta_w_cos_fn as a hard gate (for official real-data Stage 0 runs).
    When return_audit=True, returns (counts, audit_statuses) with explicit passed/failed/skipped per check.
    """
    audit: dict[str, str] = {
        "unique_manifest_ids": "pending",
        "unique_split_items": "pending",
        "repo_id_disjoint": "pending",
        "sha256_disjoint": "pending",
        "task_family_disjoint": "pending",
        "author_disjoint": "skipped" if not check_author else "pending",
        "lineage_disjoint": "skipped" if not check_lineage else "pending",
        "delta_w_near_dup": "skipped" if delta_w_cos_fn is None else "pending",
    }

    by_id: dict[str, AdapterRecord] = {}
    for r in records:
        if r.repo_id in by_id:
            audit["unique_manifest_ids"] = "failed"
            raise AssertionError(f"Duplicate repo_id in manifest: {r.repo_id}")
        by_id[r.repo_id] = r
    audit["unique_manifest_ids"] = "passed"

    seen_id: dict[str, str] = {}
    seen_sha: dict[str, str] = {}
    seen_fam: dict[str, str] = {}
    seen_author: dict[str, str] = {}
    seen_lineage: dict[str, str] = {}
    counts: dict[str, int] = {}

    for sp, ids in splits.items():
        counts[sp] = len(ids)
        seen_in_split: set[str] = set()
        for rid in ids:
            if rid in seen_in_split:
                audit["unique_split_items"] = "failed"
                raise AssertionError(f"Duplicate repo_id within split '{sp}': {rid}")
            seen_in_split.add(rid)
            if rid not in by_id:
                audit["unique_split_items"] = "failed"
                raise KeyError(f"Split '{sp}' references unknown repo_id not in manifest: {rid}")
            if rid in seen_id and seen_id[rid] != sp:
                audit["repo_id_disjoint"] = "failed"
                raise AssertionError(f"Repo ID leak across splits: {rid} ({sp} vs {seen_id[rid]})")
            seen_id[rid] = sp
            rec = by_id[rid]
            if rec.sha256 in seen_sha and seen_sha[rec.sha256] != sp:
                audit["sha256_disjoint"] = "failed"
                raise AssertionError(f"Weight SHA256 leak across splits: {rid} ({sp} vs {seen_sha[rec.sha256]})")
            seen_sha[rec.sha256] = sp
            if rec.task_family and rec.task_family in seen_fam and seen_fam[rec.task_family] != sp:
                audit["task_family_disjoint"] = "failed"
                raise AssertionError(f"Task-family leak across splits: {rec.task_family} ({sp} vs {seen_fam[rec.task_family]})")
            if rec.task_family:
                seen_fam[rec.task_family] = sp
            if check_author and rec.author:
                if rec.author in seen_author and seen_author[rec.author] != sp:
                    audit["author_disjoint"] = "failed"
                    raise AssertionError(f"Author leak across splits: {rec.author} ({sp} vs {seen_author[rec.author]})")
                seen_author[rec.author] = sp
            if check_lineage and rec.lineage_group:
                if rec.lineage_group in seen_lineage and seen_lineage[rec.lineage_group] != sp:
                    audit["lineage_disjoint"] = "failed"
                    raise AssertionError(
                        f"Lineage leak across splits: {rec.lineage_group} ({sp} vs {seen_lineage[rec.lineage_group]})"
                    )
                seen_lineage[rec.lineage_group] = sp

    audit["unique_split_items"] = "passed"
    audit["repo_id_disjoint"] = "passed"
    audit["sha256_disjoint"] = "passed"
    audit["task_family_disjoint"] = "passed"
    if check_author:
        audit["author_disjoint"] = "passed"
    if check_lineage:
        audit["lineage_disjoint"] = "passed"

    if delta_w_cos_fn is None:
        if require_delta_w_check:
            audit["delta_w_near_dup"] = "failed"
            raise AssertionError("Required ΔW near-duplicate check was not provided (delta_w_cos_fn is None)")
    else:
        split_names = list(splits.keys())
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1, s2 = split_names[i], split_names[j]
                for r1 in splits[s1]:
                    for r2 in splits[s2]:
                        cos = float(delta_w_cos_fn(r1, r2))
                        if cos >= near_dup_cos_thresh:
                            audit["delta_w_near_dup"] = "failed"
                            raise AssertionError(
                                f"Near-duplicate ΔW leak across splits: {r1} ({s1}) vs {r2} ({s2}), cos={cos:.4f}"
                            )
        audit["delta_w_near_dup"] = "passed"

    if return_audit:
        return counts, audit
    return counts


def write_manifest_jsonl(records: list[AdapterRecord], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")


def read_manifest_jsonl(path: Path) -> list[AdapterRecord]:
    path = Path(path)
    records: list[AdapterRecord] = []
    valid_fields = set(AdapterRecord.__dataclass_fields__.keys())
    with path.open("r", encoding="utf-8") as f:
        for lineno, raw in enumerate(f, 1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            unknown = set(obj.keys()) - valid_fields
            if unknown:
                raise ValueError(f"{path}:{lineno}: unknown manifest fields: {sorted(unknown)}")
            records.append(AdapterRecord(**obj))
    if not records:
        raise ValueError(f"Manifest is empty: {path}")
    return records


def read_splits_json(path: Path) -> dict[str, list[str]]:
    path = Path(path)
    obj = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f"Splits JSON must be a non-empty mapping of split_name -> [repo_id]: {path}")
    out: dict[str, list[str]] = {}
    for k, v in obj.items():
        if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
            raise ValueError(f"Split '{k}' in {path} must be a list of repo_id strings")
        out[str(k)] = list(v)
    return out
