#!/usr/bin/env python3
"""Metadata-only Hugging Face LoRA ecosystem auditor (zero weight downloads)."""
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_BASES = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-2-2b-it",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "mistralai/Mistral-7B-v0.1",
]


def get_json(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers={"User-Agent": "llm-weight-gen-audit/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/hf_lora_audit.json")
    ap.add_argument("--sample-cfgs", type=int, default=15)
    a = ap.parse_args()

    results = {"bases": {}, "curated_collections": {}}
    for base in DEFAULT_BASES:
        q = urllib.parse.urlencode({"filter": f"base_model:adapter:{base}", "sort": "downloads", "direction": "-1", "limit": 100, "full": "true"})
        items = get_json(f"https://huggingface.co/api/models?{q}")
        q_cnt = urllib.parse.urlencode({"filter": f"base_model:adapter:{base}", "limit": 1000})
        cnt_items = get_json(f"https://huggingface.co/api/models?{q_cnt}")

        lic_counts = {}
        has_cfg = has_st = has_ds = 0
        for m in items:
            tags = m.get("tags") or []
            card = m.get("cardData") or {}
            sibs = [s.get("rfilename", "") for s in (m.get("siblings") or [])]
            lic = card.get("license") or next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), "unspecified")
            lic_counts[str(lic)] = lic_counts.get(str(lic), 0) + 1
            has_cfg += int("adapter_config.json" in sibs)
            has_st += int(any(s.endswith(".safetensors") for s in sibs))
            has_ds += int(any(t.startswith("dataset:") for t in tags) or bool(card.get("datasets")))

        results["bases"][base] = {
            "count_cap1000": len(cnt_items),
            "sampled_top": len(items),
            "has_adapter_config": has_cfg,
            "has_safetensors": has_st,
            "has_datasets_tag": has_ds,
            "licenses_top5": sorted(lic_counts.items(), key=lambda x: -x[1])[:5],
        }
        print(f"{base:38s} | adapters(<=1000)={len(cnt_items):4d} | cfg={has_cfg:3d} | ds_tag={has_ds:3d}", flush=True)
        time.sleep(0.25)

    out_p = Path(a.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
