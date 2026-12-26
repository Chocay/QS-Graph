"""
从 HuggingFace 数据集提取 sampled query-shot，生成 query_shot_from_sampled.jsonl

数据源: Lux1997/Tool-REX_train_retriever_50k
输出:   data/toolrex/query_shot_from_sampled.jsonl

格式:
  {"docid": "apigen_tool_0", "queries": [{"query": "..."}, ...]}

排序: 先按 docid 前缀（非数字部分），再按数字
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from tool_retrieval.config import exconfig
from tool_retrieval.dataset import get_dataset

_OUT_PATH = exconfig.data_dir / "toolrex/query_shot_from_sampled.jsonl"


def _parse_docid(docid: str) -> tuple[str, int]:
    """拆分 docid 为 (前缀, 数字)，用于排序"""
    m = re.match(r"^(.*?)(\d+)$", docid)
    return (m.group(1), int(m.group(2))) if m else (docid, 0)


def description_key(description):
    return (description or "").strip().partition("\n")[0].strip()[:80]


def build_indices():
    by_name = defaultdict(set)
    by_description = defaultdict(set)
    # Group adapters expose the same full catalog for all three domains.
    for docid, doc in get_dataset("toolrex.web").corpus.items():
        if not doc.name:
            continue
        by_name[doc.name].add(docid)
        raw = doc._parse_doc_text()
        key = description_key(raw.get("description")) if isinstance(raw, dict) else ""
        if key:
            by_description[doc.name, key].add(docid)
    return by_name, by_description


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_OUT_PATH)
    output = parser.parse_args().output
    if output.exists():
        parser.error(f"Output exists, choose a new --output: {output}")
    by_name, by_description = build_indices()
    ambiguous = unmatched = 0

    print("Loading HF dataset...")
    hf_ds = load_dataset("Lux1997/Tool-REX_train_retriever_50k", split="train")
    print(f"  {len(hf_ds)} rows")

    print("Extracting and grouping...")
    grouped = defaultdict(list)
    for row in hf_ds:
        resp = json.loads(row["response"])
        name = resp["name"]
        matches = by_name.get(name, set())
        if len(matches) > 1:
            key = description_key(resp.get("description"))
            matches = by_description.get((name, key), set()) if key else matches
        if len(matches) == 1:
            grouped[next(iter(matches))].append({"query": row["query"]})
        elif matches:
            ambiguous += 1
        else:
            unmatched += 1

    print(f"Skipped ambiguous: {ambiguous}, unmatched: {unmatched}")
    if not grouped:
        raise ValueError("No training associations found")
    total_queries = sum(len(qs) for qs in grouped.values())
    print(f"  docs: {len(grouped)}, queries: {total_queries}")

    print(f"Writing to {output}...")
    sorted_docids = sorted(grouped.keys(), key=_parse_docid)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        for docid in sorted_docids:
            f.write(json.dumps({"docid": docid, "queries": grouped[docid]}, ensure_ascii=False) + "\n")
    print("Done.")


if __name__ == "__main__":
    main()
