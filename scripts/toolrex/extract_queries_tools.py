"""
从 Tool-REX-Queries 提取所有工具 ID，去重后写入 txt，并按前缀统计。

输出:
  - queries_tool_ids.txt: 去重后的工具 ID 列表
  - 终端: 按前缀分类统计
"""

import json
import os
import re
from collections import Counter
from datasets import get_dataset_infos, load_dataset
from tool_retrieval.config import exconfig

# os.environ.setdefault("HF_DATASETS_OFFLINE", "1")


_OUT_DIR = exconfig.data_dir / "toolrex"


def _parse_prefix(docid: str) -> str:
    """去掉末尾数字得到前缀"""
    return re.sub(r"\d+$", "", docid)


def main():
    # 从数据集自动发现所有 configs
    infos = get_dataset_infos("Lux1997/Tool-REX-Queries")
    configs = list(infos.keys())
    print(f"Discovered {len(configs)} configs")

    # 提取所有工具 ID
    all_docids: set[str] = set()
    for cfg in configs:
        ds = load_dataset("Lux1997/Tool-REX-Queries", cfg, split="queries")
        for row in ds:
            for label in json.loads(row["labels"]):
                all_docids.add(label["id"])

    # 排序后写入 txt
    sorted_docids = sorted(all_docids)
    out_path = _OUT_DIR / "queries_tool_ids.txt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for docid in sorted_docids:
            f.write(docid + "\n")
    print(f"Written {len(sorted_docids)} tool IDs to {out_path}")

    # 按前缀统计
    prefixes = Counter(_parse_prefix(d) for d in sorted_docids)
    print(f"\n{'Prefix':<40s} {'Count':>6s}")
    print("-" * 48)
    for p, c in sorted(prefixes.items(), key=lambda x: -x[1]):
        print(f"{p:<40s} {c:>6d}")
    print("-" * 48)
    print(f"{'Total':<40s} {len(sorted_docids):>6d}")


if __name__ == "__main__":
    main()
