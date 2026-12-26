"""
对比 query_shot_from_sampled.jsonl 和 queries_tool_ids.txt 中各类工具的交集。

按前缀分组统计:
  - train: train query-shot 涉及的工具数
  - queries: Queries 标签涉及的工具数
  - 交集: 两者都有的工具数
"""

import json
import re
from collections import Counter
from tool_retrieval.config import exconfig

_DATA_DIR = exconfig.data_dir / "toolrex"


def _parse_prefix(docid: str) -> str:
    return re.sub(r"\d+$", "", docid)


def main():
    # 读取 train query-shot 的 docid
    train_ids: set[str] = set()
    with open(_DATA_DIR / "query_shot_from_sampled.jsonl") as f:
        for line in f:
            train_ids.add(json.loads(line)["docid"])

    # 读取 queries 的 tool id
    queries_ids: set[str] = set()
    with open(_DATA_DIR / "queries_tool_ids.txt") as f:
        for line in f:
            queries_ids.add(line.strip())

    # 按前缀分组
    train_prefixes = Counter(_parse_prefix(d) for d in train_ids)
    queries_prefixes = Counter(_parse_prefix(d) for d in queries_ids)

    all_prefixes = sorted(set(train_prefixes) | set(queries_prefixes))

    # 计算交集
    overlap_ids = train_ids & queries_ids
    overlap_prefixes = Counter(_parse_prefix(d) for d in overlap_ids)

    # 输出
    print(f"train 工具数:   {len(train_ids)}")
    print(f"queries 工具数: {len(queries_ids)}")
    print(f"交集工具数:     {len(overlap_ids)}")
    print()

    header = f"{'Prefix':<35s} {'Train':>6s} {'Queries':>8s} {'交集':>6s}"
    print(header)
    print("-" * len(header))
    for p in all_prefixes:
        t = train_prefixes.get(p, 0)
        q = queries_prefixes.get(p, 0)
        o = overlap_prefixes.get(p, 0)
        print(f"{p:<35s} {t:>6d} {q:>8d} {o:>6d}")
    print("-" * len(header))
    print(f"{'Total':<35s} {len(train_ids):>6d} {len(queries_ids):>8d} {len(overlap_ids):>6d}")


if __name__ == "__main__":
    main()
