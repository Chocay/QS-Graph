#!/usr/bin/env python3
"""
根据 query_id 查询 G1_query.json 中的记录

用法：python -m scripts.data.toolbench.analysis.query_lookup G1_query.json 1 2 3
"""

import argparse

import ijson


def load_queries(filepath: str, target_ids: set | None = None) -> dict:
    """
    加载 query JSON，返回 query_id -> record 的映射。

    如果指定 target_ids，找到所有目标后立即停止读取，
    避免将整个文件加载到内存。
    """
    result = {}
    remaining = set(target_ids) if target_ids else None

    with open(filepath, "rb") as f:
        for item in ijson.items(f, "item"):
            qid = item["query_id"]
            if target_ids is None:
                result[qid] = item
            elif qid in remaining:
                result[qid] = item
                remaining.discard(qid)
                if not remaining:
                    break  # 全部找到，提前退出

    return result


def extract_query_ids_from_file(filepath: str) -> list:
    """从 test.query.txt 或 qrels.test.tsv 等文件中提取 query_id"""
    ids = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            try:
                ids.append(int(parts[0]))
            except ValueError:
                continue
    return ids


def print_record(record: dict) -> None:
    """打印一条记录"""
    qid = record["query_id"]
    query = record["query"]

    print(f"{'=' * 70}")
    print(f"query_id : {qid}")
    print(f"query    : {query}")
    print(f"{'-' * 70}")

    # api_list
    api_list = record.get("api_list", [])
    print(f"{'-' * 70}")
    print(f"api_list ({len(api_list)} tools):")
    for api in api_list[:10]:
        tool = api.get("tool_name", "?")
        name = api.get("api_name", "?")
        desc = api.get("api_description", "")[:60]
        print(f"  - {tool} > {name}: {desc}")
    if len(api_list) > 10:
        print(f"  ... and {len(api_list) - 10} more")

    # relevant APIs — 格式为 [[tool_name, api_name], ...]
    relevant = record.get("relevant APIs", [])
    if relevant:
        print(f"relevant APIs ({len(relevant)}):")
        for api in relevant:
            if isinstance(api, (list, tuple)) and len(api) >= 2:
                print(f"  - {api[0]} > {api[1]}")
            elif isinstance(api, dict):
                print(f"  - {api.get('tool_name', '?')} > {api.get('api_name', '?')}")
            else:
                print(f"  - {api}")
    else:
        print("relevant APIs: (none)")

    print(f"{'=' * 70}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query_file", help="ToolBench instruction JSON")
    parser.add_argument("query_ids", type=int, nargs="+")
    args = parser.parse_args()
    ids = sorted(args.query_ids)
    querys = load_queries(args.query_file, target_ids=set(ids))

    # 查询
    for qid in ids:
        if qid in querys:
            # print_record(querys[qid])
            print(querys[qid], end="\n\n")
        else:
            print(f"[{qid}] NOT FOUND...", end="\n\n")


if __name__ == "__main__":
    main()
