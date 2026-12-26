"""
统计 ToolBench instruction 数据集中不重复的 category、tool、api 数量

数据集说明:
- G1: 单工具场景 (Single-tool)
- G2: 类内多工具场景 (Intra-category Multi-tool)
- G3: 集合内多工具场景 (Cross-category Multi-tool)

每个 query 包含:
- query: 用户查询文本
- query_id: 查询ID
- api_list: 候选API列表 (格式: [{category_name, tool_name, api_name, ...}, ...])
- relevant APIs: 标注的相关API (格式: [[tool_name, api_name], ...]，可能有重复)
"""

import argparse
import json
import os
import numpy as np


def deduplicate_relevant_apis(relevant_apis: list) -> set:
    """
    对 relevant APIs 进行去重

    Args:
        relevant_apis: relevant APIs 列表

    Returns:
        去重后的 API 集合
    """
    if not relevant_apis:
        return set()

    # 统一转换为 tuple 集合
    deduped = set()
    for api in relevant_apis:
        if isinstance(api, list) and len(api) >= 2:
            deduped.add((api[0], api[1]))
        elif isinstance(api, dict):
            deduped.add((api.get('tool_name', ''), api.get('api_name', '')))
    return deduped


def count_unique_apis(data_dir: str) -> dict:
    """
    统计各数据集中不重复的 category、tool、api 数量

    Args:
        data_dir: instruction 数据目录路径

    Returns:
        统计结果字典
    """
    files = ['G1_query.json', 'G2_query.json', 'G3_query.json']
    results = {}

    for fname in files:
        filepath = os.path.join(data_dir, fname)
        if not os.path.exists(filepath):
            print(f"Warning: {filepath} not found, skipping...")
            continue

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        categories = set()
        tools = set()
        apis = set()
        api_list_lens = []
        relevant_api_lens_raw = []
        relevant_api_lens_dedup = []

        for item in data:
            api_list = item.get('api_list', [])
            relevant_apis = item.get('relevant APIs', [])

            api_list_lens.append(len(api_list))
            relevant_api_lens_raw.append(len(relevant_apis))

            # 去重统计 relevant APIs
            deduped = deduplicate_relevant_apis(relevant_apis)
            relevant_api_lens_dedup.append(len(deduped))

            # 统计 api_list 中的实体
            for api in api_list:
                if not isinstance(api, dict):
                    continue
                cat = api.get('category_name', '')
                tool = api.get('tool_name', '')
                api_name = api.get('api_name', '')
                if cat:
                    categories.add(cat)
                if tool:
                    tools.add(tool)
                if tool and api_name:
                    apis.add((tool, api_name))

            # 统计 relevant APIs 中的实体
            for tool, api_name in deduped:
                if tool:
                    tools.add(tool)
                if tool and api_name:
                    apis.add((tool, api_name))

        dataset_name = fname.replace('_query.json', '')
        results[dataset_name] = {
            'categories': categories,
            'tools': tools,
            'apis': apis,
            'query_count': len(data),
            'api_list_avg': np.mean(api_list_lens),
            'api_list_min': min(api_list_lens),
            'api_list_max': max(api_list_lens),
            'api_list_lens': api_list_lens,
            'relevant_avg_raw': np.mean(relevant_api_lens_raw),
            'relevant_avg_dedup': np.mean(relevant_api_lens_dedup),
            'relevant_min': min(relevant_api_lens_dedup),
            'relevant_max': max(relevant_api_lens_dedup),
            'relevant_lens': relevant_api_lens_dedup,
        }

    return results


def print_results(results: dict) -> None:
    """打印统计结果"""

    
    print("=" * 70)
    print("表: 不重复实体数量统计")
    print("=" * 70)
    print(f"{'Dataset':<10} {'Queries':<10} {'Category':<10} {'Tool':<10} {'API':<10}")
    print("-" * 70)

    all_categories = set()
    all_tools = set()
    all_apis = set()

    for name in ['G1', 'G2', 'G3']:
        if name not in results:
            continue
        r = results[name]
        print(f"{name:<10} {r['query_count']:<10} {len(r['categories']):<10} "
              f"{len(r['tools']):<10} {len(r['apis']):<10}")

        all_categories.update(r['categories'])
        all_tools.update(r['tools'])
        all_apis.update(r['apis'])

    # 总计
    print("-" * 70)
    total_queries = sum(r['query_count'] for r in results.values())
    print(f"{'Total':<10} {total_queries:<10} {len(all_categories):<10} "
          f"{len(all_tools):<10} {len(all_apis):<10}")
    print("=" * 70)


def print_percentile_stats(results: dict) -> None:
    """打印 relevant APIs 和 api_list 长度的分位数统计"""

    percentiles = [25, 50, 75, 90, 95, 99]

    print("\n" + "=" * 80)
    print("表: api_list 长度分位数统计")
    print("=" * 80)
    header = f"{'Dataset':<10}"
    for p in percentiles:
        header += f" {'P'+str(p):<8}"
    header += f" {'Mean':<8} {'Max':<8}"
    print(header)
    print("-" * 80)

    for name in ['G1', 'G2', 'G3']:
        if name not in results:
            continue
        lens = results[name]['api_list_lens']
        row = f"{name:<10}"
        for p in percentiles:
            row += f" {np.percentile(lens, p):<8.1f}"
        row += f" {np.mean(lens):<8.2f} {np.max(lens):<8}"
        print(row)
    print("=" * 80)

    print("\n" + "=" * 80)
    print("表: relevant APIs 长度分位数统计")
    print("=" * 80)
    header = f"{'Dataset':<10}"
    for p in percentiles:
        header += f" {'P'+str(p):<8}"
    header += f" {'Mean':<8} {'Max':<8}"
    print(header)
    print("-" * 80)

    for name in ['G1', 'G2', 'G3']:
        if name not in results:
            continue
        lens = results[name]['relevant_lens']
        row = f"{name:<10}"
        for p in percentiles:
            row += f" {np.percentile(lens, p):<8.1f}"
        row += f" {np.mean(lens):<8.2f} {np.max(lens):<8}"
        print(row)
    print("=" * 80)




def count_per_category(data_dir: str) -> dict:
    """
    统计每个 Category 下有多少个不同的 tool 和 api

    Args:
        data_dir: instruction 数据目录路径

    Returns:
        每个数据集的 category 统计字典
    """
    files = ['G1_query.json', 'G2_query.json', 'G3_query.json']
    results = {}

    for fname in files:
        filepath = os.path.join(data_dir, fname)
        if not os.path.exists(filepath):
            continue

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # category -> set of tools
        cat_tools = {}
        # category -> set of apis
        cat_apis = {}

        for item in data:
            # 统计 api_list
            for api in item.get('api_list', []):
                if not isinstance(api, dict):
                    continue
                cat = api.get('category_name', '')
                tool = api.get('tool_name', '')
                api_name = api.get('api_name', '')
                if not cat:
                    continue
                if cat not in cat_tools:
                    cat_tools[cat] = set()
                    cat_apis[cat] = set()
                if tool:
                    cat_tools[cat].add(tool)
                if tool and api_name:
                    cat_apis[cat].add((tool, api_name))

            # 统计 relevant APIs (去重)
            deduped = deduplicate_relevant_apis(item.get('relevant APIs', []))
            for tool, api_name in deduped:
                # 需要从 api_list 中找到对应的 category
                for api in item.get('api_list', []):
                    if isinstance(api, dict) and api.get('tool_name') == tool:
                        cat = api.get('category_name', '')
                        if cat:
                            if cat not in cat_tools:
                                cat_tools[cat] = set()
                                cat_apis[cat] = set()
                            cat_tools[cat].add(tool)
                            cat_apis[cat].add((tool, api_name))
                        break

        dataset_name = fname.replace('_query.json', '')
        results[dataset_name] = {
            'cat_tools': cat_tools,
            'cat_apis': cat_apis
        }

    return results


def print_per_category_results(results: dict) -> None:
    """打印每个 Category 下的统计结果"""

    # 收集所有 category
    all_cats = set()
    for r in results.values():
        all_cats.update(r['cat_tools'].keys())

    print("\n" + "=" * 85)
    print("表: 每个 Category 下的 Tool 和 API 数量")
    print("=" * 85)
    print(f"{'Category':<40} {'G1_Tool':<10} {'G1_API':<10} {'G2_Tool':<10} {'G2_API':<10} {'G3_Tool':<10} {'G3_API':<10}")
    print("-" * 85)

    for cat in sorted(all_cats):
        row = f"{cat:<40}"
        for name in ['G1', 'G2', 'G3']:
            if name in results:
                tools = len(results[name]['cat_tools'].get(cat, set()))
                apis = len(results[name]['cat_apis'].get(cat, set()))
                row += f" {tools:<10} {apis:<10}"
            else:
                row += f" {'0':<10} {'0':<10}"
        print(row)
    print("=" * 85)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", help="ToolBench instruction directory")
    data_dir = parser.parse_args().data_dir

    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found: {data_dir}")
        return

    print("ToolBench Instruction 数据集统计")
    print(f"数据目录: {os.path.abspath(data_dir)}\n")

    results = count_unique_apis(data_dir)
    print_results(results)
    print_percentile_stats(results)

    category_results = count_per_category(data_dir)
    print_per_category_results(category_results)


if __name__ == '__main__':
    main()
