"""根据 API 文档判断参数依赖和调用顺序。"""

import asyncio
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class APIInfo:
    """API 信息"""

    docid: int
    category: str
    tool: str
    api_name: str
    description: str
    required_params: List[dict]
    optional_params: List[dict]
    method: str

    def to_prompt_text(self) -> str:
        """转为 LLM prompt 中的 API 文档格式"""
        params_in = []
        for p in self.required_params:
            params_in.append(
                {
                    "name": p.get("name", ""),
                    "type": p.get("type", ""),
                    "description": p.get("description", ""),
                }
            )
        return json.dumps(
            {
                "name": self.api_name,
                "description": self.description,
                "method": self.method,
                "input_param": params_in,
            },
            indent=2,
            ensure_ascii=False,
        )


def load_tool_apis(corpus_path: str, target_tools: set = None) -> Dict[str, List[APIInfo]]:
    """
    加载 corpus，按 tool 分组

    Args:
        corpus_path: corpus.tsv 路径
        target_tools: 只加载这些 tool（None=全部）

    Returns:
        {tool_name: [APIInfo, ...]}
    """
    tools = {}
    seen = set()
    with open(corpus_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            docid = int(row[0])
            if docid in seen:
                continue
            seen.add(docid)
            content = json.loads(row[1])
            tool = content.get("tool_name", "")
            if target_tools and tool not in target_tools:
                continue
            api = APIInfo(
                docid=docid,
                category=content.get("category_name", ""),
                tool=tool,
                api_name=content.get("api_name", ""),
                description=content.get("api_description", ""),
                required_params=content.get("required_parameters", []),
                optional_params=content.get("optional_parameters", []),
                method=content.get("method", ""),
            )
            if tool not in tools:
                tools[tool] = []
            tools[tool].append(api)
    return tools


def build_dependency_prompt(api_a: APIInfo, api_b: APIInfo) -> str:
    """构建判断两个 API 之间参数依赖和调用顺序的提示。"""
    doc_a = api_a.to_prompt_text()
    doc_b = api_b.to_prompt_text()

    prompt = f"""Here are two API documents given in JSON format. You need to determine if there is a dependency relationship between the two APIs.

A dependency exists when:
1. One API requires the result/output from the other API as input (parameter dependency)
2. One API must be called before the other for verification or authentication (execution order dependency)

The first API:
```json
{doc_a}
```

The second API:
```json
{doc_b}
```

Determine the dependency relationship and return in the following JSON format:
```json
{{
  "result": 0,
  "direction": "none",
  "reason": "brief explanation"
}}
```

Where:
- result: 1 means there IS a dependency, 0 means there is NO dependency
- direction: "A->B" if API A must be called before API B (B depends on A),
             "B->A" if API B must be called before API A (A depends on B),
             "none" if no dependency
- reason: brief explanation of your判断

Return ONLY the JSON, no other text."""

    return prompt


def parse_llm_response(response: str) -> Optional[dict]:
    """解析 LLM 返回的 JSON"""
    try:
        text = response.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[^}]+\}", response, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


def build_batch_prompt(apis: List[APIInfo]) -> str:
    """
    构建批量依赖判断 prompt - 一次判断一个工具内所有 API 对的依赖
    """
    api_list_text = ""
    for i, api in enumerate(apis):
        params = [p.get("name", "") for p in api.required_params if p.get("name")]
        desc_short = api.description[:120].replace("\n", " ")
        api_list_text += f"  [{i}] {api.api_name}: {desc_short}\n"
        if params:
            api_list_text += f"       Required params: {', '.join(params)}\n"

    prompt = f"""You are analyzing APIs from the same tool to find dependency relationships.

Here are the APIs:
{api_list_text}
A dependency exists when:
1. One API's output is needed as input for another (e.g., create_task returns task_id, result_task needs task_id)
2. One API must be called before another for authentication/verification (e.g., validate before login)

For each dependency you find, output one line in EXACT format:
[src_index]->[dst_index]: [reason]

Where src_index and dst_index are the API numbers in brackets. Only list real dependencies. If none, output: NONE

Examples:
0->2: API 0 creates a task returning task_id, which API 2 requires as input
1->3: API 1 must be called first for authentication

Your answer (one dependency per line):"""

    return prompt


def parse_batch_response(response: str, apis: List[APIInfo]) -> List[Tuple[int, int]]:
    """
    解析批量判断的响应

    Returns:
        [(src_docid, dst_docid), ...]
    """
    edges = []
    if not response:
        return edges
    cleaned = response.strip().upper()
    if cleaned == "NONE" or cleaned.endswith(": NONE"):
        return edges

    pattern = r"(\d+)\s*[-–—>→]+\s*(\d+)\s*[:\s]"
    for match in re.finditer(pattern, response):
        src_idx = int(match.group(1))
        dst_idx = int(match.group(2))
        if 0 <= src_idx < len(apis) and 0 <= dst_idx < len(apis) and src_idx != dst_idx:
            edges.append((apis[src_idx].docid, apis[dst_idx].docid))

    return edges


def get_test_tools(corpus_path: str, qrels_path: str) -> set:
    """从 test qrels 中提取涉及的工具名"""
    test_docids = set()
    with open(qrels_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            test_docids.add(int(parts[2]))

    tools = set()
    seen = set()
    with open(corpus_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for row in reader:
            docid = int(row[0])
            if docid in seen:
                continue
            seen.add(docid)
            if docid in test_docids:
                content = json.loads(row[1])
                tools.add(content.get("tool_name", ""))
    return tools


async def batch_judge_dependencies(
    tool_apis: Dict[str, List[APIInfo]],
    config=None,
    max_tokens: int = 2000,
    max_pairs_per_tool: int = 100,
    verbose: bool = True,
) -> Dict[str, List[Tuple[int, int]]]:
    """
    批量判断工具间的依赖关系 (每个工具一次 LLM 调用)

    Args:
        tool_apis: {tool_name: [APIInfo, ...]}
        config: LLMConfig 实例，为 None 时从环境变量/.env 自动加载
        max_tokens: 最大生成 token 数
        max_pairs_per_tool: 未使用 (保留接口兼容)
        verbose: 是否打印进度

    Returns:
        {category: [(src_docid, dst_docid), ...]}
    """
    from tool_retrieval.llm_client import AsyncLLMClient, LLMConfig

    if config is None:
        config = LLMConfig()

    MAX_APIS_PER_PROMPT = 10

    graph = {}
    total_tools = 0
    total_deps = 0

    async with AsyncLLMClient(config) as client:
        for tool_name, apis in sorted(tool_apis.items()):
            if len(apis) < 2:
                continue

            category = apis[0].category
            total_tools += 1

            if verbose:
                print(f"\n[{category}] {tool_name}: {len(apis)} APIs", end="", flush=True)

            tool_deps = []

            for batch_start in range(0, len(apis), MAX_APIS_PER_PROMPT):
                batch_apis = apis[batch_start : batch_start + MAX_APIS_PER_PROMPT]
                if len(batch_apis) < 2:
                    continue

                prompt = build_batch_prompt(batch_apis)
                messages = [{"role": "user", "content": prompt}]

                try:
                    _, text = await client.complete(messages, max_tokens=max_tokens)
                    batch_deps = parse_batch_response(text, batch_apis)
                    tool_deps.extend(batch_deps)
                except Exception as e:
                    print(f" ERROR: {e}")

            if tool_deps:
                if category not in graph:
                    graph[category] = []
                graph[category].extend(tool_deps)
                total_deps += len(tool_deps)

            if verbose:
                print(f" -> {len(tool_deps)} deps found")

    if verbose:
        print(f"\nTotal: {total_tools} tools judged, {total_deps} dependencies found")

    return graph


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LLM Dependency Judge")
    parser.add_argument("--corpus", type=str, default=None)
    parser.add_argument("--qrels", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--max_pairs", type=int, default=None)
    parser.add_argument("--all_tools", action="store_true")
    parser.add_argument("--max_tokens", type=int, default=2000)

    args = parser.parse_args()

    from tool_retrieval.llm_client import LLMConfig

    config = LLMConfig()

    from tool_retrieval.config import exconfig

    corpus_path = args.corpus or str(exconfig.corpus_path)
    qrels_path = args.qrels or str(exconfig.qrels_path)
    output_path = args.output or str(exconfig.result_dir / "llm_graph_edges.json")

    print(f"Config: model={config.model}, base_url={config.base_url}")

    # 获取目标工具
    if args.all_tools:
        target_tools = None
    else:
        target_tools = get_test_tools(corpus_path, qrels_path)
        print(f"Test set tools: {len(target_tools)}")

    # 加载 APIs
    tool_apis = load_tool_apis(corpus_path, target_tools)
    print(f"Loaded {sum(len(v) for v in tool_apis.values())} APIs from {len(tool_apis)} tools")

    # 判断依赖
    graph = asyncio.run(
        batch_judge_dependencies(
            tool_apis,
            config=config,
            max_tokens=args.max_tokens,
            max_pairs_per_tool=args.max_pairs or 100,
        )
    )

    # 保存
    save_data = {}
    for cat, edges in graph.items():
        save_data[cat] = [[s, d] for s, d in edges]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(save_data, f, indent=2)
    print(f"\nSaved to {output_path}")
