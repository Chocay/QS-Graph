"""Classify caller-supplied pairs using tool documents. Pair selection is external."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv

from tool_retrieval.config import exconfig

from tool_retrieval.llm_client.config import LLMConfig
from tool_retrieval.llm_client.exceptions import ValidationError
from tool_retrieval.llm_client.models import Task
from tool_retrieval.llm_client.processor import Processor

logger = logging.getLogger(__name__)

# 关系类型配置

RELATION_TYPES = {
    "dependency": "API_A must be called before API_B. Typically A's output feeds B's input, or A must precede B for execution order.",
    "complement": "API_A and API_B work together to fulfill the same user goal, with no ordering dependency.",
    "alternative": "API_A and API_B serve overlapping purposes and can substitute each other.",
    "related": "API_A and API_B are related but do not fit any of the above categories.",
    "no_relation": "No meaningful functional or data relationship between API_A and API_B.",
}

# 批量大小：每个 prompt 包含的工具对数量
DEFAULT_BATCH_SIZE = 10


# Prompt 模板

SYSTEM_PROMPT = """You are an API relationship classifier. Given multiple pairs of API documents, determine the relationship between API_A and API_B in each pair.

## Relationship Types

{relation_types}

## Key Distinctions

- dependency means A must be called before B (data flow or execution order); complement means both are needed but no ordering
- complement requires both APIs to be needed by the same goal; if only one is needed, it is no_relation
- When uncertain between related and a more specific type, prefer the specific type

## Output

Return a JSON object where each key is the pair index (1-based string), and each value has:
- "relation": one of the relationship types above
- "reason": brief explanation (one sentence)"""

USER_PROMPT = """Classify the relationship between API_A and API_B in each pair below:

{pairs_text}

Respond with a JSON object: {{"1": {{"relation": "...", "reason": "..."}}, "2": ...}}"""


# 辅助函数


def _extract_tool_info(doc) -> str:
    """从 Document 对象中提取工具关键信息，用于 prompt

    Args:
        doc: Document 或 ToolRexDocument 对象

    Returns:
        格式化的工具信息文本
    """
    try:
        info = json.loads(doc.doc_text)
        if isinstance(info, str):
            info = json.loads(info)
    except (json.JSONDecodeError, TypeError):
        info = {}

    if not isinstance(info, dict):
        info = {}
    if "api_name" in info:
        return _format_api_info(info)
    name = info.get("name") or doc.name
    desc = (
        info.get("function_description", "")
        or info.get("api_description")
        or info.get("description")
        or doc.doc_text
    )
    when = info.get("when_to_use", "")

    lines = [f"name: {name}", f"description: {desc.strip() or 'none'}"]
    if when:
        lines.append(f"when_to_use: {when.strip()}")
    return "\n".join(lines)


def _build_relation_types_text() -> str:
    """构建关系类型说明文本"""
    return "\n".join(f"- {rt}: {desc}" for rt, desc in RELATION_TYPES.items())


def _format_api_info(api: dict[str, str]) -> str:
    """将 API 对象格式化为可读文本

    Args:
        api: API 完整对象字典

    Returns:
        格式化的文本
    """
    lines = [
        f"tool_name: {api.get('tool_name', '')}",
        f"api_name: {api.get('api_name', '')}",
        f"category: {api.get('category_name', '')}",
        f"description: {api.get('api_description', '').strip() or 'none'}",
        f"method: {api.get('method', '')}",
    ]

    required = api.get("required_parameters", [])
    if required:
        params = [f"{p['name']}({p.get('type', '')})" for p in required]
        lines.append(f"required_parameters: {', '.join(params)}")

    optional = api.get("optional_parameters", [])
    if optional:
        params = [f"{p['name']}({p.get('type', '')})" for p in optional]
        lines.append(f"optional_parameters: {', '.join(params)}")

    return "\n".join(lines)


def build_tasks(
    pairs: list[tuple[str, str]],
    corpus: dict,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> list[Task]:
    """将工具对分批，构建 LLM 任务列表

    借鉴 synthesizer 的批量模式：每 batch_size 个工具对打包进一个 prompt，
    用 1-based 索引映射，一次性判断多对关系。

    Args:
        pairs: 去重后的工具对列表
        corpus: docid -> Document 字典
        batch_size: 每个 prompt 包含的工具对数量

    Returns:
        Task 列表
    """
    relation_types_text = _build_relation_types_text()
    system_msg = SYSTEM_PROMPT.format(relation_types=relation_types_text)

    tasks: list[Task] = []

    for i in range(0, len(pairs), batch_size):
        batch = pairs[i : i + batch_size]
        actual_size = len(batch)

        # 构建每个工具对的文本（1-based 索引）
        pair_texts = []
        for idx, (da, db) in enumerate(batch, 1):
            doc_a, doc_b = corpus[da], corpus[db]
            pair_texts.append(
                f"[{idx}]\n"
                f"API_A:\n{_extract_tool_info(doc_a)}\n\n"
                f"API_B:\n{_extract_tool_info(doc_b)}"
            )

        pairs_text = "\n\n".join(pair_texts)
        user_msg = USER_PROMPT.format(pairs_text=pairs_text)

        task_id = hashlib.sha256(
            json.dumps([batch, system_msg, user_msg]).encode()
        ).hexdigest()

        task = Task(
            task_id=task_id,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            metadata={
                "pairs": [list(p) for p in batch],
                "batch_size": actual_size,
            },
        )
        tasks.append(task)

    logger.info(f"构建 {len(tasks)} 个批量任务 (batch_size={batch_size})")
    return tasks


def _unique_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValidationError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def parse_batch_result(raw_response: str, task: Task) -> dict[str, dict[str, str]]:
    """Validate the response before writing the tool-pair labels."""
    try:
        obj = json.loads(raw_response, object_pairs_hook=_unique_json_keys)
    except json.JSONDecodeError as error:
        raise ValidationError(f"Invalid JSON: {error}") from error
    if not isinstance(obj, dict):
        raise ValidationError("Expected a JSON object")

    expected = {str(index) for index in range(1, task.metadata["batch_size"] + 1)}
    if obj.keys() != expected:
        raise ValidationError(f"Expected exactly the pair indices 1–{len(expected)}")

    result = {}
    for index, value in obj.items():
        if not isinstance(value, dict):
            raise ValidationError(f"Pair {index} must be a JSON object")
        relation = value.get("relation")
        reason = value.get("reason", "")
        if (
            not isinstance(relation, str)
            or relation not in RELATION_TYPES
            or not isinstance(reason, str)
        ):
            raise ValidationError(
                f"Pair {index} must have a valid relation and a text reason"
            )
        result[index] = {"relation": relation, "reason": reason}
    return result


QS_GRAPH_ROOT = exconfig.root_dir
load_dotenv(QS_GRAPH_ROOT / ".env")


def normalize(pairs, corpus):
    result = {}
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Expected [tool_id_a, tool_id_b]")
        a, b = map(str, pair)
        if a == b or a not in corpus or b not in corpus:
            raise ValueError(f"Invalid tool pair: {a}, {b}")
        result.setdefault((a, b), None)
    if not result:
        raise ValueError("No tool pairs supplied")
    return list(result)


def classify_pairs(
    pairs,
    corpus,
    output,
    *,
    batch_size=10,
    env_file=QS_GRAPH_ROOT / ".env",
    thinking: bool = True,
    max_concurrency: int = 20,
    rpm: int | None = None,
):
    """Return one structured judgment per unique ordered pair. Resume successful batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    corpus = {
        str(k): SimpleNamespace(doc_text=json.dumps(v, ensure_ascii=False), name=str(k))
        if isinstance(v, dict)
        else v
        for k, v in corpus.items()
    }
    pairs = normalize(pairs, corpus)
    config_kwargs = dict(
        _env_file=env_file, thinking=thinking, max_concurrency=max_concurrency
    )
    if rpm is not None:
        config_kwargs["rpm"] = rpm
    config = LLMConfig(**config_kwargs)
    tasks = build_tasks(pairs, corpus, batch_size)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for t in tasks:
        t.task_id = hashlib.sha256((config.model + t.task_id).encode()).hexdigest()
        t.metadata["model"] = config.model

    def completed():
        done = {}
        for path in output.glob("requests-*.jsonl"):
            for line in path.read_text().splitlines():
                record = json.loads(line)
                if record["status"] == "success":
                    done[record["task_id"]] = record["result"]
        return done

    done = completed()
    todo = [t for t in tasks if t.task_id not in done]
    if todo:
        from uuid import uuid4

        runner = Processor(
            config,
            output_file=str(output / f"requests-{uuid4().hex}.jsonl"),
            result_parser=parse_batch_result,
            response_format={"type": "json_object"},
        )
        runner.add_tasks(todo)
        runner.run()
        done = completed()
    missing = [t for t in tasks if t.task_id not in done]
    if missing:
        raise RuntimeError(f"{len(missing)} incomplete batches. Rerun to retry.")
    rows = []
    for t in tasks:
        result = parse_batch_result(json.dumps(done[t.task_id]), t)
        for i, (a, b) in enumerate(t.metadata["pairs"], 1):
            rows.append(dict(a=a, b=b, model=config.model, **result[str(i)]))
    return rows


def classify_pair(a, b, **kwargs):
    return classify_pairs([("A", "B")], {"A": a, "B": b}, **kwargs)[0]


def load_corpus(dataset, path):
    if path:
        docs = json.loads(path.read_text())
        if not isinstance(docs, dict) or not all(
            isinstance(d, dict) for d in docs.values()
        ):
            raise ValueError("Corpus must map tool IDs to JSON documents")
        return docs
    if dataset == "toolbench":
        from tool_retrieval.dataset.toolbench import ToolBenchSubset

        return ToolBenchSubset("G1").corpus
    if dataset == "toolrex":
        from tool_retrieval.dataset.toolrex import ToolRexGroupSubset

        return ToolRexGroupSubset("web").corpus  # adapter exposes the full catalog
    raise ValueError("Specify --dataset or --corpus")


def main(default_dataset=None):
    if __package__:
        from .build_graph_from_relations import build_graph
    else:
        from build_graph_from_relations import build_graph
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--dataset", choices=["toolbench", "toolrex"])
    source.add_argument("--corpus", type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"))
    inputs.add_argument("--pairs", type=Path, help="JSON list of [a,b] pairs")
    parser.add_argument("--env-file", type=Path, default=QS_GRAPH_ROOT / ".env")
    parser.add_argument("--output", type=Path,
                        help="Output directory (defaults to data/.relation_judgments/<dataset>)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable model thinking mode",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=20,
        help="Max concurrent API requests",
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=None,
        help="Override LLM_RPM from .env (0 = unlimited)",
    )
    parser.add_argument("--base", type=Path, help="Optional graph to extend")
    args = parser.parse_args()
    dataset = None if args.corpus else args.dataset or default_dataset
    corpus = load_corpus(dataset, args.corpus)
    pairs = args.pair or json.loads(args.pairs.read_text())
    if not isinstance(pairs, list):
        parser.error("Expected an array of pairs")
    base = json.loads(args.base.read_text()) if args.base else None
    output_name = dataset or "custom"
    out = args.output or exconfig.relation_judgments_dir / output_name
    rows = classify_pairs(
        pairs,
        corpus,
        out / "cache",
        batch_size=args.batch_size,
        env_file=args.env_file,
        thinking=args.thinking,
        max_concurrency=args.max_concurrency,
        rpm=args.rpm,
    )
    for row in rows:
        doc = corpus[row["a"]]
        if dataset:
            key = "subset" if dataset == "toolrex" else "category_name"
            row["group"] = doc.metadata[key]
        else:
            row["group"] = doc.get("group", "default")
    graph = build_graph(rows, numeric_ids=dataset == "toolbench", base=base)
    (out / "judgments.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    )
    (out / "graph_edges.json").write_text(
        json.dumps(graph, ensure_ascii=False, indent=2)
    )
    print(f"{len(rows)} judgments written to {out}")


if __name__ == "__main__":
    main()
