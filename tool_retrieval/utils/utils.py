"""
工具函数模块
"""

import hashlib
import json
import argparse
import csv
import functools
import inspect
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


def hash_for_cache(data) -> str:
    """将任意可 JSON 序列化的数据转哈希，可用于构造缓存键"""
    return hashlib.md5(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


# The standalone baselines predate the dataset adapter package and use a
# concrete document record with integer identifiers. Keep that small data
# model here for the legacy baseline entry points.
@dataclass
class Document:
    docid: int
    category_name: str
    tool_name: str
    api_name: str
    api_description: str
    required_parameters: list[dict]
    optional_parameters: list[dict]
    method: str

    def to_text(self) -> str:
        parts = [
            f"Tool: {self.tool_name}", f"API: {self.api_name}",
            f"Category: {self.category_name}", f"Description: {self.api_description}",
        ]
        for label, params in (("Required parameters", self.required_parameters), ("Optional parameters", self.optional_parameters)):
            names = [p.get("name", "") for p in params if p.get("name")]
            if names:
                parts.append(f"{label}: {', '.join(names)}")
        parts.append(f"Method: {self.method}")
        return " ".join(parts)


@dataclass
class Query:
    query_id: int
    query_text: str


def load_corpus(corpus_path: str | Path) -> dict[int, Document]:
    corpus = {}
    with open(corpus_path, encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if len(row) < 2 or not row[0].lstrip("-").isdigit():
                continue
            content = json.loads(row[1])
            docid = int(row[0])
            corpus[docid] = Document(
                docid=docid,
                category_name=content.get("category_name", ""),
                tool_name=content.get("tool_name", ""),
                api_name=content.get("api_name", ""),
                api_description=content.get("api_description", ""),
                required_parameters=content.get("required_parameters") or [],
                optional_parameters=content.get("optional_parameters") or [],
                method=content.get("method", ""),
            )
    return corpus


def load_queries(query_path: str | Path) -> list[Query]:
    queries = []
    with open(query_path, encoding="utf-8") as stream:
        for line in stream:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2 and parts[0].lstrip("-").isdigit():
                queries.append(Query(int(parts[0]), parts[1]))
    return queries


def load_qrels(qrels_path: str | Path) -> dict[int, list[int]]:
    qrels: dict[int, list[int]] = {}
    with open(qrels_path, encoding="utf-8") as stream:
        for line in stream:
            parts = line.strip().split("\t")
            if len(parts) >= 4 and parts[0].lstrip("-").isdigit() and parts[2].lstrip("-").isdigit():
                if int(parts[3]) > 0:
                    qrels.setdefault(int(parts[0]), []).append(int(parts[2]))
    return qrels


def preprocess_text(text: str) -> str:
    return " ".join(text.lower().split())


def prepare_document_texts(corpus: dict[int, Document]) -> tuple[list[int], list[str]]:
    docids = sorted(corpus)
    return docids, [preprocess_text(corpus[docid].to_text()) for docid in docids]


def prepare_query_texts(queries: list[Query]) -> tuple[list[int], list[str]]:
    return [q.query_id for q in queries], [preprocess_text(q.query_text) for q in queries]


def load_and_prepare_data(data_dir: str | Path):
    """Load the legacy TSV benchmark layout used by baseline scripts."""
    from tool_retrieval.dataset.toolbench import ToolBenchSubset

    data_dir = Path(data_dir)
    corpus_file = ToolBenchSubset.CORPUS_FILE
    query_file = ToolBenchSubset.QUERY_FILE
    qrels_file = ToolBenchSubset.QRELS_FILE
    corpus = load_corpus(data_dir / corpus_file)
    queries = load_queries(data_dir / query_file)
    qrels = load_qrels(data_dir / qrels_file)
    docids, doc_texts = prepare_document_texts(corpus)
    query_ids, query_texts = prepare_query_texts(queries)
    print(f"Loaded {len(corpus)} documents, {len(queries)} queries, {len(qrels)} judged queries")
    return docids, doc_texts, query_ids, query_texts, qrels, corpus


def results_to_rankings(query_ids, search_results) -> dict[int, list[int]]:
    return {qid: [docid for docid, _ in results] for qid, results in zip(query_ids, search_results)}


def save_baseline_results(metrics, rankings, output_dir, method_name, top_k=20) -> None:
    from tool_retrieval.evaluator.eval_metrics import append_metrics

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    append_metrics(str(output_dir / "results.csv"), method_name, metrics, settings=f"top_k={top_k}")


def create_base_parser(description: str = "Baseline for Tool Retrieval") -> argparse.ArgumentParser:
    from tool_retrieval.config import exconfig

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data_dir", type=str, default=str(exconfig.data_dir / "toolbench" / "G1"))
    parser.add_argument("--top_k", type=int, default=exconfig.dense_cfg.top_k)
    parser.add_argument("--device", type=str, default=exconfig.device)
    return parser


def print_banner(method_name: str, args: argparse.Namespace, extra_lines: Optional[list[str]] = None) -> None:
    print("=" * 60)
    print(f"{method_name} Baseline for Tool Retrieval")
    print("=" * 60)
    for label in ("data_dir", "output_dir", "top_k"):
        if hasattr(args, label):
            print(f"{label}: {getattr(args, label)}")
    for line in extra_lines or []:
        print(line)
    print("=" * 60)


def cache_embeddings(fn=None, *, exclude=None):
    """Cache numpy embedding results under the repository cache directory."""
    def decorate(func):
        excluded = set(exclude or ())
        namespace = Path(inspect.getfile(func)).stem

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            from tool_retrieval.config import exconfig

            cfg = exconfig.retriever_cfg
            if not getattr(cfg, "enable_cache", True):
                return func(*args, **kwargs)
            bound = inspect.signature(func).bind(*args, **kwargs)
            bound.apply_defaults()
            values = {}
            docids = bound.arguments.get("docids")
            for name, value in bound.arguments.items():
                if name == "self" or name in excluded:
                    continue
                if isinstance(value, (str, int, float, bool, type(None))):
                    values[name] = value
                elif isinstance(value, (list, dict)):
                    values[name] = hash_for_cache(value)
            values["model"] = getattr(cfg, "model_name", "")
            key = hash_for_cache(values)
            path = exconfig.cache_dir / namespace / f"{key}.npz"
            self_obj = args[0] if args and "self" in inspect.signature(func).parameters else None

            def assign(emb):
                if self_obj is not None and docids is not None:
                    self_obj.docids = docids
                    self_obj.doc_embeddings = emb
                return emb

            if path.exists():
                try:
                    stored = np.load(path, allow_pickle=True)
                    field = "doc_embeddings" if docids is not None else "embeddings"
                    if field in stored:
                        return assign(stored[field])
                except Exception:
                    pass
            embeddings = func(*args, **kwargs)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **({"docids": np.asarray(docids), "doc_embeddings": embeddings} if docids is not None else {"embeddings": embeddings}))
            return assign(embeddings)

        return wrapper

    return decorate(fn) if fn is not None else decorate
