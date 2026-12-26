"""
Retriever Layer — 统一检索器注册与获取

用法::

    from tool_retrieval.retriever import get_retriever, list_retrievers

    retriever = get_retriever("bm25", k1=1.5, b=0.75)
    result = retriever.retrieve(data, top_k=20)
"""

from tool_retrieval.retriever.base import BaseRetriever, SearchResult, BatchSearchResult
from tool_retrieval.retriever.sparse import BM25Retriever, TFIDFRetriever
from tool_retrieval.retriever.dense import DenseRetriever
from tool_retrieval.retriever.hybrid import HybridRetriever
from tool_retrieval.retriever.rerank import RerankRetriever
from tool_retrieval.retriever.sgc import SGCRetriever
from tool_retrieval.retriever.tgr import TGRRetriever
from tool_retrieval.retriever.decompose import DenseDecomposeRetriever
from tool_retrieval.retriever.doc2query import QueryShotRetriever
from tool_retrieval.retriever.qs_intent import QSIntentRetriever
from tool_retrieval.retriever.qs_graph import QSGraphRetriever
from tool_retrieval.retriever.graph import GraphExpansionRetriever, GraphAttentionRetriever
from tool_retrieval.retriever.toolrex import ToolRexRetriever

# 检索器注册表

_REGISTRY = {
    "bm25": BM25Retriever,
    "tfidf": TFIDFRetriever,
    "dense": DenseRetriever,
    "hybrid": HybridRetriever,
    "rerank": RerankRetriever,
    "sgc": SGCRetriever,
    "tgr": TGRRetriever,
    "graph-expn": GraphExpansionRetriever,
    "graph-attn": GraphAttentionRetriever,
    "decompose": DenseDecomposeRetriever,
    "query-shot": QueryShotRetriever,
    "qs-intent": QSIntentRetriever,
    "qs-graph": QSGraphRetriever,
    "toolrex": ToolRexRetriever,
}


def get_retriever(name: str, cfg=None, **kwargs) -> BaseRetriever:
    """
    按 name 获取检索器实例，通过 name 自动加载对应的 retriever_cfg

    Args:
        name: 检索器名称
        cfg: 显式传入的 Config 实例，为 None 时使用全局 exconfig
        **kwargs: 传递给检索器构造函数的参数

    Returns:
        BaseRetriever 实例
    """
    if name not in _REGISTRY:
        available = sorted(_REGISTRY.keys())
        raise ValueError(
            f"Unknown retriever: '{name}'\n"
            f"Available retrievers ({len(available)}):\n" + "\n".join(f"  - {k}" for k in available)
        )

    # 同步 retriever 字段，使 retriever_cfg property 返回正确类型
    from tool_retrieval.config import exconfig as _default_cfg
    target = cfg or _default_cfg
    target.retriever = name

    return _REGISTRY[name](**kwargs)


def list_retrievers() -> None:
    """打印所有可用检索器及其简介"""
    print("=== Available Retrievers ===\n")

    groups = {
        "Sparse": ["bm25", "tfidf"],
        "Dense": ["dense"],
        "Hybrid": ["hybrid"],
        "Rerank": ["rerank"],
        "Graph-augmented": ["sgc", "tgr", "graph-expn", "graph-attn", "qs-graph"],
        "Query-augmented": ["decompose", "query-shot", "qs-intent"],
    }

    for group, keys in groups.items():
        print(f"  {group}:")
        for k in keys:
            cls = _REGISTRY.get(k)
            if cls:
                doc = cls.__doc__ or ""
                first_line = doc.strip().split("\n")[0] if doc else ""
                print(f"    {k:16s}  {first_line}")
        print()


__all__ = [
    "BaseRetriever",
    "SearchResult",
    "BatchSearchResult",
    "BM25Retriever",
    "TFIDFRetriever",
    "DenseRetriever",
    "HybridRetriever",
    "RerankRetriever",
    "SGCRetriever",
    "TGRRetriever",
    "GraphExpansionRetriever",
    "GraphAttentionRetriever",
    "DenseDecomposeRetriever",
    "QueryShotRetriever",
    "QSIntentRetriever",
    "QSGraphRetriever",
    "ToolRexRetriever",
    "get_retriever",
    "list_retrievers",
]
