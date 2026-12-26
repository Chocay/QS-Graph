"""
Dataset Layer — 统一数据集注册与获取

点路径命名: dataset.subset (toolbench.G1 / toolrex.apigen / ...)

用法::

    from tool_retrieval.dataset import get_dataset, list_datasets

    ds = get_dataset("toolrex.apigen")

    # 语料
    ds.corpus                        # → list[Document]

    # 测试 / 训练数据
    ds.test_queries    # → list[Query]
    ds.test_labels     # → {query_id: [Document, ...]}
    ds.train_queries
    ds.train_labels

    # 查找
    ds.doc_by_id(docid)             # → Document
    ds.query_by_id(query_id)        # → Query

    # 查看所有可用数据集
    list_datasets()
"""

from tool_retrieval.dataset.base import BaseDataset, Document, Query, ToolHierarchy
from tool_retrieval.dataset.toolbench import ToolBenchSubset, TBENCH_SUSETS
from tool_retrieval.dataset.toolrex import TREX_GROUPS, TREX_TASKS, ToolRexGroupSubset, ToolRexSubset


def _build_registry() -> dict[str, callable]:
    """构建 (dataset, subset) → 适配器构造函数映射"""
    registry: dict[str, callable] = {}

    for s in TBENCH_SUSETS:
        registry[f"toolbench.{s}".lower()] = lambda _s=s: ToolBenchSubset(subset=_s)

    for group in TREX_GROUPS:
        registry[f"toolrex.{group}".lower()] = lambda _g=group: ToolRexGroupSubset(subset=_g)

    for sub in TREX_TASKS:
        registry[f"toolrex.{sub}".lower()] = lambda _s=sub: ToolRexSubset(subset=_s)

    return registry


_REGISTRY = _build_registry()


def get_dataset(dataset: str = None, cfg=None, **kwargs) -> BaseDataset:
    """按点路径名称获取数据集实例。

    示例::

        get_dataset("toolrex.apigen")
        get_dataset("toolbench.G1")

    Args:
        dataset: 点路径名称，为 None 时从 cfg.dataset 读取
        cfg: 显式传入的 Config 实例，为 None 时使用全局 exconfig

    Returns:
        BaseDataset 子类实例，首次访问数据时自动加载
    """
    from tool_retrieval.config import exconfig as _default_cfg

    key = (dataset or (cfg or _default_cfg).dataset).lower()

    if key not in _REGISTRY:
        available = sorted(_REGISTRY.keys())
        raise ValueError(
            f"Unknown dataset: '{key}'\n" f"Available ({len(available)}):\n" + "\n".join(f"  - {k}" for k in available)
        )
    return _REGISTRY[key](**kwargs)


def list_datasets() -> None:
    """打印所有可用数据集（按 dataset 分组）"""
    groups: dict[str, list[str]] = {}
    for key in sorted(_REGISTRY):
        ds, subset = key.split(".", 1)
        groups.setdefault(ds, []).append(subset)

    print("=== Available Datasets ===\n")
    total = 0
    for ds, subsets in groups.items():
        print(f"{ds} ({len(subsets)}):")
        for s in subsets:
            print(f"  {s}")
        print()
        total += len(subsets)
    print(f"Total: {total} subsets")


__all__ = [
    "BaseDataset",
    "Document",
    "Query",
    "ToolHierarchy",
    "get_dataset",
    "list_datasets",
]
