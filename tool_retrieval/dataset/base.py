"""
Dataset Layer — 统一数据抽象

BaseDataset 是数据集的唯一接口：
- 子类实现抽象方法提供数据
- 外部通过属性和方法访问数据，无需关心加载细节
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


def load_queryshot_jsonl(path: str) -> dict[str, list[str]]:
    """加载 query-shot JSONL → {docid: [query_text, ...]}"""
    examples: dict[str, list[str]] = {}
    with open(path) as f:
        for line in f:
            item: dict = json.loads(line.strip())
            docid = str(item.get("docid", item.get("id", "")))
            texts = []
            for q in item.get("queries", []):
                texts.append(q.get("query", q) if isinstance(q, dict) else q)
            if texts:
                examples[docid] = texts
    return examples


@dataclass
class Query:
    """查询基类"""

    query_id: str
    query_text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Document(ABC):
    """文档基类"""

    docid: str
    name: str
    category: str = ""  # 所属类别
    doc_text: str = ""  # 原始文档
    metadata: dict[str, Any] = field(default_factory=dict)

    @abstractmethod
    def to_text(self) -> str:
        """解析 doc_text，转为结构化文本表示"""
        ...


@dataclass(frozen=True)
class ToolHierarchy:
    """domain-category-tool 三层结构的数据集无关表示。"""

    tool_to_category: dict[str, str]
    category_to_domain: dict[str, str]
    category_texts: dict[str, str]
    domain_texts: dict[str, str]


class BaseDataset(ABC):
    """数据集基类 — 子类必须实现三个抽象方法

    数据在首次访问时自动加载并缓存。
    """

    def __init__(self, name: str):
        self.name = name.lower().replace("-", "_")

        # 缓存（None 表示未加载）
        self._corpus: dict[str, Document] | None = None
        self._test_data: list[tuple[Query, list[str]]] | None = None
        self._train_data: list[tuple[Query, list[str]]] | None = None

    @abstractmethod
    def _get_corpus(self) -> dict[str, Document]:
        """返回全量工具语料 {docid: Document}"""
        ...

    @abstractmethod
    def get_test_data(self) -> list[tuple[Query, list[str]]]:
        """返回测试数据 [(Query, [docid, ...]), ...]"""
        ...

    @abstractmethod
    def get_train_data(self) -> list[tuple[Query, list[str]]]:
        """返回训练数据 [(Query, [docid, ...]), ...]"""
        ...

    @abstractmethod
    def available_subsets(self) -> list[str]:
        """返回可用的子集"""
        ...

    # 辅助数据加载（子类按需覆写）

    def load_queryshot(self, source: str) -> dict[str, list[str]]:
        """加载指定来源的 query-shot 数据 {docid: [query_text, ...]}

        source: "sampled" / "synth" / "clean" 等
        """
        return {}

    def load_toolgraph(self) -> list[tuple[str, str, str]] | None:
        """加载工具依赖图三元组 [(src_docid, relation, dst_docid), ...]"""
        return None

    def load_tool_hierarchy(self) -> ToolHierarchy | None:
        """加载 domain-category-tool 层级；数据不足时返回 None。"""
        return None

    def load_decomposed(self) -> dict[str, list[str]] | None:
        """加载分解查询 {query_id: [step_text, ...]}"""
        return None

    # 各数据独立惰性加载

    @property
    def corpus(self) -> dict[str, Document]:
        if self._corpus is None:
            self._corpus = self._get_corpus()
        return self._corpus

    @property
    def test_data(self) -> list[tuple[Query, list[str]]]:
        if self._test_data is None:
            self._test_data = self.get_test_data()
        return self._test_data

    @property
    def train_data(self) -> list[tuple[Query, list[str]]]:
        if self._train_data is None:
            self._train_data = self.get_train_data()
        return self._train_data

    @property
    def test_queries(self) -> list[Query]:
        return [q for q, _ in self.test_data]

    @property
    def test_labels(self) -> dict[str, list[str]]:
        return {q.query_id: labels for q, labels in self.test_data if labels}

    @property
    def train_queries(self) -> list[Query]:
        return [q for q, _ in self.train_data]

    @property
    def train_labels(self) -> dict[str, list[str]]:
        return {q.query_id: labels for q, labels in self.train_data if labels}

    # 查找

    def doc_by_id(self, docid: str) -> Document | None:
        return self.corpus.get(docid)

    def query_by_id(self, query_id: str) -> Query | None:
        for q in self.test_queries:
            if q.query_id == query_id:
                return q
        return None

    def __len__(self) -> int:
        return len(self.test_queries)

    def __repr__(self) -> str:
        c = len(self._corpus) if self._corpus is not None else "?"
        t = len(self._test_data) if self._test_data is not None else "?"
        r = len(self._train_data) if self._train_data is not None else "?"
        return f"{self.__class__.__name__}(name='{self.name}', corpus={c}, test={t}, train={r})"
