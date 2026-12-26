"""
Retriever Layer — 统一检索抽象
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from pydantic import BaseModel
from tqdm import tqdm

from tool_retrieval.config import BaseRetrieverConfig
from tool_retrieval.dataset import BaseDataset


@dataclass
class SearchResult:
    """单个 query 的检索结果"""

    docids: list[str]
    scores: list[float]

    def top_k(self, k: int) -> "SearchResult":
        return SearchResult(docids=self.docids[:k], scores=self.scores[:k])

    def __len__(self) -> int:
        return len(self.docids)


@dataclass
class BatchSearchResult:
    """批量检索结果"""

    query_ids: list[str]
    results: list[SearchResult]

    def to_rankings(self, top_k: int = None) -> dict[str, list[str]]:
        rankings = {}
        for qid, result in zip(self.query_ids, self.results):
            rankings[qid] = result.docids[:top_k] if top_k else result.docids
        return rankings

    def __len__(self) -> int:
        return len(self.query_ids)


class BaseRetriever(ABC):
    """检索器抽象基类 — 稀疏检索（BM25/TF-IDF）直接继承此类"""

    name: str = "base"
    model_tag: str = ""

    # 子类声明自己的配置类
    cfg_cls: type[BaseRetrieverConfig] = BaseRetrieverConfig
    retriever_cfg: BaseRetrieverConfig | None = None

    def __init__(self, **kwargs):
        from tool_retrieval.config import exconfig

        self.retriever_cfg = self.retriever_overrides(exconfig.retriever_cfg, **kwargs)

    @property
    def method_name(self) -> str:
        """检索方法名称，子类覆盖"""
        return self.name

    @property
    def settings(self) -> str:
        """`模型,关键参数1,关键参数2`格式，子类覆盖"""
        return "None"

    def retriever_overrides(self, config: BaseRetrieverConfig, **kwargs) -> BaseRetrieverConfig:
        """将 kwargs 中的参数覆盖到 config 中，返回新的 config 实例。

        如果传入的 config 类型与 self.cfg_cls 不匹配，
        则基于 cfg_cls 从 kwargs 构建新实例（忽略 config 中的值）。
        """
        if not isinstance(config, self.cfg_cls):
            config = self.cfg_cls()

        overrides = {k: v for k, v in kwargs.items() if k in self.cfg_cls.model_fields}
        return config.model_copy(update=overrides)

    @classmethod
    def config_tostr(cls, config: BaseRetrieverConfig, exclude: set[str] | None = None) -> str:
        """将 config 转为键值对字符串，exclude 指定不输出的字段"""
        if exclude is None:
            from tool_retrieval.config import DenseConfig

            exclude = set(DenseConfig.model_fields) if isinstance(config, DenseConfig) else set()

        return " ".join(f"{k}={v}" for k, v in config.model_dump(exclude=exclude).items() if v is not None)

    @abstractmethod
    def build_index(self, data: BaseDataset) -> None: ...

    @abstractmethod
    def batch_search(self, queries: list[str], top_k: int, show_progress: bool) -> list[SearchResult]: ...

    def retrieve(self, data: BaseDataset, top_k: int, show_progress: bool = True) -> BatchSearchResult:
        self.build_index(data)
        query_texts = [q.query_text for q in data.test_queries]
        query_ids = [q.query_id for q in data.test_queries]
        results = self.batch_search(query_texts, top_k=top_k, show_progress=show_progress)
        return BatchSearchResult(query_ids=query_ids, results=results)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
