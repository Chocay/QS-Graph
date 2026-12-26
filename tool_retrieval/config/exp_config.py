"""
基线公共配置

所有基线共用的默认参数、路径、评测指标集中在此管理。
各脚本通过 `from tool_retrieval.config import exconfig` 获取配置实例。
"""

import importlib.util
import os
from enum import Enum
from pathlib import Path

import tomli as tomllib
from dotenv import load_dotenv
from pydantic import BaseModel, Field, PrivateAttr

load_dotenv()


class EvalConfig(BaseModel):
    k_values: list[int] = Field(default_factory=lambda: [5, 10, 20])
    metric_names: list[str] = Field(default_factory=lambda: ["Recall", "Precision", "NDCG", "PassRate"])

    @property
    def metric_order(self) -> list[str]:
        return [f"{name}@{k}" for name in self.metric_names for k in self.k_values]


class EModel(Enum):
    PMLM = "sentence-transformers/paraphrase-MiniLM-L3-v2"
    BERT = "google-bert/bert-base-uncased"

    BGE_BASE = "BAAI/bge-base-en-v1.5"
    BGE_RANK = "BAAI/bge-reranker-base"

    TOOL_BENCH = "ToolBench/ToolBench_IR_bert_based_uncased"

    QWEN_EMBED = "Qwen/Qwen3-Embedding-0.6B"
    QWEN_EMBED_4B = "Qwen/Qwen3-Embedding-4B"
    QWEN_EMBED_8B = "Qwen/Qwen3-Embedding-8B"
    QWEN_RANK = "Qwen/Qwen3-Reranker-4B"

    TOOL_REX_EMBED = "Lux1997/Tool-Embed-0.6B"
    TOOL_REX_EMBED_4B = "Lux1997/Tool-Embed-4B"
    TOOL_REX_RANK = "Lux1997/Tool-Rank-4B"


class BaseRetrieverConfig(BaseModel):
    top_k: int = 20


class BM25Config(BaseRetrieverConfig):
    k1: float = 1.5
    b: float = 0.75


class DenseConfig(BaseRetrieverConfig):
    """稠密检索通用配置 — 所有 DenseBaseRetriever 子类共享"""

    model_name: str = EModel.BGE_BASE.value
    batch_size: int = 64
    device: str = "cuda"
    auto_gpu: bool = True
    enable_cache: bool = True
    max_seq_length: int = 1024


class QueryShotConfig(DenseConfig):
    # [cls | mean | max |...]
    pooling_mode: str | None = None
    # [synth | sampled | clean]
    qsrc: str = "synth"
    # [text |mean |svd |wght]
    mode: str = "mean"

    doc_alpha: float = 0.5
    max_shot: int | None = None


class QSIConfig(DenseConfig):
    """Query-Shot Intent Fusion 配置。"""

    # [synth | sampled | clean]
    qsrc: str = "synth"
    max_shot: int | None = None
    alpha: float = 0.5
    # fixed_anchor: 固定 alpha 的文档锚定原型
    # adaptive_evidence: 自适应融合
    intent_fusion_mode: str = "fixed_anchor"
    attention_temperature: float = 12.5
    low_evidence_doc_weight: float = 0.5
    max_intent_prototypes: int = 8
    intent_coverage_threshold: float = 0.95
    intent_cluster_device: str = "auto"
    intent_cluster_batch_size: int = 128


class QSGraphConfig(QSIConfig):
    """配置意图融合、图传播和可选的层级重排。"""

    intent_fusion_mode: str = "adaptive_evidence"
    graph_files: list[str] = Field(default_factory=list)
    graph_mode: str = "hierarchy"
    beta: float = 0.5
    layers: int = 1
    graph_lambda: float = 1
    hierarchy_edge_threshold: float = 0.0
    hierarchy_rerank: bool = False
    hierarchy_seed_k: int = 10
    hierarchy_gate_threshold: float = 0.55
    hierarchy_residual_scale: float = 2.0


class HybridConfig(DenseConfig):
    alpha: float = 0.5
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    # [score_minmax | rank | rrf]
    fusion_strategy: str = "score_minmax"


class DecomposeConfig(DenseConfig):
    orig_weight: float = 0.6


class RerankConfig(DenseConfig):
    reranker_name: str = EModel.BGE_RANK.value
    recall_k: int = 50


class TGRConfig(DenseConfig):
    num_layers: int = 1


class SGCConfig(QueryShotConfig):
    qsrc: str = ""
    beta: float = 0.5
    num_layers: int = 1


class GraphExpandConfig(QueryShotConfig):
    qsrc: str = ""
    seed_k: int = 5
    depth: int = 2
    alpha: float = 0.9
    recall_k: int = 50


class GraphAttnConfig(QueryShotConfig):
    qsrc: str = ""
    seed_k: int = 5
    depth: int = 2
    alpha: float = 0.9
    beta: float = 0.5
    recall_k: int = 50
    temperature: float = 1.0


# 检索器名称 → 配置类
_RETRIEVER_CFG_MAP: dict[str, type[BaseModel]] = {
    "bm25": BM25Config,
    "tfidf": BM25Config,
    "dense": DenseConfig,
    "hybrid": HybridConfig,
    "rerank": RerankConfig,
    "sgc": SGCConfig,
    "tgr": TGRConfig,
    "decompose": DecomposeConfig,
    "query-shot": QueryShotConfig,
    "qs-intent": QSIConfig,
    "qs-graph": QSGraphConfig,
    "graph-expn": GraphExpandConfig,
    "graph-attn": GraphAttnConfig,
    "toolrex": DenseConfig,
}


def retriever_cfg_cls(name: str) -> type[BaseModel]:
    """根据检索器名称返回对应的配置类"""
    cfg_cls = _RETRIEVER_CFG_MAP.get(name)
    if cfg_cls is None:
        raise ValueError(f"未知检索器 '{name}'，可选: {sorted(_RETRIEVER_CFG_MAP)}")
    return cfg_cls


class Config(BaseModel):
    # 实验配置元信息
    name: str = ""
    desc: str = ""

    # 若通过配置文件启动实验
    # 则根据名字加载检索器
    retriever: str = "dense"

    # 数据集选择 (点路径)
    # 例如 toolbench.[G1 | G2 | G3]
    # 例如 toolrex.[apibank | code]
    dataset: str = "toolbench.G1"

    # File names used by the historical standalone baseline scripts.
    corpus_file: str = "corpus.tsv"
    query_file: str = "test.query.txt"
    qrels_file: str = "qrels.test.tsv"

    eval: EvalConfig = Field(default_factory=EvalConfig)

    # 实验配方目录
    config_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2] / "recipes")

    # 私有字段：存储检索器配置实例
    _retriever_cfg: BaseRetrieverConfig = PrivateAttr(default_factory=BaseRetrieverConfig)

    def model_post_init(self, __context):
        """Pydantic v2 私有字段初始化钩子"""
        self._retriever_cfg = BaseRetrieverConfig()

    @property
    def retriever_cfg(self) -> BaseRetrieverConfig:
        """根据当前 retriever 名字动态返回配置实例"""
        cfg_cls = retriever_cfg_cls(self.retriever)
        if type(self._retriever_cfg) is not cfg_cls:
            self._retriever_cfg = cfg_cls()
        return self._retriever_cfg

    @retriever_cfg.setter
    def retriever_cfg(self, value: BaseRetrieverConfig):
        self._retriever_cfg = value

    @property
    def root_dir(self) -> Path:
        return self.config_dir.parent

    @property
    def cache_dir(self) -> Path:
        return self.root_dir / ".cache"

    # Compatibility accessors for the original standalone baseline scripts.
    # Core retrievers use ``retriever_cfg`` directly.
    @property
    def dense_cfg(self) -> DenseConfig:
        return self.retriever_cfg if isinstance(self.retriever_cfg, DenseConfig) else DenseConfig()

    @property
    def bm25_cfg(self) -> BM25Config:
        return self.retriever_cfg if isinstance(self.retriever_cfg, BM25Config) else BM25Config()

    @property
    def hybrid_alpha(self) -> float:
        return self.retriever_cfg.alpha if isinstance(self.retriever_cfg, HybridConfig) else HybridConfig().alpha

    @property
    def gcn(self):
        from types import SimpleNamespace

        return SimpleNamespace(num_layers=getattr(self.retriever_cfg, "num_layers", 1))

    @property
    def model_name(self) -> str:
        return self.dense_cfg.model_name

    @property
    def batch_size(self) -> int:
        return self.dense_cfg.batch_size

    @property
    def device(self) -> str:
        return self.dense_cfg.device

    @property
    def result_dir(self) -> Path:
        return self.root_dir / "results"

    @property
    def toolbench_dir(self) -> Path:
        return self.data_dir / "toolbench" / "G1"

    @property
    def corpus_path(self) -> Path:
        return self.toolbench_dir / "corpus.tsv"

    @property
    def query_path(self) -> Path:
        return self.toolbench_dir / "test.query.txt"

    @property
    def qrels_path(self) -> Path:
        return self.toolbench_dir / self.qrels_file

    @property
    def graph_path(self) -> Path:
        return self.data_dir / "toolbench" / "graph_edges.G1.json"

    @property
    def data_dir(self) -> Path:
        path = os.environ.get("QS_GRAPH_DATA_DIR")
        return Path(path).expanduser().resolve() if path else self.root_dir / "data"

    @property
    def query_synth_runs_dir(self) -> Path:
        return self.data_dir / ".query_synth_runs"

    @property
    def relation_judgments_dir(self) -> Path:
        return self.data_dir / ".relation_judgments"

    res_csv_filename: str = "results.csv"

    @property
    def res_csv_dir(self) -> Path:
        return self.result_dir

    @property
    def res_csv_path(self) -> Path:
        self.res_csv_dir.mkdir(parents=True, exist_ok=True)
        return self.res_csv_dir / self.res_csv_filename


# 全局单例

exconfig = Config()

_saved_state: dict | None = None


def _save_state():
    """保存当前 exconfig 状态"""
    global _saved_state
    _saved_state = {**exconfig.__dict__, **(exconfig.__pydantic_private__ or {})}


def _reset_state(cfg: Config):
    """恢复到 _save_state 保存的状态，清除实验间残留"""
    if _saved_state is None:
        _save_state()
    cfg.__dict__.update({k: v for k, v in _saved_state.items() if k in cfg.__dict__})
    cfg.__pydantic_private__.update({k: v for k, v in _saved_state.items() if k in (cfg.__pydantic_private__ or {})})


def _apply_overrides(cfg: Config, overrides: dict):
    """将 overrides 应用到指定的 Config 实例"""
    # 顶层标量字段
    for key, value in overrides.items():
        if key in Config.model_fields and not isinstance(value, dict):
            setattr(cfg, key, value)

    # retriever_cfg 子配置
    rc_overrides = overrides.get("retriever_cfg")
    if isinstance(rc_overrides, dict):
        rc = cfg.retriever_cfg
        for k, v in rc_overrides.items():
            if k in type(rc).model_fields:
                setattr(rc, k, v)


def load_config(overrides: dict) -> Config:
    """重置 exconfig 为默认值，再应用 overrides"""
    _reset_state(exconfig)
    _apply_overrides(exconfig, overrides)
    return exconfig


def _load_py(path: Path) -> dict:
    """加载 .py 配置文件

    约定：py 文件导出 `experiments` 列表（多实验），
    或直接导出顶层 dict（单实验配置覆盖项）。
    """
    spec = importlib.util.spec_from_file_location("_exp_cfg", path)
    modu = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modu)

    if hasattr(modu, "experiments"):
        return {"experiments": modu.experiments}
    # 退化：读所有非内置的顶层变量作为 overrides
    return {k: v for k, v in vars(modu).items() if not k.startswith("_")}


def _load_file(path: Path):
    """根据后缀加载配置文件（支持 .toml / .py）"""
    if path.suffix == ".py":
        result = _load_py(path)
    else:
        with open(path, "rb") as f:
            result = tomllib.load(f)
    # .py 文件执行时可能修改 exconfig，保存当前状态供 _reset_config 恢复
    _save_state()
    return result


def load_experiments(file_path: str) -> list[dict]:
    """加载实验配置，统一返回 list[dict]"""

    path = exconfig.root_dir / file_path
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {path}")

    raw = _load_file(path)
    if raw is None:
        raise ValueError(f"配置文件为空: {path}")

    # 多实验: {"experiments": [...]}  |  单实验: {...}
    if isinstance(raw, dict) and "experiments" in raw:
        return raw["experiments"]
    return raw if isinstance(raw, list) else [raw]


def load_named_config(file: str, exp_name: str = None) -> Config:
    """从配方目录加载配置文件。单实验直接加载，多实验按 exp_name 选取。"""
    path = exconfig.config_dir / file
    raw = _load_file(path)

    # 多实验文件: {"experiments": list}
    if isinstance(raw, list):
        experiments = raw
    elif isinstance(raw, dict) and "experiments" in raw:
        experiments = raw["experiments"]
    else:
        experiments = None

    if experiments is not None:
        if exp_name is None:
            names = [e.get("name", "?") for e in experiments]
            raise ValueError(f"该文件含多组实验，请指定 exp_name，可选: {names}")
        overrides = next(e for e in experiments if e["name"] == exp_name)
    else:
        overrides = raw or {}

    return load_config(overrides)
