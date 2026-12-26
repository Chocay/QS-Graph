"""GTool 的模型、采样和训练配置。"""

from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

from tool_retrieval.config import exconfig


class GNNConfig(BaseModel):
    """GNN 编码器配置"""
    num_layers: int = 3
    hidden_dim: int = 768        # 匹配 bge-base 输出维度
    num_heads: int = 4           # TransformerConv attention heads
    dropout: float = 0.1


class MDPLConfig(BaseModel):
    """Missing Dependency Prediction with LLMs 配置"""
    mask_ratio: float = 0.1      # 边被 mask 的概率
    sample_size: int = 4         # 正负样本对采样数
    lambda_weight: float = 0.1   # MDPL loss 权重


class TrainConfig(BaseModel):
    """训练配置"""
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    num_epochs: int = 10
    warmup_steps: int = 100
    max_grad_norm: float = 1.0
    gradient_accumulation_steps: int = 4
    save_every: int = 500        # 每 N 步保存 checkpoint
    log_every: int = 10          # 每 N 步打印 loss
    max_train_samples: Optional[int] = None  # None = 全量; 设值限制样本数用于调试


class LLMConfig(BaseModel):
    """LLM 配置"""
    model_name: str = "Qwen/Qwen3-4B"  # Phase 1: 小模型验证
    max_new_tokens: int = 256
    temperature: float = 0.1
    # 特殊 token
    graph_token: str = "[graph]"
    graph_end_token: str = "[/graph]"


class GToolConfig(BaseModel):
    """GTool 主配置"""
    # 子配置
    gnn: GNNConfig = Field(default_factory=GNNConfig)
    mdpl: MDPLConfig = Field(default_factory=MDPLConfig)
    train: TrainConfig = Field(default_factory=TrainConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    # 文本编码器 (用于生成节点特征)
    text_encoder: str = "BAAI/bge-base-en-v1.5"
    device: str = "cuda"

    # 路径
    base_dir: Path = Field(default_factory=lambda: Path(__file__).resolve().parent)
    data_dir: Path = Field(default_factory=lambda: exconfig.toolbench_dir)

    @property
    def root_dir(self) -> Path:
        return self.base_dir.parent.parent

    @property
    def cache_dir(self) -> Path:
        return self.base_dir / "cache"

    @property
    def checkpoint_dir(self) -> Path:
        return self.base_dir / "checkpoints"

    @property
    def output_dir(self) -> Path:
        return self.base_dir / "output"

    @property
    def train_data_path(self) -> Path:
        return self.data_dir / "train.json"

    @property
    def test_data_path(self) -> Path:
        return self.data_dir / "test.json"

    @property
    def corpus_path(self) -> Path:
        return self.data_dir / "corpus.tsv"


# 全局单例
gtool_cfg = GToolConfig()
