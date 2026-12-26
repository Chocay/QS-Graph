"""
ToolRex Retriever — 使用 Tool-Embed-0.6B 专用模型的稠密检索
"""

from tool_retrieval.retriever.dense import DenseRetriever
from tool_retrieval.config import EModel


class ToolRexRetriever(DenseRetriever):
    """ToolRex 稠密检索器 — 固定使用 Tool-Embed-0.6B 模型"""

    name = "ToolRex"

    def __init__(self, **kwargs):
        kwargs.setdefault("model_name", EModel.TOOL_REX_EMBED.value)
        super().__init__(**kwargs)


if __name__ == "__main__":
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment

    dataset = get_dataset()
    retriever = ToolRexRetriever()

    Experiment(dataset, retriever).run()
