"""判别器接口占位。训练、加载及推理均未实现。"""

import json
import os
from typing import Dict, List, Tuple, Optional


def train_discriminator():
    """训练接口尚未实现，调用时抛出 NotImplementedError。"""
    raise NotImplementedError(
        "判别器训练尚未实现。请参考论文 Section 3.1 和 Appendix B。"
        "需要: (1) CodeSearchNet 数据集 (2) GPT-3.5 API (3) 人工标注数据"
    )


def load_discriminator(model_path: str):
    """加载接口尚未实现，调用时抛出 NotImplementedError。"""
    raise NotImplementedError(
        "判别器加载尚未实现。需要先完成 train_discriminator()。"
    )


def judge_with_discriminator(
    api_a_doc: dict,
    api_b_doc: dict,
    model,
) -> dict:
    """单对推理接口尚未实现，调用时抛出 NotImplementedError。"""
    raise NotImplementedError(
        "判别器推理尚未实现。请参考论文 Section 3.2。"
    )


def batch_judge_with_discriminator(
    tool_apis: dict,
    model_path: str = None,
    max_pairs_per_tool: int = 100,
    verbose: bool = True,
) -> Dict[str, List[Tuple[int, int]]]:
    """批量推理接口尚未实现，调用时抛出 NotImplementedError。"""
    model = load_discriminator(model_path)


    raise NotImplementedError(
        "批量判别器判断尚未实现。需要先完成判别器训练。"
    )


if __name__ == '__main__':
    print("判别器方法尚未实现。")
    print("请参考论文:")
    print("  - Section 3.1: Dependency Identification")
    print("  - Figure 3: Dataset construction pipeline")
    print("  - Appendix B: LLM prompts for dataset construction")
    print("  - Table 1: TDI300K dataset statistics")
