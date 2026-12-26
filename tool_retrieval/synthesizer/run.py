"""
批量分轮次查询合成 — CLI 入口

为每个工具从不同视角合成多条查询。
每轮批量处理 batch_size 个工具，保存独立子文件，最终聚合。

用法:
    # Tool-REX apibank
    python -m tool_retrieval.synthesizer.run

    # 指定参数
    python -m tool_retrieval.synthesizer.run --dataset toolrex.apibank --batch_size 20 --num_rounds 3

    # 调试模式
    python -m tool_retrieval.synthesizer.run --limit 20 --batch_size 5
"""

import argparse
import logging


def main():
    parser = argparse.ArgumentParser(
        description="批量分轮次为工具合成查询（基于 LLM 结构化响应）"
    )
    parser.add_argument(
        "--dataset", "-d", type=str, default="toolrex.apibank",
        help="数据集点路径 (toolrex.apibank / toolbench.G1 / ...)",
    )
    parser.add_argument(
        "--batch_size", type=int, default=20,
        help="每次 LLM 请求处理的工具数量",
    )
    parser.add_argument(
        "--num_rounds", type=int, default=3,
        help="合成轮次数，每轮一个视角",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="只处理前 N 个工具（调试用）",
    )
    parser.add_argument(
        "--max_concurrency", type=int, default=20,
        help="最大并发数",
    )
    parser.add_argument(
        "--timeout", type=int, default=120,
        help="请求超时秒数",
    )
    args = parser.parse_args()

    from tool_retrieval.synthesizer.config import SynthesizerConfig
    from tool_retrieval.synthesizer.synthesize import run_synthesis
    from tool_retrieval.utils.m_logging import setup_logging

    setup_logging(level=logging.INFO)

    config = SynthesizerConfig(
        dataset=args.dataset,
        batch_size=args.batch_size,
        num_rounds=args.num_rounds,
        max_concurrency=args.max_concurrency,
        timeout=args.timeout,
        limit=args.limit,
    )

    # 执行合成
    final_output = run_synthesis(config)
    print(f"\n✅ 合成完成，输出文件: {final_output}")


if __name__ == "__main__":
    main()
