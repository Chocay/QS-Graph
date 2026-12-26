#!/usr/bin/env python3
"""
实验编排器 — 根据配置文件批量执行实验
"""

import sys
import time
from argparse import ArgumentParser


def run_one(exp: dict, cfg=None) -> dict[str, float]:
    """执行单组实验，返回 metrics

    Args:
        exp: 实验配置字典
        cfg: 显式传入的 Config 实例，为 None 时使用全局 exconfig
    """
    from tool_retrieval.config import load_config
    from tool_retrieval.config.exp_config import _apply_overrides
    from tool_retrieval.dataset import get_dataset
    from tool_retrieval.evaluator.experiment import Experiment
    from tool_retrieval.retriever import get_retriever

    if cfg is None:
        # 单进程模式：沿用全局 exconfig
        cfg = load_config(exp)
    else:
        # 并行模式：传入独立 Config，原地应用 overrides
        _apply_overrides(cfg, exp)

    name = exp.get("name", "unnamed")
    print(f"{'-' * 60}")
    print(f"dataset={cfg.dataset}\nretriever={cfg.retriever}")
    print(f"{'-' * 60}")

    dataset = get_dataset(cfg=cfg)
    retriever = get_retriever(cfg.retriever, cfg=cfg)
    exp_runner = Experiment(dataset, retriever)

    t0 = time.time()
    metrics = exp_runner.run()
    elapsed = time.time() - t0

    print(f"[{name}] 完成，耗时 {elapsed:.1f}s\n\n")
    return metrics


def main():
    p = ArgumentParser(description="实验编排器")
    p.add_argument("file", help="实验配方路径（相对仓库根目录，如 recipes/on_toolbench/query_shot_on_dense.pyml.py）")
    p.add_argument("--name", "-n", help="只运行指定实验名")
    p.add_argument("--list", "-l", action="store_true", help="列出实验名")
    args = p.parse_args()

    from tool_retrieval.config import load_experiments

    experiments = load_experiments(args.file)

    if args.list:
        print(f"\n{args.file} 中的实验:")
        for exp in experiments:
            name = exp.get("name", "unnamed")
            desc = exp.get("desc", "")
            print(f"  {name:24s} {desc}")
        return

    # 筛选
    if args.name:
        experiments = [e for e in experiments if e.get("name") == args.name]
        if not experiments:
            sys.exit(f"未找到实验: {args.name}")

    print(f"共 {len(experiments)} 组实验待执行\n")

    results: dict[str, any] = {}
    for i, exp in enumerate(experiments, 1):
        name = exp.get("name", f"exp_{i}")
        desc = exp.get("desc", "")

        print(f"[{i}/{len(experiments)}] {name}" + (f": {desc}" if desc else ""))

        metrics = run_one(exp)
        results[name] = metrics

    # 汇总
    print(f"{'-' * 60}")
    print("全部完成")

    for name, metrics in results.items():
        preview = " | ".join(f"{k}={v:.4f}" for k, v in list(metrics.items())[:4])
        print(f"{name}: \t{preview}")

    print(f"{'-' * 60}")


if __name__ == "__main__":
    main()
