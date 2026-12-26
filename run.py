#!/usr/bin/env python3
"""
统一 CLI — python run.py -d <dataset.subset> -m <method> [options]

示例:
    python run.py -m bm25
    python run.py -d toolrex.apigen -m dense --model_name BAAI/bge-base-en-v1.5
    python run.py -d toolbench.G1 -m hybrid
    python run.py -m sgc
    python run.py --list
"""

from argparse import ArgumentParser
import sys

from tool_retrieval.config import EModel, exconfig
from tool_retrieval.dataset import get_dataset, list_datasets
from tool_retrieval.retriever import get_retriever, list_retrievers
from tool_retrieval.evaluator.experiment import Experiment


def build_parser():
    p = ArgumentParser(description="Tool Retrieval Experiment Runner")
    p.add_argument("--method", "-m", default=exconfig.retriever, help="检索器方法 (bm25 / dense / query-shot / ...)")
    p.add_argument("--dataset", "-d", default=exconfig.dataset, help="数据集 (点路径: toolbench.G1 / toolrex.apigen / ...)")
    p.add_argument("--top_k", type=int, default=20)
    p.add_argument("--no_save", action="store_true")

    # Dense 通用
    p.add_argument("--model_name", default=EModel.BGE_BASE.value)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--no_auto_gpu", dest="auto_gpu", action="store_false")

    # BM25
    p.add_argument("--k1", type=float, default=1.5)
    p.add_argument("--b", type=float, default=0.75)

    # Hybrid
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--fusion_strategy", default="score_minmax", choices=["score_minmax", "rank", "rrf"])

    # Rerank
    p.add_argument("--reranker_name", default=EModel.BGE_RANK.value)
    p.add_argument("--recall_k", type=int, default=50)

    # Graph
    p.add_argument("--seed_k", type=int, default=5)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--num_layers", type=int, default=1)
    p.add_argument("--graph_lambda", type=float, default=0.5)
    p.add_argument("--beta", type=float, default=0.5)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--temperature", type=float, default=1.0)

    # Query-shot
    p.add_argument("--qsrc", default="synth")
    p.add_argument("--mode", default="mean", choices=["text", "mean"])
    p.add_argument("--doc_alpha", type=float, default=0.5)
    p.add_argument(
        "--intent_fusion_mode",
        default=None,
        choices=["fixed_anchor", "adaptive_evidence"],
    )
    p.add_argument(
        "--graph_mode",
        default=None,
        choices=["hierarchy", "tool_edges"],
        help="QS-Graph 离线索引使用的图结构",
    )
    p.add_argument(
        "--no_hierarchy_rerank",
        dest="hierarchy_rerank",
        action="store_false",
        default=None,
        help="关闭 QS-Graph 的查询门控层级补分",
    )
    p.add_argument("--graph_files", nargs="+", action="extend", metavar="JSON",
                   help="传入多个子图谱进行合并")
    p.add_argument("--hierarchy_edge_threshold", type=float, default=None)

    # 工具
    p.add_argument("--list", action="store_true")
    p.add_argument("--gpu_status", action="store_true")
    p.add_argument("--model_status", action="store_true")

    return p


def build_retriever(args: ArgumentParser):
    method = args.method.lower()
    kwargs = {
        k: v
        for k, v in vars(args).items()
        if k != "method" and v is not None
    }
    return get_retriever(method, **kwargs)


def main():
    args = build_parser().parse_args()

    if args.list:
        list_datasets()
        list_retrievers()
        return

    if args.gpu_status:
        from tool_retrieval.utils.gpu import print_gpu_status

        print_gpu_status()
        return

    if args.model_status:
        from tool_retrieval.utils.model_pool import list_cached

        list_cached()
        return

    dataset = get_dataset(args.dataset)
    retriever = build_retriever(args)

    Experiment(dataset, retriever).run(save=not args.no_save)


if __name__ == "__main__":
    main()
