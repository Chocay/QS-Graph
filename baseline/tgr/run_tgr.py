"""
TGR 端到端运行脚本

流程:
  1. 使用 LLM 构建依赖图，或加载已有图
  2. GCN 更新嵌入
  3. 检索 + 评估

用法:
  # LLM 方法
  python -m baseline.tgr.run_tgr --data_dir data/toolbench/G1 --output_dir results --method llm

  # discriminator 模式尚未实现，调用时会抛出 NotImplementedError。

  # 只做 GCN + 评估 (图已存在)
  python -m baseline.tgr.run_tgr --data_dir data/toolbench/G1 --output_dir results --eval_only --graph_path results/llm_graph_edges.json
"""

import sys
import json
import argparse
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tool_retrieval.config import exconfig


# Step 1: 构建依赖图

def build_graph_llm(corpus_path: str, qrels_path: str, output_path: str,
                    test_tools_only: bool = True) -> str:
    """用 LLM 判断依赖关系，构建依赖图"""
    import asyncio
    from tool_retrieval.llm_client import LLMConfig
    from baseline.tgr.llm_dependency_judge import (
        load_tool_apis, get_test_tools, batch_judge_dependencies
    )

    print("=" * 60)
    print("Step 1: Building dependency graph (LLM)")
    print("=" * 60)

    config = LLMConfig()

    # 获取目标工具
    if test_tools_only:
        target_tools = get_test_tools(corpus_path, qrels_path)
        print(f"Test set tools: {len(target_tools)}")
    else:
        target_tools = None
        print("Using all tools in corpus")

    # 加载 APIs
    tool_apis = load_tool_apis(corpus_path, target_tools)
    print(f"Loaded {sum(len(v) for v in tool_apis.values())} APIs from {len(tool_apis)} tools")

    # LLM 判断
    graph = asyncio.run(batch_judge_dependencies(tool_apis, config=config))

    # 保存
    save_data = {cat: [[s, d] for s, d in edges] for cat, edges in graph.items()}
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, indent=2)
    print(f"Saved to {output_path}")

    return output_path


def build_graph_discriminator(corpus_path: str, output_path: str,
                              model_path: str = None) -> str:
    """判别器建图入口尚未实现，调用时抛出 NotImplementedError。"""
    from baseline.tgr.discriminator_judge import batch_judge_with_discriminator

    print("=" * 60)
    print("Step 1: Building dependency graph (Discriminator)")
    print("=" * 60)

    raise NotImplementedError(
        "判别器方法尚未实现。请参考论文 Section 3.1 和 tgr/discriminator_judge.py。"
        "需要: (1) TDI300K 数据集 (2) 训练 BERT 判别器"
    )


# Step 2: GCN 更新嵌入

def run_gcn(doc_embeddings: np.ndarray, graph_path: str, corpus_path: str,
            num_layers: int = 1) -> np.ndarray:
    """用 GCN 更新 API 嵌入"""
    from baseline.tgr.gcn import apply_gcn_to_embeddings

    print("\n" + "=" * 60)
    print("Step 2: Applying GCN to update embeddings")
    print("=" * 60)

    return apply_gcn_to_embeddings(
        doc_embeddings, graph_path, corpus_path,
        num_layers=num_layers, verbose=True,
    )


# Step 3: 检索 + 评估

def run_evaluation(gcn_embeddings: np.ndarray, docids: list, query_ids: list,
                   query_texts: list, qrels: dict,
                   output_dir: str, method_name: str,
                   device: str = 'cuda') -> dict:
    """检索并评估"""
    from baseline.tgr.tgr_retriever import run_tgr

    print("\n" + "=" * 60)
    print("Step 3: Retrieval and evaluation")
    print("=" * 60)

    metrics = run_tgr(
        gcn_embeddings=gcn_embeddings,
        docids=docids,
        query_ids=query_ids,
        query_texts=query_texts,
        qrels=qrels,
        output_dir=output_dir,
        top_k=20,
        method_name=method_name,
        device=device,
    )
    return metrics


# Main

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='TGR End-to-End Runner')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='数据目录')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出目录')
    parser.add_argument('--method', type=str, choices=['llm', 'discriminator'],
                        help='依赖识别方法: llm 或 discriminator')
    parser.add_argument('--eval_only', action='store_true',
                        help='只做 GCN + 评估 (跳过图构建)')
    parser.add_argument('--graph_path', type=str, default=None,
                        help='依赖图路径 (eval_only 模式必填)')
    parser.add_argument('--model_path', type=str, default=None,
                        help='判别器模型路径')
    parser.add_argument('--model_name', type=str, default=exconfig.model_name,
                        help='向量模型名称')
    parser.add_argument('--device', type=str, default=exconfig.device)
    parser.add_argument('--num_layers', type=int, default=exconfig.gcn.num_layers, help='GCN 层数')
    parser.add_argument('--all_tools', action='store_true',
                        help='对全量工具建图 (默认只用测试集工具)')

    args = parser.parse_args()

    if not args.method and not args.eval_only:
        parser.error("必须指定 --method (llm/discriminator) 或 --eval_only")

    # 路径配置
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)

    corpus_path = data_dir / exconfig.corpus_file
    query_path = data_dir / exconfig.query_file
    qrels_path = data_dir / exconfig.qrels_file

    # Step 0: 编码文档和查询
    from baseline.dense_baseline import DenseRetriever
    from tool_retrieval.utils.utils import load_and_prepare_data, load_qrels

    docids, doc_texts, query_ids, query_texts, qrels, _ = load_and_prepare_data(str(data_dir))
    qrels = load_qrels(qrels_path)

    retriever = DenseRetriever(model_name=args.model_name, device=args.device)
    retriever.encode_documents(docids, doc_texts)
    query_embeddings = retriever.encode_queries(query_texts)

    start_time = time.time()

    if args.eval_only:
        if not args.graph_path:
            parser.error("--eval_only 模式需要指定 --graph_path")
        graph_path = Path(args.graph_path)
        gcn_embeddings = run_gcn(retriever.doc_embeddings, str(graph_path), str(corpus_path), args.num_layers)
        method_name = f'Dense+TGR ({graph_path.name})'
        run_evaluation(gcn_embeddings, docids, query_ids, query_texts, qrels,
                       str(output_dir), method_name, args.device)

    elif args.method == 'llm':
        graph_path = output_dir / 'llm_graph_edges.json'
        build_graph_llm(str(corpus_path), str(qrels_path), str(graph_path),
                        test_tools_only=not args.all_tools)
        gcn_embeddings = run_gcn(retriever.doc_embeddings, str(graph_path), str(corpus_path), args.num_layers)
        run_evaluation(gcn_embeddings, docids, query_ids, query_texts, qrels,
                       str(output_dir), 'Dense + TGR-llm', args.device)

    elif args.method == 'discriminator':
        graph_path = output_dir / 'discriminator_graph_edges.json'
        build_graph_discriminator(str(corpus_path), str(graph_path), args.model_path)
        gcn_embeddings = run_gcn(retriever.doc_embeddings, str(graph_path), str(corpus_path), args.num_layers)
        run_evaluation(gcn_embeddings, docids, query_ids, query_texts, qrels,
                       str(output_dir), 'Dense + TGR-discriminator', args.device)

    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed:.1f}s")
