"""
GTool 主入口

用法:
    # 训练
    python -m baseline.gtool.run_gtool --mode train

    # 推理 + 评测
    python -m baseline.gtool.run_gtool --mode eval --checkpoint baseline/gtool/checkpoints/gtool_best.pt

    # 小规模验证 (调试)
    python -m baseline.gtool.run_gtool --mode train --max_train_samples 100 --max_test_samples 50
"""

import sys
import argparse
from pathlib import Path

import torch

from baseline.gtool.config import GToolConfig, gtool_cfg
from baseline.gtool.graph_builder import ToolGraphBuilder
from baseline.gtool.dataset import GToolDataset
from baseline.gtool.model import GToolModel
from baseline.gtool.trainer import GToolTrainer
from baseline.gtool.inference import run_inference


def setup_args() -> argparse.ArgumentParser:
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='GTool: Graph Enhanced Tool Planning',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        '--mode', type=str, choices=['train', 'eval', 'train_eval'],
        default='train', help='运行模式 (default: train)',
    )
    parser.add_argument(
        '--checkpoint', type=str, default=None,
        help='模型 checkpoint 路径 (eval 模式必需)',
    )

    # 数据
    parser.add_argument('--data_dir', type=str, default=None, help='数据目录')
    parser.add_argument('--max_train_samples', type=int, default=None, help='最大训练样本数 (调试用)')
    parser.add_argument('--max_test_samples', type=int, default=None, help='最大测试样本数 (调试用)')

    # 模型
    parser.add_argument('--llm_model', type=str, default=None, help='LLM 模型名称')
    parser.add_argument('--gnn_layers', type=int, default=None, help='GNN 层数')
    parser.add_argument('--hidden_dim', type=int, default=None, help='隐藏层维度')

    # 训练
    parser.add_argument('--batch_size', type=int, default=None, help='训练 batch size')
    parser.add_argument('--num_epochs', type=int, default=None, help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=None, help='学习率')
    parser.add_argument('--save_dir', type=str, default=None, help='checkpoint 保存目录')

    # 推理
    parser.add_argument('--infer_batch_size', type=int, default=8, help='推理 batch size')
    parser.add_argument('--max_infer_batches', type=int, default=None, help='最大推理 batch 数')

    # 设备
    parser.add_argument('--device', type=str, default=None, help='计算设备 (cuda/cpu)')

    return parser


def merge_config(args: argparse.Namespace) -> GToolConfig:
    """将命令行参数合并到配置"""
    exconfig = GToolConfig()

    # 应用命令行覆盖
    if args.data_dir is not None:
        exconfig.data_dir = Path(args.data_dir)
    if args.max_train_samples is not None:
        exconfig.train.max_train_samples = args.max_train_samples
    if args.llm_model is not None:
        exconfig.llm.model_name = args.llm_model
    if args.gnn_layers is not None:
        exconfig.gnn.num_layers = args.gnn_layers
    if args.hidden_dim is not None:
        exconfig.gnn.hidden_dim = args.hidden_dim
    if args.batch_size is not None:
        exconfig.train.batch_size = args.batch_size
    if args.num_epochs is not None:
        exconfig.train.num_epochs = args.num_epochs
    if args.learning_rate is not None:
        exconfig.train.learning_rate = args.learning_rate
    if args.device is not None:
        exconfig.device = args.device

    return exconfig


def print_banner(exconfig: GToolConfig, mode: str) -> None:
    """打印启动信息"""
    print("=" * 60)
    print(f"GTool: Graph Enhanced Tool Planning")
    print("=" * 60)
    print(f"Mode: {mode}")
    print(f"LLM: {exconfig.llm.model_name}")
    print(f"Text Encoder: {exconfig.text_encoder}")
    print(f"GNN Layers: {exconfig.gnn.num_layers}")
    print(f"Hidden Dim: {exconfig.gnn.hidden_dim}")
    print(f"Device: {exconfig.device}")
    if mode in ('train', 'train_eval'):
        print(f"Batch Size: {exconfig.train.batch_size}")
        print(f"Epochs: {exconfig.train.num_epochs}")
        print(f"Learning Rate: {exconfig.train.learning_rate}")
        if exconfig.train.max_train_samples:
            print(f"Max Train Samples: {exconfig.train.max_train_samples}")
    print("=" * 60)


def run_train(exconfig: GToolConfig, args: argparse.Namespace) -> GToolModel:
    """训练流程"""
    print("\n[1/4] Building tool graph...")
    builder = ToolGraphBuilder(
        corpus_path=exconfig.corpus_path,
        text_encoder_name=exconfig.text_encoder,
        device=exconfig.device,
    )
    builder.build(exconfig.train_data_path)

    stats = builder.get_stats()
    print(f"\nGraph stats: {stats}")

    print("\n[2/4] Creating dataset...")
    train_dataset = GToolDataset(
        data_path=exconfig.train_data_path,
        graph_builder=builder,
        max_samples=exconfig.train.max_train_samples,
    )

    print("\n[3/4] Initializing model...")
    model = GToolModel(exconfig)
    param_counts = model.count_params()
    print(f"\nParameter counts:")
    for name, count in param_counts.items():
        print(f"  {name}: {count:,}")

    print("\n[4/4] Training...")
    trainer = GToolTrainer(model, exconfig)

    # 如果有 checkpoint, 加载它
    if args.checkpoint:
        trainer.load_checkpoint(Path(args.checkpoint))

    save_dir = Path(args.save_dir) if args.save_dir else exconfig.checkpoint_dir
    trainer.train(
        train_dataset=train_dataset,
        num_epochs=exconfig.train.num_epochs,
        save_dir=save_dir,
    )

    return model, builder


def run_eval(exconfig: GToolConfig, args: argparse.Namespace, builder: ToolGraphBuilder = None) -> dict:
    """推理 + 评测"""
    if args.checkpoint is None:
        print("Error: --checkpoint is required for eval mode")
        sys.exit(1)

    # 构建图 (如果没有传入)
    if builder is None:
        print("\n[1/3] Building tool graph...")
        builder = ToolGraphBuilder(
            corpus_path=exconfig.corpus_path,
            text_encoder_name=exconfig.text_encoder,
            device=exconfig.device,
        )
        # 对于 eval, 需要从训练数据构建图
        builder.build(exconfig.train_data_path)

    print("\n[2/3] Loading model...")
    model = GToolModel(exconfig)

    # 设置查询编码器 (用于全量 corpus 检索)
    model._query_encoder = builder.encoder

    # 加载 checkpoint
    trainer = GToolTrainer(model, exconfig)
    trainer.load_checkpoint(Path(args.checkpoint))

    print("\n[3/3] Running inference + evaluation...")
    test_dataset = GToolDataset(
        data_path=exconfig.test_data_path,
        graph_builder=builder,
        max_samples=args.max_test_samples,
    )

    # 运行推理 (全量 corpus 检索)
    results = run_inference(
        model=model,
        test_dataset=test_dataset,
        graph_builder=builder,
        batch_size=args.infer_batch_size,
        max_batches=args.max_infer_batches,
    )

    # 保存 retrieval metrics 到 results.csv (与其他基线一致)
    from tool_retrieval.utils.utils import save_baseline_results
    output_dir = exconfig.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_baseline_results(
        metrics=results['retrieval'],
        rankings=results['rankings'],
        output_dir=str(output_dir),
        method_name='GTool',
    )

    return results


def main():
    parser = setup_args()
    args = parser.parse_args()

    # 合并配置
    exconfig = merge_config(args)

    # 打印信息
    print_banner(exconfig, args.mode)

    # 运行
    if args.mode == 'train':
        run_train(exconfig, args)
    elif args.mode == 'eval':
        run_eval(exconfig, args)
    elif args.mode == 'train_eval':
        model, builder = run_train(exconfig, args)
        run_eval(exconfig, args, builder=builder)


if __name__ == '__main__':
    main()
