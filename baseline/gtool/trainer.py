"""冻结语言模型，联合优化工具规划和依赖预测损失，更新图编码器和投影层。"""

import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch_geometric.data import Batch as PyGBatch

from baseline.gtool.config import GToolConfig, gtool_cfg
from baseline.gtool.model import GToolModel
from baseline.gtool.dataset import GToolDataset, collate_gtool_samples, MDPLEdgeSampler


class GToolTrainer:
    """
    GTool 训练器

    Args:
        model: GToolModel 实例
        config: GToolConfig 配置
    """

    def __init__(self, model: GToolModel, config: GToolConfig = gtool_cfg):
        self.model = model
        self.config = config
        self.device = config.device

        # 优化器: 只优化 GNN + 投影层
        trainable_params = model.get_trainable_params()
        self.optimizer = AdamW(
            trainable_params,
            lr=config.train.learning_rate,
            weight_decay=config.train.weight_decay,
        )

        # 学习率调度器
        self.scheduler = None  # 在 train() 中根据步数初始化

        # MDPL 边采样器
        self.edge_sampler = MDPLEdgeSampler(
            mask_ratio=config.mdpl.mask_ratio,
            sample_size=config.mdpl.sample_size,
        )

        # 训练状态
        self.global_step = 0
        self.best_loss = float('inf')

    def save_checkpoint(self, path: Path, epoch: int, loss: float) -> None:
        """保存 checkpoint"""
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            'epoch': epoch,
            'global_step': self.global_step,
            'gnn_state_dict': self.model.gnn.state_dict(),
            'projection_state_dict': self.model.projection.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'config': self.config.model_dump(),
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved: {path}")

    def load_checkpoint(self, path: Path) -> None:
        """加载 checkpoint"""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.gnn.load_state_dict(checkpoint['gnn_state_dict'])
        self.model.projection.load_state_dict(checkpoint['projection_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.global_step = checkpoint.get('global_step', 0)
        print(f"Checkpoint loaded: {path} (step={self.global_step})")

    def _prepare_planning_batch(
        self,
        batch: PyGBatch,
    ) -> tuple:
        """
        准备 tool planning 的 prompts 和 targets

        Returns:
            (batch, prompts, targets)
        """
        prompts = []
        targets = []

        # 从 batch 中恢复单个样本的信息
        for i in range(batch.num_graphs):
            # 获取单个图的 tool_names 和 query_text
            tool_names = batch.tool_names_list[i] if hasattr(batch, 'tool_names_list') else []
            query_text = batch.query_text_list[i] if hasattr(batch, 'query_text_list') else ""
            gold_trajectory = batch.gold_trajectory[i]

            # 构建 prompt 和 target
            prompt = self.model.build_planning_prompt(tool_names, query_text)
            # target: 用 tool_names 的顺序作为轨迹
            target = self.model.build_trajectory_target(tool_names)

            prompts.append(prompt)
            targets.append(target)

        return batch, prompts, targets

    def _prepare_mdpl_batch(
        self,
        batch: PyGBatch,
    ) -> tuple:
        """
        准备 MDPL 的边样本

        Returns:
            (batch, tool1_names, tool2_names, edge_labels)
        """
        # 对 batch 中的每个图采样边
        all_tool1 = []
        all_tool2 = []
        all_labels = []

        # 简化: 对整个 batch 使用统一的边采样
        edge_samples = self.edge_sampler.sample_edges(
            batch.edge_index,
            batch.x.shape[0],
        )

        # 合并正负样本
        if edge_samples['pos_edges'].shape[1] > 0:
            all_edges = torch.cat([edge_samples['pos_edges'], edge_samples['neg_edges']], dim=1)
            all_labels = torch.cat([edge_samples['pos_labels'], edge_samples['neg_labels']])
        elif edge_samples['neg_edges'].shape[1] > 0:
            all_edges = edge_samples['neg_edges']
            all_labels = edge_samples['neg_labels']
        else:
            # 没有边样本
            empty = torch.zeros(2, 0, dtype=torch.long, device=self.device)
            return batch, [], [], torch.tensor([], device=self.device)

        # 获取工具名称 (使用 batch 中的 node_to_graph 映射)
        tool1_names = []
        tool2_names = []

        # 从 batch 中获取 tool_names_list
        if hasattr(batch, 'tool_names_list'):
            # 合并所有工具名称
            all_tool_names = []
            for names in batch.tool_names_list:
                all_tool_names.extend(names)

            for j in range(all_edges.shape[1]):
                src_idx = all_edges[0, j].item()
                dst_idx = all_edges[1, j].item()
                t1 = all_tool_names[src_idx] if src_idx < len(all_tool_names) else f"tool_{src_idx}"
                t2 = all_tool_names[dst_idx] if dst_idx < len(all_tool_names) else f"tool_{dst_idx}"
                tool1_names.append(t1)
                tool2_names.append(t2)
        else:
            for j in range(all_edges.shape[1]):
                tool1_names.append(f"tool_{all_edges[0, j].item()}")
                tool2_names.append(f"tool_{all_edges[1, j].item()}")

        return batch, tool1_names, tool2_names, all_labels

    def train_step(self, batch: PyGBatch) -> Dict[str, float]:
        """
        单步训练

        Args:
            batch: PyG Batch

        Returns:
            loss dict: {total, planning, mdpl}
        """
        self.model.train()

        # 准备 planning 数据
        batch, prompts, targets = self._prepare_planning_batch(batch)

        # 准备 MDPL 数据
        _, tool1_names, tool2_names, edge_labels = self._prepare_mdpl_batch(batch)

        # GNN 编码 → graph token (只计算一次，复用)
        h_G = self.model.encode_graph(batch)
        graph_emb = self.model.project_graph_token(h_G)

        # 计算 L_TL (传入 graph_emb 避免重复计算)
        loss_tl = self.model.forward_planning(batch, prompts, targets, graph_emb=graph_emb)

        # 计算 L_MDPL
        loss_mdpl = torch.tensor(0.0, device=self.device)
        if len(tool1_names) > 0 and len(edge_labels) > 0:
            loss_mdpl = self.model.forward_mdpl(
                graph_emb, tool1_names, tool2_names, edge_labels,
            )

        # 合并损失
        lambda_mdpl = self.config.mdpl.lambda_weight
        loss = loss_tl + lambda_mdpl * loss_mdpl

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(
            self.model.get_trainable_params(),
            self.config.train.max_grad_norm,
        )

        self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        self.global_step += 1

        return {
            'total': loss.item(),
            'planning': loss_tl.item(),
            'mdpl': loss_mdpl.item(),
        }

    def train(
        self,
        train_dataset: GToolDataset,
        num_epochs: Optional[int] = None,
        save_dir: Optional[Path] = None,
    ) -> None:
        """
        完整训练流程

        Args:
            train_dataset: GToolDataset
            num_epochs: 训练轮数 (默认从 config)
            save_dir: checkpoint 保存目录
        """
        if num_epochs is None:
            num_epochs = self.config.train.num_epochs
        if save_dir is None:
            save_dir = self.config.checkpoint_dir
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # DataLoader
        loader = DataLoader(
            train_dataset,
            batch_size=self.config.train.batch_size,
            shuffle=True,
            collate_fn=collate_gtool_samples,
            num_workers=0,
            drop_last=True,
        )

        # 学习率调度器
        total_steps = len(loader) * num_epochs
        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=self.config.train.learning_rate * 0.01,
        )

        # 训练循环
        print(f"\n{'='*60}")
        print(f"Starting GTool training")
        print(f"  Epochs: {num_epochs}")
        print(f"  Batch size: {self.config.train.batch_size}")
        print(f"  Total steps: {total_steps}")
        print(f"  Save dir: {save_dir}")
        print(f"{'='*60}\n")

        for epoch in range(num_epochs):
            epoch_start = time.time()
            epoch_losses = {'total': 0, 'planning': 0, 'mdpl': 0}
            num_batches = 0

            for batch_idx, batch in enumerate(loader):
                # 移到 GPU
                batch = batch.to(self.device)

                # 训练步
                losses = self.train_step(batch)

                # 累积损失
                for k in epoch_losses:
                    epoch_losses[k] += losses[k]
                num_batches += 1

                # 打印日志
                if self.global_step % self.config.train.log_every == 0:
                    avg_losses = {k: v / num_batches for k, v in epoch_losses.items()}
                    print(
                        f"  Step {self.global_step:>6d} | "
                        f"Loss: {avg_losses['total']:.4f} "
                        f"(plan: {avg_losses['planning']:.4f}, "
                        f"mdpl: {avg_losses['mdpl']:.4f})"
                    )

                # 保存 checkpoint
                if self.global_step % self.config.train.save_every == 0:
                    ckpt_path = save_dir / f"gtool_step{self.global_step}.pt"
                    self.save_checkpoint(ckpt_path, epoch, avg_losses['total'])

            # Epoch 结束
            epoch_time = time.time() - epoch_start
            avg_losses = {k: v / max(num_batches, 1) for k, v in epoch_losses.items()}

            print(
                f"\nEpoch {epoch+1}/{num_epochs} | "
                f"Time: {epoch_time:.1f}s | "
                f"Avg Loss: {avg_losses['total']:.4f} "
                f"(plan: {avg_losses['planning']:.4f}, "
                f"mdpl: {avg_losses['mdpl']:.4f})\n"
            )

            # 保存 best
            if avg_losses['total'] < self.best_loss:
                self.best_loss = avg_losses['total']
                self.save_checkpoint(save_dir / "gtool_best.pt", epoch, avg_losses['total'])

        # 保存最终模型
        self.save_checkpoint(save_dir / "gtool_final.pt", num_epochs - 1, avg_losses['total'])
        print("Training complete!")


if __name__ == '__main__':
    from baseline.gtool.config import gtool_cfg
    from baseline.gtool.graph_builder import ToolGraphBuilder

    # 构建图
    builder = ToolGraphBuilder(
        corpus_path=gtool_cfg.corpus_path,
        text_encoder_name=gtool_cfg.text_encoder,
        device='cpu',
    )
    builder.build(gtool_cfg.train_data_path)

    # 创建数据集 (小规模测试)
    dataset = GToolDataset(
        data_path=gtool_cfg.train_data_path,
        graph_builder=builder,
        max_samples=16,
    )

    # 初始化模型
    model = GToolModel(gtool_cfg)

    # 初始化训练器
    trainer = GToolTrainer(model, gtool_cfg)

    # 测试单步训练
    from torch.utils.data import DataLoader
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        collate_fn=collate_gtool_samples,
    )
    batch = next(iter(loader))
    batch = batch.to(gtool_cfg.device)

    losses = trainer.train_step(batch)
    print(f"\nTest train step:")
    print(f"  Total loss: {losses['total']:.4f}")
    print(f"  Planning loss: {losses['planning']:.4f}")
    print(f"  MDPL loss: {losses['mdpl']:.4f}")
