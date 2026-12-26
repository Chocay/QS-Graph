"""
GTool 数据集模块

将 request-specific 图转换为 PyG Data 对象，用于训练和推理。

每个样本包含:
- x: 节点特征 (工具节点 + 请求节点)
- edge_index: 边索引
- request_node_mask: 请求节点标记
- gold_trajectory: ground truth 工具轨迹 (docid 列表)
- query_text: 请求文本
- tool_names: 工具名称列表
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, Batch

from baseline.gtool.graph_builder import (
    ToolGraphBuilder,
    _make_tool_key,
    build_global_graph,
    build_tool_id_mapping,
)


class GToolDataset(Dataset):
    """
    GTool 数据集

    将 train/test 数据转换为 request-specific 图的 PyG Data 对象。

    Args:
        data_path: train.json 或 test.json 路径
        graph_builder: ToolGraphBuilder 实例 (已 build)
        max_samples: 最大样本数 (用于调试), None 表示全部
    """

    def __init__(
        self,
        data_path: Path,
        graph_builder: ToolGraphBuilder,
        max_samples: Optional[int] = None,
    ):
        self.graph_builder = graph_builder

        print(f"Loading data from {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            self.raw_data = json.load(f)

        if max_samples is not None:
            self.raw_data = self.raw_data[:max_samples]

        # 预处理: 过滤掉没有有效工具的数据
        self.samples = []
        for item in self.raw_data:
            tool_docids = []
            tool_names = []
            for api in item['api_list']:
                key = _make_tool_key(api)
                if key in graph_builder.tool_to_id:
                    docid = graph_builder.tool_to_id[key]
                    if docid in graph_builder.docid_to_idx:
                        tool_docids.append(docid)
                        tool_names.append(f"{api['tool_name']}::{api['api_name']}")

            if len(tool_docids) >= 1:
                self.samples.append({
                    'query_id': item.get('query_id'),
                    'query_text': item['query'],
                    'tool_docids': tool_docids,
                    'tool_names': tool_names,
                })

        print(f"Loaded {len(self.samples)} samples (filtered from {len(self.raw_data)})")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Data:
        """
        返回单个样本的 PyG Data 对象

        Returns:
            Data with attributes:
                x: [num_nodes, dim] 节点特征
                edge_index: [2, num_edges] 边索引
                request_node_mask: [num_nodes] bool
                gold_trajectory: [num_tools] long tensor (ground truth docid indices)
                tool_docids: list of docids
                tool_names: list of tool name strings
                query_text: str
                query_id: int
        """
        sample = self.samples[idx]

        # 构建 request-specific 图
        graph = self.graph_builder.build_request_graph(
            query_text=sample['query_text'],
            tool_docids=sample['tool_docids'],
        )

        # 转换为 PyG Data
        x = torch.tensor(graph['x'], dtype=torch.float32)
        edge_index = torch.tensor(graph['edge_index'], dtype=torch.long)

        # 请求节点标记
        num_nodes = x.shape[0]
        request_node_mask = torch.zeros(num_nodes, dtype=torch.bool)
        request_node_mask[graph['request_node_idx']] = True

        # Ground truth 轨迹: docid 列表 (保持原始顺序)
        gold_trajectory = torch.tensor(sample['tool_docids'], dtype=torch.long)

        data = Data(
            x=x,
            edge_index=edge_index,
            request_node_mask=request_node_mask,
            gold_trajectory=gold_trajectory,
        )

        # 附加元数据 (不参与计算)
        data.tool_docids = sample['tool_docids']
        data.tool_names = sample['tool_names']
        data.query_text = sample['query_text']
        data.query_id = sample['query_id']

        return data


def collate_gtool_samples(batch: List[Data]) -> Batch:
    """
    自定义 collate 函数，将多个 Data 合并为 Batch

    处理 string 和 list 等非 tensor 属性
    """
    # 分离 tensor 和非 tensor 属性
    for data in batch:
        data.tool_docids_list = data.tool_docids
        data.tool_names_list = data.tool_names
        data.query_text_list = data.query_text
        data.query_id_list = data.query_id
        del data.tool_docids
        del data.tool_names
        del data.query_text
        del data.query_id

    return Batch.from_data_list(batch)


class MDPLEdgeSampler:
    """
    Missing Dependency Prediction 边采样器

    - 正样本: 存在的边 (可能被 mask)
    - 负样本: 不存在的边
    - 平衡采样 α 对正负样本

    Args:
        mask_ratio: ρ, 边被 mask 的概率
        sample_size: α, 正负样本对数量
    """

    def __init__(self, mask_ratio: float = 0.1, sample_size: int = 4):
        self.mask_ratio = mask_ratio
        self.sample_size = sample_size

    def sample_edges(
        self,
        edge_index: torch.Tensor,
        num_nodes: int,
    ) -> Dict[str, torch.Tensor]:
        """
        采样正负边对

        Args:
            edge_index: [2, E] 现有边
            num_nodes: 节点数

        Returns:
            dict with:
                pos_edges: [2, α] 正样本边 (被 mask 的边)
                neg_edges: [2, α] 负样本边 (不存在的边)
                pos_labels: [α] 全 1
                neg_labels: [α] 全 0
        """
        num_edges = edge_index.shape[1]
        device = edge_index.device

        if num_edges == 0:
            # 没有边时，生成空 tensor
            return {
                'pos_edges': torch.zeros(2, 0, dtype=torch.long, device=device),
                'neg_edges': torch.zeros(2, 0, dtype=torch.long, device=device),
                'pos_labels': torch.zeros(0, dtype=torch.float, device=device),
                'neg_labels': torch.zeros(0, dtype=torch.float, device=device),
            }

        # 正样本: 从现有边中采样
        num_pos = min(self.sample_size, num_edges)
        pos_indices = torch.randperm(num_edges, device=device)[:num_pos]
        pos_edges = edge_index[:, pos_indices]

        # 负样本: 随机生成不存在的边
        existing_edges = set(zip(edge_index[0].tolist(), edge_index[1].tolist()))
        neg_edges_list = []
        max_attempts = num_pos * 10
        attempts = 0

        while len(neg_edges_list) < num_pos and attempts < max_attempts:
            src = torch.randint(0, num_nodes, (num_pos,), device=device)
            dst = torch.randint(0, num_nodes, (num_pos,), device=device)
            for s, d in zip(src.tolist(), dst.tolist()):
                if s != d and (s, d) not in existing_edges:
                    neg_edges_list.append((s, d))
                    if len(neg_edges_list) >= num_pos:
                        break
            attempts += 1

        if neg_edges_list:
            neg_edges = torch.tensor(neg_edges_list, dtype=torch.long, device=device).T
        else:
            neg_edges = torch.zeros(2, 0, dtype=torch.long, device=device)

        return {
            'pos_edges': pos_edges,
            'neg_edges': neg_edges,
            'pos_labels': torch.ones(pos_edges.shape[1], dtype=torch.float, device=device),
            'neg_labels': torch.zeros(neg_edges.shape[1], dtype=torch.float, device=device),
        }


if __name__ == '__main__':
    from baseline.gtool.config import gtool_cfg

    # 测试图构建
    builder = ToolGraphBuilder(
        corpus_path=gtool_cfg.corpus_path,
        text_encoder_name=gtool_cfg.text_encoder,
        device='cpu',
    )
    builder.build(gtool_cfg.train_data_path)

    # 测试数据集
    dataset = GToolDataset(
        data_path=gtool_cfg.train_data_path,
        graph_builder=builder,
        max_samples=10,
    )

    # 测试单个样本
    data = dataset[0]
    print(f"\nSample 0:")
    print(f"  x: {data.x.shape}")
    print(f"  edge_index: {data.edge_index.shape}")
    print(f"  request_node_mask: {data.request_node_mask.sum()} request nodes")
    print(f"  gold_trajectory: {data.gold_trajectory}")
    print(f"  tools: {data.tool_names}")
    print(f"  query: {data.query_text[:80]}...")

    # 测试 MDPL 采样
    sampler = MDPLEdgeSampler()
    edge_samples = sampler.sample_edges(data.edge_index, data.x.shape[0])
    print(f"\nMDPL samples:")
    print(f"  pos_edges: {edge_samples['pos_edges'].shape}")
    print(f"  neg_edges: {edge_samples['neg_edges'].shape}")
