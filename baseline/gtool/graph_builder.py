"""
工具图构建模块

从 train.json 的 api_list 构建全局工具图，并为每个请求生成 request-specific 图。

- Tool Graph: G = {V, E}, 节点=工具, 边=依赖关系
- Request-Specific Graph: G(q) = V ∪ {v_{n+1}}, 所有节点连向请求节点
"""

import json
import csv
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def _make_tool_key(tool: dict) -> str:
    """生成工具唯一标识: tool_name::api_name"""
    return f"{tool['tool_name']}::{tool['api_name']}"


def _make_docid(tool: dict, tool_to_id: Dict[str, int]) -> Optional[int]:
    """从工具字典获取 docid (整数 ID)"""
    key = _make_tool_key(tool)
    return tool_to_id.get(key)


def build_tool_id_mapping(corpus_path: Path) -> Tuple[Dict[str, int], Dict[int, dict]]:
    """
    从 corpus.tsv 构建 tool_key -> docid 映射和 docid -> tool_info 映射

    Returns:
        tool_to_id: {tool_key: docid}
        id_to_tool: {docid: {tool_name, api_name, category_name, api_description, ...}}
    """
    tool_to_id = {}
    id_to_tool = {}

    with open(corpus_path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f, delimiter='\t')
        header = next(reader)
        seen = set()
        for row in reader:
            if len(row) < 2:
                continue
            docid = int(row[0])
            if docid in seen:
                continue
            seen.add(docid)
            content = json.loads(row[1])
            key = _make_tool_key(content)
            if key not in tool_to_id:
                tool_to_id[key] = docid
            id_to_tool[docid] = content

    return tool_to_id, id_to_tool


def build_global_graph(
    train_data: List[dict],
    tool_to_id: Dict[str, int],
) -> Tuple[List[Tuple[int, int]], Dict[int, int]]:
    """
    从训练数据构建全局有向工具图

    对每个 query 的 api_list，按现有顺序构建有向边:
    api_list[i] → api_list[i+1]

    Args:
        train_data: train.json 数据列表
        tool_to_id: tool_key -> docid 映射

    Returns:
        edges: [(src_docid, dst_docid), ...] 有向边列表
        edge_weights: {(src, dst): count} 边权重 (出现次数)
    """
    edge_weights: Dict[Tuple[int, int], int] = defaultdict(int)

    for item in train_data:
        api_list = item['api_list']
        # 将 api_list 转为 docid 序列
        docids = []
        for api in api_list:
            key = _make_tool_key(api)
            if key in tool_to_id:
                docids.append(tool_to_id[key])

        # 按顺序构建有向边
        for i in range(len(docids) - 1):
            src, dst = docids[i], docids[i + 1]
            if src != dst:
                edge_weights[(src, dst)] += 1

    edges = list(edge_weights.keys())
    return edges, dict(edge_weights)


def build_request_graph(
    query_text: str,
    tool_docids: List[int],
    edges: List[Tuple[int, int]],
    node_features: np.ndarray,
    docid_to_idx: Dict[int, int],
    text_encoder: SentenceTransformer,
) -> dict:
    """
    构建 request-specific 工具图 G(q)

    - 添加请求节点 v_{n+1}，属性 = f(query_text)
    - 所有工具节点 → 请求节点 的有向边
    - 保留工具间的原有边

    Args:
        query_text: 用户请求文本
        tool_docids: 该请求涉及的工具 docid 列表
        edges: 全局图的边列表
        node_features: 全局节点特征矩阵 (num_unique_tools, dim)
        docid_to_idx: docid -> 特征矩阵行索引
        text_encoder: 文本编码器

    Returns:
        dict with keys:
            x: [num_nodes+1, dim] 节点特征 (最后一行是请求节点)
            edge_index: [2, num_edges] 边索引 (PyG 格式)
            request_node_idx: 请求节点在 x 中的索引
            tool_node_indices: 工具节点在 x 中的索引列表
    """
    # 构建该请求的节点集合
    tool_set = set(tool_docids)
    # 过滤只保留涉及的工具之间的边
    local_edges = [(s, d) for s, d in edges if s in tool_set and d in tool_set]

    # 构建 docid -> local index 映射
    all_docids = list(tool_set)
    docid_to_local = {docid: i for i, docid in enumerate(all_docids)}
    num_tools = len(all_docids)

    # 节点特征: 工具节点
    tool_indices = [docid_to_idx[d] for d in all_docids if d in docid_to_idx]
    if len(tool_indices) < num_tools:
        # 过滤掉不在 docid_to_idx 中的
        all_docids = [d for d in all_docids if d in docid_to_idx]
        docid_to_local = {docid: i for i, docid in enumerate(all_docids)}
        num_tools = len(all_docids)
        tool_indices = [docid_to_idx[d] for d in all_docids]

    x_tools = node_features[tool_indices]  # (num_tools, dim)

    # 请求节点特征
    target_dim = x_tools.shape[1]
    query_feat = text_encoder.encode(
        query_text,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    # 维度保护: 确保 query 特征与 node_features 维度一致
    if query_feat.ndim > 1:
        query_feat = query_feat.flatten()
    if query_feat.shape[0] != target_dim:
        if query_feat.shape[0] > target_dim:
            query_feat = query_feat[:target_dim]
        else:
            query_feat = np.pad(query_feat, (0, target_dim - query_feat.shape[0]))
    x_query = query_feat.reshape(1, -1)  # (1, dim)

    # 合并: [工具节点; 请求节点]
    x = np.concatenate([x_tools, x_query], axis=0)  # (num_tools+1, dim)
    request_node_idx = num_tools  # 最后一个节点

    # 构建边
    src_nodes = []
    dst_nodes = []

    # 工具间原有边
    for s, d in local_edges:
        if s in docid_to_local and d in docid_to_local:
            src_nodes.append(docid_to_local[s])
            dst_nodes.append(docid_to_local[d])

    # 所有工具节点 → 请求节点
    for i in range(num_tools):
        src_nodes.append(i)
        dst_nodes.append(request_node_idx)

    edge_index = np.array([src_nodes, dst_nodes], dtype=np.int64)

    return {
        'x': x,
        'edge_index': edge_index,
        'request_node_idx': request_node_idx,
        'tool_node_indices': list(range(num_tools)),
        'tool_docids': all_docids,
    }


def build_request_graphs_batch(
    queries: List[dict],
    tool_to_id: Dict[str, int],
    id_to_tool: Dict[int, dict],
    edges: List[Tuple[int, int]],
    node_features: np.ndarray,
    docid_to_idx: Dict[int, int],
    text_encoder: SentenceTransformer,
) -> List[dict]:
    """
    批量构建 request-specific 图

    Args:
        queries: [{query_id, query, api_list}, ...]
        tool_to_id, id_to_tool: 工具映射
        edges: 全局图边
        node_features: 节点特征
        docid_to_idx: docid -> 特征索引
        text_encoder: 文本编码器

    Returns:
        graphs: [graph_dict, ...]
    """
    graphs = []
    for item in queries:
        api_list = item['api_list']
        tool_docids = []
        for api in api_list:
            key = _make_tool_key(api)
            if key in tool_to_id:
                tool_docids.append(tool_to_id[key])

        if not tool_docids:
            continue

        graph = build_request_graph(
            query_text=item['query'],
            tool_docids=tool_docids,
            edges=edges,
            node_features=node_features,
            docid_to_idx=docid_to_idx,
            text_encoder=text_encoder,
        )
        graph['query_id'] = item.get('query_id')
        graph['query_text'] = item['query']
        graph['gold_trajectory'] = tool_docids  # 作为 ground truth
        graphs.append(graph)

    return graphs


class ToolGraphBuilder:
    """
    工具图构建器 - 封装整个图构建流程

    Usage:
        builder = ToolGraphBuilder(corpus_path, text_encoder_name)
        builder.load_or_build(train_data_path)
        graph = builder.build_request_graph(query_text, tool_docids)
    """

    def __init__(
        self,
        corpus_path: Path,
        text_encoder_name: str = "BAAI/bge-base-en-v1.5",
        device: str = "cuda",
        cache_dir: Optional[Path] = None,
    ):
        self.corpus_path = corpus_path
        self.text_encoder_name = text_encoder_name
        self.device = device
        self.cache_dir = cache_dir

        # 加载工具映射
        self.tool_to_id, self.id_to_tool = build_tool_id_mapping(corpus_path)
        self.docids = sorted(self.id_to_tool.keys())
        self.docid_to_idx = {d: i for i, d in enumerate(self.docids)}

        # 图数据 (延迟构建)
        self.edges: Optional[List[Tuple[int, int]]] = None
        self.edge_weights: Optional[Dict[Tuple[int, int], int]] = None
        self.node_features: Optional[np.ndarray] = None

        # 文本编码器
        self._encoder: Optional[SentenceTransformer] = None

    @property
    def encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            print(f"Loading text encoder: {self.text_encoder_name}")
            self._encoder = SentenceTransformer(self.text_encoder_name, device=self.device)
        return self._encoder

    def encode_node_features(self) -> np.ndarray:
        """
        编码所有工具的描述文本为节点特征

        Returns:
            node_features: (num_tools, dim) numpy array
        """
        texts = []
        for docid in self.docids:
            tool = self.id_to_tool[docid]
            text = self._tool_to_text(tool)
            texts.append(text)

        print(f"Encoding {len(texts)} tool descriptions...")
        features = self.encoder.encode(
            texts,
            batch_size=256,
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        return features

    @staticmethod
    def _tool_to_text(tool: dict) -> str:
        """
        将工具信息转换为可检索的文本 (与 Dense baseline 一致)

        Args:
            tool: 工具字典

        Returns:
            文本表示
        """
        parts = [
            f"Tool: {tool['tool_name']}",
            f"API: {tool['api_name']}",
            f"Category: {tool.get('category_name', '')}",
            f"Description: {tool.get('api_description', '')}",
        ]

        required_params = tool.get('required_parameters', [])
        if required_params:
            params = [p.get('name', '') for p in required_params if p.get('name')]
            if params:
                parts.append(f"Required parameters: {', '.join(params)}")

        optional_params = tool.get('optional_parameters', [])
        if optional_params:
            params = [p.get('name', '') for p in optional_params if p.get('name')]
            if params:
                parts.append(f"Optional parameters: {', '.join(params)}")

        parts.append(f"Method: {tool.get('method', '')}")
        return " ".join(parts)

    def build(self, train_data_path: Path) -> None:
        """
        从训练数据构建全局图

        Args:
            train_data_path: train.json 路径
        """
        # 加载训练数据
        print(f"Loading training data from {train_data_path}")
        with open(train_data_path, 'r', encoding='utf-8') as f:
            train_data = json.load(f)
        print(f"Loaded {len(train_data)} training queries")

        # 构建全局图
        print("Building global tool graph...")
        self.edges, self.edge_weights = build_global_graph(train_data, self.tool_to_id)
        print(f"Graph: {len(self.docids)} nodes, {len(self.edges)} edges")

        # 编码节点特征
        self.node_features = self.encode_node_features()
        print(f"Node features shape: {self.node_features.shape}")

    def build_request_graph(
        self,
        query_text: str,
        tool_docids: List[int],
    ) -> dict:
        """
        为单个请求构建 request-specific 图

        Args:
            query_text: 请求文本
            tool_docids: 相关工具 docid 列表

        Returns:
            graph dict (see build_request_graph function)
        """
        assert self.edges is not None, "Call build() first"
        return build_request_graph(
            query_text=query_text,
            tool_docids=tool_docids,
            edges=self.edges,
            node_features=self.node_features,
            docid_to_idx=self.docid_to_idx,
            text_encoder=self.encoder,
        )

    def get_stats(self) -> dict:
        """获取图统计信息"""
        stats = {
            'num_nodes': len(self.docids),
            'num_edges': len(self.edges) if self.edges else 0,
            'feature_dim': self.node_features.shape[1] if self.node_features is not None else 0,
        }
        if self.edge_weights:
            weights = list(self.edge_weights.values())
            stats['avg_edge_weight'] = sum(weights) / len(weights)
            stats['max_edge_weight'] = max(weights)
        return stats


if __name__ == '__main__':
    from baseline.gtool.config import gtool_cfg

    builder = ToolGraphBuilder(
        corpus_path=gtool_cfg.corpus_path,
        text_encoder_name=gtool_cfg.text_encoder,
        device='cpu',  # 测试用 CPU
    )
    builder.build(gtool_cfg.train_data_path)

    stats = builder.get_stats()
    print("\nGraph Statistics:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
