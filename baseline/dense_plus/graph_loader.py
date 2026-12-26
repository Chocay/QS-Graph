"""
图数据加载与查询工具

加载 build_graph/result/graph_edges.G1.json 中的工具关系图，
提供邻居查询、类别索引等功能，供图增强检索方法使用。
"""

import json
import csv
from pathlib import Path
from typing import Dict, List, Tuple, Set, Optional
from collections import defaultdict

from tool_retrieval.config import exconfig


class ToolGraph:
    """工具关系图"""

    def __init__(self, graph_path: Optional[str] = None, corpus_path: Optional[str] = None):
        """
        Args:
            graph_path: graph_edges.G1.json 路径
            corpus_path: corpus_deduplicate.tsv 路径
        """
        graph_path = Path(graph_path) if graph_path else exconfig.graph_path
        corpus_path = Path(corpus_path) if corpus_path else exconfig.corpus_path

        # category -> [(src_docid, dst_docid), ...]
        self.category_edges: Dict[str, List[Tuple[int, int]]] = {}
        # docid -> category
        self.docid_to_category: Dict[int, str] = {}
        # category -> [docid, ...]
        self.category_docids: Dict[str, List[int]] = defaultdict(list)
        # docid -> set of neighbor docids (bidirectional)
        self.neighbors: Dict[int, Set[int]] = defaultdict(set)
        # docid -> set of (neighbor, edge_type)
        self.neighbors_typed: Dict[int, Set[Tuple[int, str]]] = defaultdict(set)

        self._load_graph(graph_path)
        self._load_corpus(corpus_path)
        self._build_index()

    def _load_graph(self, graph_path: Path):
        with open(graph_path, 'r') as f:
            raw = json.load(f)
        for cat, edges in raw.items():
            self.category_edges[cat] = [(e[0], e[1]) for e in edges]

    def _load_corpus(self, corpus_path: Path):
        seen = set()
        with open(corpus_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            next(reader)  # skip header
            for row in reader:
                if len(row) >= 2:
                    docid = int(row[0])
                    if docid not in seen:
                        seen.add(docid)
                        content = json.loads(row[1])
                        cat = content.get('category_name', '')
                        self.docid_to_category[docid] = cat
                        self.category_docids[cat].append(docid)

    def _build_index(self):
        """构建双向邻居索引"""
        for cat, edges in self.category_edges.items():
            for src, dst in edges:
                self.neighbors[src].add(dst)
                self.neighbors[dst].add(src)
                self.neighbors_typed[src].add((dst, 'outgoing'))
                self.neighbors_typed[dst].add((src, 'incoming'))

    def get_neighbors(self, docid: int) -> Set[int]:
        """获取 docid 的所有邻居"""
        return self.neighbors.get(docid, set())

    def get_category(self, docid: int) -> str:
        """获取 docid 所属类别"""
        return self.docid_to_category.get(docid, '')

    def get_category_docids(self, category: str) -> List[int]:
        """获取类别下所有 docid"""
        return self.category_docids.get(category, [])

    def get_degree(self, docid: int) -> int:
        """获取节点度数"""
        return len(self.neighbors.get(docid, set()))

    def get_categories(self) -> List[str]:
        """获取所有类别"""
        return list(self.category_docids.keys())

    def get_edges_in_category(self, category: str) -> List[Tuple[int, int]]:
        """获取类别内所有边"""
        return self.category_edges.get(category, [])

    def get_edge_count(self, docid: int) -> Dict[str, int]:
        """获取 docid 的各类边数量"""
        counts = defaultdict(int)
        for _, etype in self.neighbors_typed.get(docid, set()):
            counts[etype] += 1
        return dict(counts)

    @property
    def total_edges(self) -> int:
        return sum(len(e) for e in self.category_edges.values())

    @property
    def total_nodes(self) -> int:
        return len(self.docid_to_category)

    def __repr__(self):
        return (f"ToolGraph(nodes={self.total_nodes}, edges={self.total_edges}, "
                f"categories={len(self.category_docids)})")


def load_graph(graph_path: Optional[str] = None,
               corpus_path: Optional[str] = None) -> ToolGraph:
    """加载工具关系图的便捷函数"""
    return ToolGraph(graph_path, corpus_path)
