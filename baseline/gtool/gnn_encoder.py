"""使用可配置层数的 TransformerConv 编码工具图，并提取图表示。"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from torch_geometric.data import Batch


class GToolGNN(nn.Module):
    """
    GTool GNN 编码器

    多层 TransformerConv，输出节点嵌入 h_i。
    请求节点 (最后一个节点) 的嵌入 h_{n+1} 作为 graph token h_G。

    Args:
        input_dim: 输入节点特征维度 (如 768 for bge-base)
        hidden_dim: 隐藏层维度
        output_dim: 输出维度
        num_layers: GNN 层数
        num_heads: TransformerConv 注意力头数
        dropout: Dropout 概率
    """

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 768,
        output_dim: int = 768,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        # 输入投影 (如果维度不匹配)
        self.input_proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()

        # TransformerConv 层
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.dropouts = nn.ModuleList()

        for i in range(num_layers):
            in_dim = hidden_dim
            out_dim = hidden_dim
            # TransformerConv: heads * out_channels = output dim
            conv = TransformerConv(
                in_channels=in_dim,
                out_channels=out_dim // num_heads,
                heads=num_heads,
                dropout=dropout,
                concat=True,  # heads * out_channels = hidden_dim
            )
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden_dim))
            self.dropouts.append(nn.Dropout(dropout))

        # 输出投影
        self.output_proj = nn.Linear(hidden_dim, output_dim) if hidden_dim != output_dim else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        request_node_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        前向传播

        Args:
            x: [N, input_dim] 节点特征
            edge_index: [2, E] 边索引
            request_node_mask: [N] bool tensor, True 表示是请求节点

        Returns:
            h_G: [batch_size, output_dim] graph token (请求节点嵌入)
        """
        # 输入投影
        h = self.input_proj(x)

        # 多层 GNN
        for i in range(self.num_layers):
            h_new = self.convs[i](h, edge_index)
            h_new = self.norms[i](h_new)
            h_new = F.gelu(h_new)
            h_new = self.dropouts[i](h_new)
            # 残差连接
            h = h + h_new

        # 输出投影
        h = self.output_proj(h)

        # 提取请求节点的嵌入作为 graph token
        h_G = h[request_node_mask]  # (batch_size, output_dim)

        return h_G

    def forward_batch(self, batch: Batch) -> torch.Tensor:
        """
        PyG Batch 前向传播

        Args:
            batch: PyG Batch, 包含:
                - x: [N_total, input_dim]
                - edge_index: [2, E_total]
                - request_node_mask: [N_total] bool

        Returns:
            h_G: [batch_size, output_dim] graph tokens
        """
        return self.forward(
            x=batch.x,
            edge_index=batch.edge_index,
            request_node_mask=batch.request_node_mask,
        )


class GToolGNNWithPooling(nn.Module):
    """
    GTool GNN 编码器 (带图级池化)

    除了请求节点的 graph token 外，还支持平均池化作为备选。
    用于 ablation study (w/o RS Node, 用 avg pooling 替代请求节点)。
    """

    def __init__(
        self,
        input_dim: int = 768,
        hidden_dim: int = 768,
        output_dim: int = 768,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.gnn = GToolGNN(input_dim, hidden_dim, output_dim, num_layers, num_heads, dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        request_node_mask: torch.Tensor,
        use_avg_pool: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            use_avg_pool: True 时用平均池化替代请求节点 (ablation)
        """
        # 获取所有节点嵌入
        h = self.gnn.input_proj(x)
        for i in range(self.gnn.num_layers):
            h_new = self.gnn.convs[i](h, edge_index)
            h_new = self.gnn.norms[i](h_new)
            h_new = F.gelu(h_new)
            h_new = self.gnn.dropouts[i](h_new)
            h = h + h_new
        h = self.gnn.output_proj(h)

        if use_avg_pool:
            # 平均池化所有节点 (ablation: w/o RS Node)
            return h.mean(dim=0, keepdim=True)
        else:
            return h[request_node_mask]


if __name__ == '__main__':
    # 测试 GNN 编码器
    input_dim = 768
    num_nodes = 10
    num_edges = 20

    x = torch.randn(num_nodes, input_dim)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    request_node_mask = torch.zeros(num_nodes, dtype=torch.bool)
    request_node_mask[-1] = True  # 最后一个是请求节点

    gnn = GToolGNN(input_dim=input_dim, hidden_dim=768, output_dim=768, num_layers=3)
    h_G = gnn(x, edge_index, request_node_mask)

    print(f"Input: x={x.shape}, edge_index={edge_index.shape}")
    print(f"Graph token h_G: {h_G.shape}")
    print(f"Total params: {sum(p.numel() for p in gnn.parameters()):,}")
