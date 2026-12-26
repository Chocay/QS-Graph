"""将图表示投影到语言模型的嵌入空间，用于工具规划和缺失依赖预测。"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from torch_geometric.data import Batch

from baseline.gtool.gnn_encoder import GToolGNN
from baseline.gtool.config import GToolConfig, gtool_cfg


def _download_model(model_name: str) -> str:
    """使用 ModelScope 下载模型，返回本地路径"""
    from modelscope import snapshot_download
    print(f"Downloading model from ModelScope: {model_name}")
    model_path = snapshot_download(model_name)
    print(f"Model downloaded to: {model_path}")
    return model_path


class GToolModel(nn.Module):
    """
    GTool 模型

    组件:
    1. GNN 编码器 (可训练): 从 request-specific 图提取 graph token h_G
    2. 投影层 (可训练): h_G → LLM embedding 空间
    3. LLM (冻结): 生成工具轨迹

    Args:
        config: GToolConfig 配置
    """

    def __init__(self, config: GToolConfig = gtool_cfg):
        super().__init__()
        self.config = config

        # 1. GNN 编码器 (可训练)
        self.gnn = GToolGNN(
            input_dim=config.gnn.hidden_dim,
            hidden_dim=config.gnn.hidden_dim,
            output_dim=config.gnn.hidden_dim,
            num_layers=config.gnn.num_layers,
            num_heads=config.gnn.num_heads,
            dropout=config.gnn.dropout,
        )

        # 2. LLM (冻结)
        print(f"Loading LLM: {config.llm.model_name}")
        model_path = _download_model(config.llm.model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.llm = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, device_map=config.device, trust_remote_code=True)

        # 冻结 LLM 参数
        for param in self.llm.parameters():
            param.requires_grad = False

        # 添加特殊 token
        special_tokens = {
            'additional_special_tokens': [
                config.llm.graph_token,
                config.llm.graph_end_token,
            ]
        }
        num_added = self.tokenizer.add_special_tokens(special_tokens)
        if num_added > 0:
            self.llm.resize_token_embeddings(len(self.tokenizer))
            print(f"Added {num_added} special tokens, new vocab size: {len(self.tokenizer)}")

        # 获取 graph token 的 id
        self.graph_token_id = self.tokenizer.convert_tokens_to_ids(config.llm.graph_token)
        self.graph_end_token_id = self.tokenizer.convert_tokens_to_ids(config.llm.graph_end_token)

        # 3. 投影层 (可训练)
        llm_embed_dim = self.llm.config.hidden_size
        self.projection = nn.Sequential(
            nn.Linear(config.gnn.hidden_dim, llm_embed_dim),
            nn.GELU(),
            nn.LayerNorm(llm_embed_dim),
        )

        self._device = config.device

        # 将 GNN 和投影层移到目标设备 (LLM 已通过 device_map 移动)
        self.gnn.to(self._device)
        self.projection.to(self._device)

    @property
    def device(self):
        return self._device

    def get_trainable_params(self) -> List[nn.Parameter]:
        """获取可训练参数 (GNN + 投影层)"""
        params = []
        params.extend(self.gnn.parameters())
        params.extend(self.projection.parameters())
        return params

    def count_params(self) -> Dict[str, int]:
        """统计参数量"""
        gnn_params = sum(p.numel() for p in self.gnn.parameters())
        proj_params = sum(p.numel() for p in self.projection.parameters())
        llm_params = sum(p.numel() for p in self.llm.parameters())
        trainable = gnn_params + proj_params
        return {
            'gnn': gnn_params,
            'projection': proj_params,
            'llm_frozen': llm_params,
            'trainable': trainable,
            'total': gnn_params + proj_params + llm_params,
        }

    def encode_graph(self, batch: Batch) -> torch.Tensor:
        """
        GNN 编码: 从 request-specific 图提取 graph token h_G

        Args:
            batch: PyG Batch

        Returns:
            h_G: [batch_size, gnn_output_dim] graph token
        """
        return self.gnn.forward_batch(batch)

    def project_graph_token(self, h_G: torch.Tensor) -> torch.Tensor:
        """
        投影 graph token 到 LLM embedding 空间

        Args:
            h_G: [batch_size, gnn_dim]

        Returns:
            projected: [batch_size, llm_embed_dim]
        """
        return self.projection(h_G)

    def build_planning_prompt(
        self,
        tool_names: List[str],
        query_text: str,
    ) -> str:
        """
        构建 tool planning 提示

        Args:
            tool_names: 工具名称列表
            query_text: 用户请求

        Returns:
            prompt string (包含 [graph] 占位符)
        """
        tool_list_str = ", ".join(tool_names)
        exconfig = self.config.llm

        prompt = (
            f"Given the following tools: [{tool_list_str}].\n"
            f"User request: {query_text}\n"
            f"{exconfig.graph_token}{exconfig.graph_end_token}\n"
            f"Generate the tool trajectory (ordered list of tools to call):\n"
        )
        return prompt

    def build_trajectory_target(
        self,
        tool_names: List[str],
    ) -> str:
        """
        构建轨迹目标文本

        Args:
            tool_names: ground truth 工具名称列表 (有序)

        Returns:
            target string
        """
        return " → ".join(tool_names)

    def build_mdpl_prompt(
        self,
        tool1_name: str,
        tool2_name: str,
    ) -> str:
        """
        构建 MDPL 提示

        Args:
            tool1_name: 工具1名称
            tool2_name: 工具2名称

        Returns:
            prompt string
        """
        exconfig = self.config.llm
        return (
            f"Determine if there is a dependency between "
            f"{exconfig.graph_token}{exconfig.graph_end_token} (tool: {tool1_name}) and "
            f"{exconfig.graph_token}{exconfig.graph_end_token} (tool: {tool2_name}).\n"
            f"Answer:"
        )

    def inject_graph_embeddings(
        self,
        input_ids: torch.Tensor,
        graph_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        将 graph token embedding 注入到 LLM 输入中

        找到 [graph] token 的位置，替换其 embedding 为投影后的 h_G。

        Args:
            input_ids: [batch_size, seq_len] token ids
            graph_embeddings: [batch_size, llm_embed_dim] 投影后的 graph token

        Returns:
            inputs_embeds: [batch_size, seq_len, llm_embed_dim]
        """
        # 获取 LLM 的 word embeddings
        word_embeddings = self.llm.get_input_embeddings()
        inputs_embeds = word_embeddings(input_ids)  # (B, seq_len, embed_dim)

        # 找到 [graph] token 的位置
        graph_mask = (input_ids == self.graph_token_id)  # (B, seq_len)

        # 替换 [graph] 位置的 embedding
        num_graph_emb = graph_embeddings.shape[0]
        for i in range(input_ids.shape[0]):
            positions = graph_mask[i].nonzero(as_tuple=True)[0]
            if len(positions) > 0:
                pos = positions[0]
                # 支持广播: graph_emb 可以是 (1, dim) 或 (B, dim)
                emb_idx = min(i, num_graph_emb - 1)
                inputs_embeds[i, pos] = graph_embeddings[emb_idx]

        return inputs_embeds

    def forward_planning(
        self,
        batch: Batch,
        prompts: List[str],
        targets: List[str],
        graph_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Tool Planning 前向传播 (计算 L_TL)

        Args:
            batch: PyG Batch (图数据)
            prompts: prompt 文本列表 (包含 [graph] 占位符)
            targets: target 文本列表 (ground truth 轨迹)
            graph_emb: [B, llm_embed_dim] 预计算的 graph token (可选)

        Returns:
            loss: L_TL scalar
        """
        # 1. GNN → graph token (如果没有预计算)
        if graph_emb is None:
            h_G = self.encode_graph(batch)  # (B, gnn_dim)
            graph_emb = self.project_graph_token(h_G)  # (B, llm_dim)

        # 2. Tokenize
        full_texts = [p + t for p, t in zip(prompts, targets)]
        encodings = self.tokenizer(
            full_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)

        input_ids = encodings['input_ids']
        attention_mask = encodings['attention_mask']

        # 3. 构建 labels: 只对 target 部分计算 loss
        labels = input_ids.clone()
        # 将 prompt 部分的 label 设为 -100 (不计算 loss)
        prompt_encodings = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        ).to(self.device)
        prompt_lengths = prompt_encodings['attention_mask'].sum(dim=1)

        for i in range(labels.shape[0]):
            labels[i, :prompt_lengths[i]] = -100

        # 4. 注入 graph embedding
        inputs_embeds = self.inject_graph_embeddings(input_ids, graph_emb)

        # 5. LLM forward
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )

        return outputs.loss

    def forward_mdpl(
        self,
        graph_emb: torch.Tensor,
        tool1_names: List[str],
        tool2_names: List[str],
        edge_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Missing Dependency Prediction 前向传播 (计算 L_MDPL)

        Args:
            graph_emb: [1, llm_embed_dim] 投影后的 graph token (来自 forward_planning)
            tool1_names: 工具1名称列表
            tool2_names: 工具2名称列表
            edge_labels: [B] 边标签 (1=yes, 0=no)

        Returns:
            loss: L_MDPL scalar
        """

        # 2. 构建 MDPL 提示
        prompts = [
            self.build_mdpl_prompt(t1, t2)
            for t1, t2 in zip(tool1_names, tool2_names)
        ]
        # 目标: "yes" 或 "no"
        targets = ["yes" if label.item() > 0.5 else "no" for label in edge_labels]

        # 3. Tokenize
        full_texts = [p + " " + t for p, t in zip(prompts, targets)]
        encodings = self.tokenizer(
            full_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)

        input_ids = encodings['input_ids']
        attention_mask = encodings['attention_mask']

        # 4. Labels: 只对 target token 计算 loss
        labels = input_ids.clone()
        prompt_encodings = self.tokenizer(
            prompts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(self.device)
        prompt_lengths = prompt_encodings['attention_mask'].sum(dim=1)

        for i in range(labels.shape[0]):
            labels[i, :prompt_lengths[i]] = -100

        # 5. 注入 graph embedding
        inputs_embeds = self.inject_graph_embeddings(input_ids, graph_emb)

        # 6. LLM forward
        outputs = self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
        )

        return outputs.loss

    def generate_trajectory(
        self,
        batch: Batch,
        tool_names: List[str],
        query_text: str,
        max_new_tokens: int = 128,
    ) -> str:
        """
        推理: 生成工具轨迹

        Args:
            batch: PyG Batch (单个图)
            tool_names: 可选工具名称列表
            query_text: 用户请求
            max_new_tokens: 最大生成长度

        Returns:
            生成的轨迹文本
        """
        # 1. GNN → graph token
        h_G = self.encode_graph(batch)  # (1, gnn_dim)
        graph_emb = self.project_graph_token(h_G)  # (1, llm_dim)

        # 2. 构建 prompt
        prompt = self.build_planning_prompt(tool_names, query_text)

        # 3. Tokenize
        encodings = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)

        input_ids = encodings['input_ids']
        attention_mask = encodings['attention_mask']

        # 4. 注入 graph embedding
        inputs_embeds = self.inject_graph_embeddings(input_ids, graph_emb)

        # 5. 生成
        with torch.no_grad():
            outputs = self.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=self.config.llm.temperature,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # 6. 解码
        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        # 只取生成部分 (去掉 prompt)
        if prompt in generated:
            generated = generated[len(prompt):]

        return generated.strip()


if __name__ == '__main__':
    from baseline.gtool.config import gtool_cfg

    # 测试模型初始化
    model = GToolModel(gtool_cfg)

    # 打印参数量
    param_counts = model.count_params()
    print("\nParameter counts:")
    for name, count in param_counts.items():
        print(f"  {name}: {count:,}")

    print(f"\nGraph token ID: {model.graph_token_id}")
    print(f"Graph end token ID: {model.graph_end_token_id}")
