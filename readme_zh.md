# QS-Graph

[English](readme.md)

大语言模型智能体在执行复杂任务时，需要从大规模工具库中准确检索所需工具。QS-Graph 是一个无需训练的工具检索框架，利用示例查询（Query-shot）弥合用户查询与工具文档之间的语义差距，并在构建索引时融入工具之间的关系。

## 环境安装

实验使用 Python 3.10 和 PyTorch 2.5.1。以下命令均在仓库根目录执行。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 数据准备

默认从仓库根目录下的 `data/` 读取数据（可在终端或 `.env` 中通过 `QS_GRAPH_DATA_DIR` 覆盖）。

```text
data/
├── toolbench/
│   ├── graph_edges.G1.json
│   ├── query_shot_from_synth.jsonl
│   ├── query_shot_from_sampled.jsonl
│   └── G1/
│       ├── corpus.tsv
│       ├── test.query.txt
│       └── qrels.test.tsv
└── toolrex/
    ├── graph_edges.json
    └── query_shots/<task>/query_shot_from_synth.jsonl
```

### ToolBench G1

`G1/` 切分文件（`corpus.tsv`、`test.query.txt`、`qrels.test.tsv`）来自 ToolBench 官方预处理脚本，预生成的 Query-shot 与 `graph_edges.G1.json` 存放在 `data/toolbench/`。适配器优先从 `toolbench/` 读取 Query-shot 文件，找不到时再从 `toolbench/G1/` 读取同名文件。

### ToolRex

适配器从 Hugging Face 的 `Lux1997/Tool-REX-Tools` 加载工具语料，从 `Lux1997/Tool-REX-Queries` 加载查询和相关性标注。

每组领域实验使用该领域的查询，在三个领域的完整工具库中检索。Query-shot 按任务存放，例如 `toolrex/query_shots/apibank/query_shot_from_synth.jsonl`。35 个任务及其所属领域见[数据适配器](tool_retrieval/dataset/toolrex.py)。

## 快速开始

用 `run.py` 运行单次实验。以下命令先列出可用数据集和检索器，再分别运行 G1 上的 BM25 和 QS-Graph。`--no_save` 仅显示结果，不写入 CSV。

```bash
python run.py --list
python run.py -d toolbench.G1 -m bm25 --no_save
python run.py -d toolbench.G1 -m qs-graph --qsrc synth --no_save
```

## 运行实验

使用预先生成的 Query-shot 和图谱即可运行全部八组论文实验，无需配置 LLM 服务。嵌入模型（ToolBench 使用 `BAAI/bge-base-en-v1.5`，ToolRex 使用 `Qwen/Qwen3-Embedding-0.6B` 与 `4B`）首次运行自动从 Hugging Face 下载（4B 需约 35GB+ 显存，离线可设 `HF_HUB_OFFLINE=1`）。

### ToolBench G1

[ToolBench 论文配置](recipes/on_toolbench/qs-graph-paper.pyml.py) 运行 `qs_graph_synthetic_g1`（`synth`）和 `qs_graph_sampled_g1`（`sampled`）。

```bash
python run_experiments.py recipes/on_toolbench/qs-graph-paper.pyml.py
```

### ToolRex

[ToolRex 论文配置](recipes/on_toolrex/qs-graph-paper.pyml.py) 在 `web`、`code`、`customized` 上分别运行 Qwen3-Embedding-0.6B 与 Qwen3-Embedding-4B（每个工具最多三条合成 Query-shot）。

```bash
python run_experiments.py recipes/on_toolrex/qs-graph-paper.pyml.py
```

追加 `--list` 可查看实验名称，用 `--name` 可只运行一组：

```bash
python run_experiments.py recipes/on_toolrex/qs-graph-paper.pyml.py \
  --name qs_graph_synth_web_qwen_0_6b
```

### 实验结果

评测器在 K = 5、10、20 时计算 Recall、Precision、NDCG 和 PassRate，结果统一写入 `results/`。

| 数据集 | 结果文件 |
| --- | --- |
| ToolBench G1 | `results/res_toolbench_qs_graph_paper.csv` |
| ToolRex | `results/res_toolrex_qs_graph_paper.csv` |

## 生成 Query-shot（可选）

合成查询和判定工具关系时，参照 [`.env.example`](.env.example) 在 `.env` 中设置 `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` 和 `LLM_RPM`。

```bash
python -m tool_retrieval.synthesizer.run -d toolbench.G1 --batch_size 20 --num_rounds 3
python -m tool_retrieval.synthesizer.run -d toolrex.apibank --batch_size 20 --num_rounds 3
```

每次请求最多处理 20 个工具。脚本汇总三轮结果后写入 `data/toolbench/query_shot_from_synth.jsonl` 或 `data/toolrex/query_shots/<task>/query_shot_from_synth.jsonl`（改为 `toolrex.web` 等领域名可批量生成）。

## 构建工具图谱（可选）

通过 `--pair` 或 JSON 文件（`--pairs`，如 `[[8372, 8373], [8372, 8374]]`，ToolRex 使用字符串 ID）传入候选工具对：

```bash
python -m tool_retrieval.grapher.build_tools_relation --dataset toolbench --pairs pairs.json
python -m tool_retrieval.grapher.build_tools_relation --dataset toolrex --pairs pairs.json
```

每次运行自动完成关系判定并生成图谱，将 `judgments.jsonl` 和 `graph_edges.json` 写入 `data/.relation_judgments/<dataset>/`（可用 `--base` 在已有图谱上增边，或用 `--output` 指定输出目录）。

## 项目结构

| 路径 | 用途 |
| --- | --- |
| [recipes/](recipes/) | 实验配置 |
| [dataset/](tool_retrieval/dataset/) | ToolBench 和 ToolRex 数据适配器 |
| [retriever/](tool_retrieval/retriever/) | QS-Graph 与基线检索器 |
| [evaluator/](tool_retrieval/evaluator/) | 实验执行和指标计算 |
| [synthesizer/](tool_retrieval/synthesizer/) | Query-shot 生成 |
| [grapher/](tool_retrieval/grapher/) | 关系判定和图谱构建 |
