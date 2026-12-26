# QS-Graph

[中文](readme_zh.md)

LLM agents need to retrieve the right tools from large catalogs to solve complex tasks. QS-Graph is a training-free retrieval framework that uses example queries (query-shots) to bridge the semantic gap between user queries and tool documentation. It incorporates relationships among tools at indexing time.

## Setup

Run all commands from the repository root. The experiments use Python 3.10 and PyTorch 2.5.1.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Data

Data is read from `data/` under the repository root by default (override via `QS_GRAPH_DATA_DIR` in your shell or `.env`).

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

`G1/` splits (`corpus.tsv`, `test.query.txt`, `qrels.test.tsv`) come from ToolBench's official preprocessing script; precomputed query-shots and `graph_edges.G1.json` live under `data/toolbench/`. The adapter looks for each query-shot file in `toolbench/` first, then in `toolbench/G1/`.

### ToolRex

The adapter loads tools from `Lux1997/Tool-REX-Tools` and queries with relevance labels from `Lux1997/Tool-REX-Queries` on Hugging Face.

Each domain experiment evaluates queries from one domain against the full catalog across all three domains. Store query-shots by task, such as `toolrex/query_shots/apibank/query_shot_from_synth.jsonl`. The [adapter](tool_retrieval/dataset/toolrex.py) lists the 35 tasks and their domains.

## Quick start

Use `run.py` for individual runs. The following examples list available datasets and retrievers, then run BM25 and QS-Graph on G1 without writing CSV files.

```bash
python run.py --list
python run.py -d toolbench.G1 -m bm25 --no_save
python run.py -d toolbench.G1 -m qs-graph --qsrc synth --no_save
```

## Run experiments

With the precomputed query-shots and graphs, you can run all eight paper experiments without an LLM endpoint. Embedding models (`BAAI/bge-base-en-v1.5` for ToolBench; `Qwen/Qwen3-Embedding-0.6B` and `4B` for ToolRex) download automatically from Hugging Face (~35 GB+ VRAM for 4B; set `HF_HUB_OFFLINE=1` when offline).

### ToolBench G1

The [ToolBench recipe](recipes/on_toolbench/qs-graph-paper.pyml.py) runs `qs_graph_synthetic_g1` (`synth`) and `qs_graph_sampled_g1` (`sampled`).

```bash
python run_experiments.py recipes/on_toolbench/qs-graph-paper.pyml.py
```

### ToolRex

The [ToolRex paper recipe](recipes/on_toolrex/qs-graph-paper.pyml.py) runs Qwen3-Embedding-0.6B and Qwen3-Embedding-4B on `web`, `code`, and `customized` (up to three synthetic query-shots per tool).

```bash
python run_experiments.py recipes/on_toolrex/qs-graph-paper.pyml.py
```

Append `--list` to list experiment names, or `--name` to run a single configuration:

```bash
python run_experiments.py recipes/on_toolrex/qs-graph-paper.pyml.py \
  --name qs_graph_synth_web_qwen_0_6b
```

### Results

The evaluator reports Recall, Precision, NDCG, and PassRate at K = 5, 10, and 20 under `results/`.

| Dataset | CSV file |
| --- | --- |
| ToolBench G1 | `results/res_toolbench_qs_graph_paper.csv` |
| ToolRex | `results/res_toolrex_qs_graph_paper.csv` |

## Generate query-shots (optional)

For synthesis and relation classification, configure `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`, and `LLM_RPM` in `.env` using [`.env.example`](.env.example).

```bash
python -m tool_retrieval.synthesizer.run -d toolbench.G1 --batch_size 20 --num_rounds 3
python -m tool_retrieval.synthesizer.run -d toolrex.apibank --batch_size 20 --num_rounds 3
```

Each request processes up to 20 tools. The synthesizer writes `data/toolbench/query_shot_from_synth.jsonl` or `data/toolrex/query_shots/<task>/query_shot_from_synth.jsonl` (use a domain ID such as `toolrex.web` for all tasks in a domain).

## Build tool graphs (optional)

Pass candidate tool pairs via `--pair` or a JSON file (`--pairs`, e.g. `[[8372, 8373], [8372, 8374]]`; use string IDs for ToolRex).

```bash
python -m tool_retrieval.grapher.build_tools_relation --dataset toolbench --pairs pairs.json
python -m tool_retrieval.grapher.build_tools_relation --dataset toolrex --pairs pairs.json
```

Each run classifies the pairs and writes `judgments.jsonl` and `graph_edges.json` under `data/.relation_judgments/<dataset>/` (use `--base` to extend an existing graph or `--output` to change the output directory).

## Repository layout

| Path | Contents |
| --- | --- |
| [recipes/](recipes/) | Experiment configurations |
| [dataset/](tool_retrieval/dataset/) | ToolBench and ToolRex adapters |
| [retriever/](tool_retrieval/retriever/) | QS-Graph and baseline retrievers |
| [evaluator/](tool_retrieval/evaluator/) | Experiment runner and metrics |
| [synthesizer/](tool_retrieval/synthesizer/) | Query-shot generation |
| [grapher/](tool_retrieval/grapher/) | Relation classification and graph construction |
