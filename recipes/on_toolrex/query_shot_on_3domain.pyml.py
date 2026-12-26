# ToolRex 分领域检索实验
# 比较 BM25、稠密检索、Query-shot 和图增强检索。
#
# 用法：
#   python run_experiments.py recipes/on_toolrex/query_shot_on_3domain.pyml.py
#   python run_experiments.py recipes/on_toolrex/query_shot_on_3domain.pyml.py -n qs_synth_web_qwen
#   python run_experiments.py recipes/on_toolrex/query_shot_on_3domain.pyml.py --list

from tool_retrieval.config import EModel, exconfig

exconfig.res_csv_filename = "res_toolrex_qs_3domain.csv"


DATASETS = ["web", "code", "customized"]

QWEN = EModel.QWEN_EMBED.value

BASELINE_MODELS = [EModel.QWEN_EMBED.value, EModel.QWEN_EMBED_4B.value, EModel.QWEN_EMBED_8B.value]

TOOLREX_MODEL = [EModel.TOOL_REX_EMBED.value, EModel.TOOL_REX_EMBED_4B.value]

Q_SRC = ["synth", "sampled"]

GRAPH = ["graph-attn", "graph-expn"]


experiments = []


for ds in DATASETS:
    subset = ds.split(".")[-1]

    # BM25 baseline
    experiments.append(
        {
            "name": f"bm25_{subset}",
            "dataset": f"toolrex.{ds}",
            "retriever": "bm25",
        }
    )

    # Dense baseline
    for qwen in BASELINE_MODELS:
        experiments.append(
            {
                "name": f"dense_{subset}",
                "dataset": f"toolrex.{ds}",
                "retriever": "dense",
                "retriever_cfg": {
                    "model_name": QWEN,
                },
            }
        )

    # ToolRex baseline
    for toolrex in TOOLREX_MODEL:
        experiments.append(
            {
                "name": f"toolrex_{subset}",
                "dataset": f"toolrex.{ds}",
                "retriever": "dense",
                "retriever_cfg": {
                    "model_name": toolrex,
                },
            }
        )

    # Query-Shot
    for qsrc in Q_SRC:
        experiments.append(
            {
                "name": f"qs_{qsrc}_{subset}_qwen",
                "dataset": f"toolrex.{ds}",
                "retriever": "query-shot",
                "retriever_cfg": {
                    "model_name": QWEN,
                    "qsrc": qsrc,
                    "max_shot": 3,
                    "doc_alpha": 0.5,
                },
            }
        )

    # Graph+QS
    for graph in GRAPH:
        experiments.append(
            {
                "name": f"{graph}_{subset}_qwen",
                "dataset": f"toolrex.{ds}",
                "retriever": graph,
                "retriever_cfg": {
                    "model_name": QWEN,
                    "qsrc": "synth",
                    "max_shot": 3,
                    "doc_alpha": 0.5,
                },
            }
        )
