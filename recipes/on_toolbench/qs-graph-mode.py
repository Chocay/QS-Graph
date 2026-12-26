# ToolBench G1 图检索实验
# 比较 graph-attn、graph-expn 和 sgc 在不同 Query-shot 来源和数量下的表现。
#
# 用法：
#   python run_experiments.py recipes/on_toolbench/qs-graph-mode.py
#   python run_experiments.py recipes/on_toolbench/qs-graph-mode.py -n graph_attn_synth_G1_qs1
#   python run_experiments.py recipes/on_toolbench/qs-graph-mode.py --list

from tool_retrieval.config import EModel, exconfig

BGE = EModel.BGE_BASE.value
TBENCH = EModel.TOOL_BENCH.value

exconfig.res_csv_filename = "res_toolbench_graph.csv"

Data_Sets = ["G1"]

Qs_source = {"synth": [0, 1, 2, 3], "sampled": [1, 3, 5, 10, 15, 20, None]}

experiments = []


for subset in Data_Sets:

    # Graph-Attn
    for qsrc in Qs_source:
        for shot in Qs_source[qsrc]:

            experiments.append(
                {
                    "name": f"graph_attn_{qsrc}_{subset}_qs{shot}",
                    "dataset": f"toolbench.{subset}",
                    "retriever": "graph-attn",
                    "retriever_cfg": {
                        "model_name": BGE,
                        "qsrc": qsrc,
                        "max_shot": shot,
                        "doc_alpha": 0.5,
                    },
                }
            )

    # Graph-Expand
    for qsrc in Qs_source:
        for shot in Qs_source[qsrc]:

            experiments.append(
                {
                    "name": f"graph_expand_{qsrc}_{subset}_qs{shot}",
                    "dataset": f"toolbench.{subset}",
                    "retriever": "graph-expn",
                    "retriever_cfg": {
                        "model_name": BGE,
                        "qsrc": qsrc,
                        "max_shot": shot,
                        "doc_alpha": 0.5,
                    },
                }
            )

    # Graph+SGC
    for qsrc in Qs_source:
        for shot in Qs_source[qsrc]:

            experiments.append(
                {
                    "name": f"sgc_{qsrc}_{subset}_qs{shot}",
                    "dataset": f"toolbench.{subset}",
                    "retriever": "sgc",
                    "retriever_cfg": {
                        "model_name": BGE,
                        "qsrc": qsrc,
                        "max_shot": shot,
                        "doc_alpha": 0.5,
                    },
                }
            )
