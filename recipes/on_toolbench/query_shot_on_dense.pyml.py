# ToolBench G1、G2 和 G3 稠密检索实验
# 比较两种稠密检索基线和使用合成或训练查询的 Query-shot 方法。
#
# 用法：
#   python run_experiments.py recipes/on_toolbench/query_shot_on_dense.pyml.py
#   python run_experiments.py recipes/on_toolbench/query_shot_on_dense.pyml.py -n qs_synth_G1_qs1
#   python run_experiments.py recipes/on_toolbench/query_shot_on_dense.pyml.py --list

from tool_retrieval.config import EModel, exconfig

BGE = EModel.BGE_BASE.value
TBENCH = EModel.TOOL_BENCH.value

exconfig.res_csv_filename = "res_toolbench_queryshot.csv"

Data_Sets = ["G1", "G2", "G3"]

Qs_source = {"synth": [1, 2, 3], "sampled": [1, 3, 5, 10, 15, 20, None]}


experiments = []


for subset in Data_Sets:

    # Dense baseline
    experiments.append(
        {
            "name": f"dense_{subset}",
            "dataset": f"toolbench.{subset}",
            "retriever": "dense",
            "retriever_cfg": {"model_name": BGE},
        }
    )

    # Query-Shot
    for qsrc in Qs_source:
        for shot in Qs_source[qsrc]:

            experiments.append(
                {
                    "name": f"qs_{qsrc}_{subset}_qs{shot}",
                    "dataset": f"toolbench.{subset}",
                    "retriever": "query-shot",
                    "retriever_cfg": {
                        "model_name": BGE,
                        "qsrc": qsrc,
                        "max_shot": shot,
                        "doc_alpha": 0.5,
                    },
                }
            )

    # ToolBench 编码器基线
    experiments.append(
        {
            "name": f"dense_{subset}",
            "dataset": f"toolbench.{subset}",
            "retriever": "dense",
            "retriever_cfg": {"model_name": TBENCH},
        }
    )
