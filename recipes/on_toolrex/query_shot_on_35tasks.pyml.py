# ToolRex 分任务检索实验
# 比较 Dense、ToolRex 和合成 Query-shot。EXCLUDE 指定跳过的任务。
#
# 用法：
#   python run_experiments.py recipes/on_toolrex/query_shot_on_35tasks.pyml.py
#   python run_experiments.py recipes/on_toolrex/query_shot_on_35tasks.pyml.py -n qs_synth_apibank
#   python run_experiments.py recipes/on_toolrex/query_shot_on_35tasks.pyml.py --list

from tool_retrieval.config import EModel, exconfig
from tool_retrieval.dataset.toolrex import TREX_TASKS

QWEN = EModel.QWEN_EMBED.value
TOOLREX = EModel.TOOL_REX_EMBED.value

exconfig.res_csv_filename = "res_toolrex_35tasks.csv"

# 排除的子集 (留空则跑全部)
EXCLUDE: set[str] = {"apigen", "toolbench", "toolace"}

SUBSETS = [s for s in TREX_TASKS if s not in EXCLUDE]

experiments = []

for subset in SUBSETS:

    # Dense baseline (qwen)
    experiments.append(
        {
            "name": f"dense_{subset}",
            "dataset": f"toolrex.{subset}",
            "retriever": "dense",
            "retriever_cfg": {"model_name": QWEN},
        }
    )

    # ToolRex baseline
    experiments.append(
        {
            "name": f"toolrex_{subset}",
            "dataset": f"toolrex.{subset}",
            "retriever": "toolrex",
            "retriever_cfg": {"model_name": TOOLREX},
        }
    )

    # Query-Shot[qsrc=synth, ms=3]
    experiments.append(
        {
            "name": f"qs_synth_{subset}",
            "dataset": f"toolrex.{subset}",
            "retriever": "query-shot",
            "retriever_cfg": {
                "model_name": QWEN,
                "qsrc": "synth",
                "max_shot": 3,
                "doc_alpha": 0.5,
            },
        }
    )
