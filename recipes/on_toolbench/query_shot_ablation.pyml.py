from tool_retrieval.config import EModel, exconfig

BGE = EModel.BGE_BASE.value

exconfig.res_csv_filename = "res_toolbench_ablation.csv"

Data_Sets = ["G1", "G2", "G3"]

Qs_source = {"synth": [3], "sampled": [3, 5]}

Qs_mode = ["text", "mean", "svd", "wght"]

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
    for mode in Qs_mode:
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
                            "mode": mode,
                            "max_shot": shot,
                            "doc_alpha": 0.5,
                        },
                    }
                )
