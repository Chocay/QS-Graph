from tool_retrieval.config import EModel, exconfig

exconfig.res_csv_filename = "res_toolrex_qs_graph.csv"

experiments = [
    {
        "name": f"qs_graph_synth_{domain}_{model_tag}",
        "dataset": f"toolrex.{domain}",
        "retriever": "qs-graph",
        "retriever_cfg": {
            "model_name": model,
            "max_shot": 3,
            "batch_size": 32,
            "graph_mode": "tool_edges",
            "hierarchy_edge_threshold": 0.8,
        },
    }
    for domain in ("web", "code", "customized")
    for model_tag, model in (
        ("qwen_0_6b", EModel.QWEN_EMBED.value),
        ("qwen_4b", EModel.QWEN_EMBED_4B.value),
    )
]
