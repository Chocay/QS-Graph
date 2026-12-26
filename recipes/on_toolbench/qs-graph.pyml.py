from tool_retrieval.config import exconfig

exconfig.res_csv_filename = "res_toolbench_qs_graph.csv"

experiments = [
    {
        "name": "qs_graph_synthetic_g1",
        "dataset": "toolbench.G1",
        "retriever": "qs-graph",
        "retriever_cfg": {
            "max_shot": 3,
            "alpha": 0.55,
            "max_intent_prototypes": 1,
            "beta": 0.85,
            "graph_mode": "tool_edges",
            "hierarchy_edge_threshold": 0.8,
        },
    },
    {
        "name": "qs_graph_sampled_g1",
        "dataset": "toolbench.G1",
        "retriever": "qs-graph",
        "retriever_cfg": {
            "qsrc": "sampled",
            "alpha": 0.25,
            "beta": 1.0,
            "layers": 2,
            "graph_lambda": 0.04,
            "graph_mode": "tool_edges",
            "hierarchy_edge_threshold": 0.8,
        },
    },
]
