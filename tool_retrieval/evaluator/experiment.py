"""
Experiment — Dataset + Retriever + Evaluator 编排
"""

import time

from tool_retrieval.config import exconfig
from tool_retrieval.dataset import BaseDataset
from tool_retrieval.retriever.base import BaseRetriever
from tool_retrieval.evaluator.rankings import save_scored_rankings
from tool_retrieval.evaluator.eval_metrics import compute_all_metrics, print_metrics, append_metrics


class Experiment:
    """实验编排器：load → retrieve → evaluate → save"""

    def __init__(self, dataset: BaseDataset, retriever: BaseRetriever):
        self.dataset = dataset
        self.retriever = retriever

    @classmethod
    def from_config(cls, toml_file: str, exp_name: str = None) -> "Experiment":
        """从配方目录加载实验配置并创建 Experiment。

        用法:
            Experiment.from_config("on_toolbench/query_shot_on_dense.pyml.py", exp_name="dense_G1").run()
        """
        from tool_retrieval.config import load_named_config
        from tool_retrieval.dataset import get_dataset
        from tool_retrieval.retriever import get_retriever

        cfg = load_named_config(toml_file, exp_name)

        dataset = get_dataset()
        retriever = get_retriever(cfg.retriever)

        return cls(dataset, retriever)

    def run(self, save=True, verbose=False, save_rankings=False) -> dict[str, float]:

        t0 = time.time()
        result = self.retriever.retrieve(self.dataset, top_k=self.retriever.retriever_cfg.top_k)
        print(f"Retrieval: {time.time() - t0:.2f}s")

        rankings = result.to_rankings()
        metrics = compute_all_metrics(rankings, self.dataset.test_labels)
        method_name = self.retriever.method_name

        if verbose:
            print_metrics(metrics, method_name)

        if save:
            if save_rankings and self.retriever.name in {"QS-Intent", "QS-Graph"}:
                texts = {q.query_id: q.query_text for q in self.dataset.test_queries}
                labels = self.dataset.test_labels
                items = dict(zip(result.query_ids, result.results, strict=True))
                rows = (
                    (qid, texts[qid], labels.get(qid, []), item.docids, item.scores)
                    for qid, item in items.items()
                )
                config = self.retriever.retriever_cfg.model_dump(mode="json")
                saved = save_scored_rankings(self.dataset.name, self.retriever.name, config, rows, metrics)
                print(f"Rankings saved to {saved}")

            path = exconfig.res_csv_path
            dataset_name = self.dataset.name
            model_tag = self.retriever.model_tag

            settings = f"[{dataset_name} | {model_tag}] {self.retriever.settings}"

            append_metrics(
                output_path=path,
                method_name=method_name,
                metrics=metrics,
                settings=settings,
            )

        return metrics
