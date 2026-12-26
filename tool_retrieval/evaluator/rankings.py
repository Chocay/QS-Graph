"""Persist per-query rankings for offline analysis."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from tool_retrieval.config import exconfig


def save_scored_rankings(dataset, method, config, rows, metrics, *, source="Experiment.run"):
    def slug(value):
        return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip(".") or "unknown"

    mode = {"sampled": "sampled", "synth": "synthetic"}.get(config["qsrc"], config["qsrc"])
    model_short = slug(str(config["model_name"]).rsplit("/", 1)[-1])
    folder = exconfig.result_dir / "rankings" / slug(dataset)
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(dataset=dataset, method=method, config=config, metrics=metrics, source=source)
    if config.get("graph_files"):
        meta["graph_sha256"] = [hashlib.sha256(Path(f).expanduser().read_bytes()).hexdigest()
                                for f in config["graph_files"]]
    digest = hashlib.sha256(json.dumps(meta, sort_keys=True).encode())
    count = 0
    with NamedTemporaryFile(dir=folder, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as out:
            for qid, query, gt, ids, scores in rows:
                if len(ids) != len(scores):
                    raise ValueError(f"Score count mismatch for {qid}")
                record = dict(qid=qid, query=query, gt=list(gt), docids=list(ids), scores=list(map(float, scores)))
                line = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode()
                digest.update(line)
                out.write(line)
                count += 1
        stem = f"{slug(method)}-{slug(mode)}-{model_short}-top{config['top_k']}-{digest.hexdigest()[:8]}"
        path = folder / (stem + ".jsonl")
        temp.replace(path)
        meta["query_count"] = count
        path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
    finally:
        temp.unlink(missing_ok=True)
