"""Build ToolBench training shots from positive qrels.

The legacy --input/--corpus mode groups every candidate API in an instruction,
including candidates without a positive retrieval label.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from tool_retrieval.config import exconfig


def load_api_docid(corpus_path: Path) -> dict[str, int]:
    """Build document_content -> docid mapping from corpus.tsv."""
    mapping: dict[str, int] = {}
    with open(corpus_path) as f:
        reader = csv.reader(f, delimiter="\t", quotechar='"')
        next(reader)  # skip header
        for row in reader:
            docid = int(row[0])
            document_content = row[1]
            if document_content not in mapping:
                mapping[document_content] = docid

    return mapping


def _api_to_content(api: dict) -> str:
    """Serialize an API dict to document_content string (matching corpus format)."""
    return json.dumps(api)


def positive_pairs(directory: Path):
    queries = {}
    with (directory / "train.query.txt").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            qid, text = row["qid"], row["query_text"]
            if not text or queries.setdefault(qid, text) != text:
                raise ValueError(f"Empty or inconsistent query for {qid}")

    grouped = defaultdict(list)
    with (directory / "qrels.train.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if float(row["label"]) > 0:
                grouped[int(row["docid"])].append({"query": queries[row["qid"]]})
    return list(grouped.items())


def candidate_pairs(args):
    api_docid = load_api_docid(args.corpus)

    with open(args.input) as f:
        data = json.load(f)

    # Group queries by document_content
    api_queries: dict[str, list[dict]] = defaultdict(list)
    for item in data:
        for api in item["api_list"]:
            content = _api_to_content(api)
            q = item["query"]
            if isinstance(q, list):
                q = q[0] if q and isinstance(q[0], str) else str(q)
            if isinstance(q, str) and q:
                api_queries[content].append({"query": q})

    # Write output sorted by docid
    entries = []
    for content, queries in api_queries.items():
        docid = api_docid.get(content)
        if docid is None:
            print(f"WARNING: docid not found for content: {content[:80]}...")
            continue
        entries.append((docid, queries))

    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory containing training TSVs")
    parser.add_argument("--input", type=Path, help="Legacy candidate mode: training instruction JSON")
    parser.add_argument("--corpus", type=Path, help="Legacy candidate mode: corpus.tsv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.input) != bool(args.corpus) or (args.input and args.data_dir):
        parser.error("Use --data-dir or the legacy --input and --corpus pair")
    directory = args.data_dir or (args.corpus.parent if args.corpus else exconfig.data_dir / "toolbench/G1")
    source = "sampled_candidates" if args.input else "sampled"
    output_dir = exconfig.data_dir / "toolbench" if not (args.data_dir or args.corpus) else directory
    output = args.output or output_dir / f"query_shot_from_{source}.jsonl"
    if output.exists():
        parser.error(f"Output exists, choose a new --output: {output}")
    entries = candidate_pairs(args) if args.input else positive_pairs(directory)
    if not entries:
        parser.error("No training associations found")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        for docid, queries in sorted(entries):
            f.write(json.dumps({"docid": docid, "queries": queries}, ensure_ascii=False) + "\n")
    print(f"{source}: {len(entries)} tools, {sum(len(q) for _, q in entries)} associations -> {output}")


if __name__ == "__main__":
    main()
