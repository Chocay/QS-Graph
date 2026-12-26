"""Build graph triples from explicit tool-pair judgment records."""

import json
from pathlib import Path


INCLUDE_RELATIONS = {"dependency", "complement", "alternative", "related"}
DIRECTED_RELATIONS = {"dependency"}


def build_graph(rows, *, numeric_ids=False, base=None, sort_edges=True):
    """Build grouped triples from pair judgments, preserving existing triples."""
    graph = {key: list(values) for key, values in (base or {}).items()}
    seen = {
        (key, str(a), rel, str(b))
        for key, edges in graph.items()
        for a, rel, b in edges
    }
    for row in rows:
        relation = row["relation"]
        if relation == "no_relation":
            continue
        if relation not in INCLUDE_RELATIONS:
            raise ValueError(f"Unknown relation: {relation}")
        group = row.get("group") or "default"
        a, b = row["a"], row["b"]
        if str(a) == str(b):
            raise ValueError("Self-pair")
        directions = [(a, b)] if relation in DIRECTED_RELATIONS else [(a, b), (b, a)]
        for src, dst in directions:
            key = group, str(src), relation, str(dst)
            if key not in seen:
                cast = int if numeric_ids else str
                graph.setdefault(group, []).append([cast(src), relation, cast(dst)])
                seen.add(key)
    if sort_edges:
        relation_order = {"dependency": 0, "complement": 1, "alternative": 2, "related": 3}
        for group, edges in graph.items():
            graph[group] = sorted(
                edges,
                key=lambda edge: (
                    relation_order.get(str(edge[1]).lower().replace("_", "-"), 99),
                    str(edge[0]),
                    str(edge[2]),
                ),
            )
    return graph


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judgments", type=Path, required=True,
                        help="JSONL records produced by build_tools_relation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=["toolbench", "toolrex"], default="toolrex")
    parser.add_argument("--base", type=Path, help="Optional graph to extend")
    args = parser.parse_args()

    with args.judgments.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    base = json.loads(args.base.read_text(encoding="utf-8")) if args.base else None
    graph = build_graph(rows, numeric_ids=args.source == "toolbench", base=base)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"{sum(map(len, graph.values()))} directed triples written to {args.output}")


if __name__ == "__main__":
    main()
