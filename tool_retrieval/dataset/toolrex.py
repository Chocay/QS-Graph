"""
Tool-REX 数据集适配器 — HuggingFace 加载

HuggingFace 数据源:
- queries: Lux1997/Tool-REX-Queries
- tools:   Lux1997/Tool-REX-Tools

支持两种粒度的子集:
- ToolRexSubset(subset="toolace")       — 单个子集
- ToolRexGroupSubset(subset="web")      — 相关聚合
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from tool_retrieval.dataset import BaseDataset, Document, Query, ToolHierarchy


@dataclass
class ToolRexQuery(Query):
    """Tool-REX 查询"""

    instruction: str = ""


class ToolRexDocument(Document):
    """Tool-REX 文档"""

    def to_text(self) -> str:
        if not self.doc_text:
            return ""

        doc = self._parse_doc_text()

        if not isinstance(doc, dict):
            return str(doc)

        return "\n".join(f"{key}: {val}" for key, val in doc.items() if val and str(val).strip() and val != [] and val != {})

    def _parse_doc_text(self):
        """解析 doc_text，处理双层 JSON 编码"""
        text = self.doc_text
        for _ in range(2):  # 最多解两层
            try:
                obj = json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return text

            if isinstance(obj, str) and obj != text:
                text = obj  # 可能是双层编码，继续解
            else:
                return obj

        return text


# 组 → {subset → docid 工具名前缀}

TREX_GROUP_SUBSETS: dict[str, dict[str, str]] = {
    "web": {
        "apibank": "apibank_tool_",
        "apigen": "apigen_tool_",
        "autotools-food": "webtools_food_",
        "autotools-music": "webtools_music_",
        "autotools-weather": "webtools_weather_",
        "mnms": "mnms_tool_",
        "restgpt-spotify": "webtools_spotify_",
        "restgpt-tmdb": "webtools_tmdb_",
        "reversechain": "reversechain_tool_",
        "rotbench": "rotbench_tool_",
        "t-eval-dialog": "t_eval_dialog_",
        "t-eval-step": "t_eval_step_",
        "taskbench-daily": "taskbench_daily_",
        "toolace": "toolACE_tool_",
        "toolbench": "toolbench_tool_",
        "toolemu": "toolemu_tool_",
        "tooleyes": "tooleyes_tool_",
        "toollens": "toolLens_tool_",
        "ultratool": "ultraTool_tool_",
    },
    "code": {
        "craft-math-algebra": "craft_Math_",
        "craft-tabmwp": "craft_Tabmwp_",
        "craft-vqa": "craft_Vqa_",
        "gorilla-huggingface": "gorilla_huggingface_",
        "gorilla-pytorch": "gorilla_pytorch_",
        "gorilla-tensor": "gorilla_tensor_",
        "toolink": "toolink_tool_",
    },
    "customized": {
        "appbench": "appbench_tool_",
        "gpt4tools": "gpt4tools_tool_",
        "gta": "gta_tool_",
        "metatool": "metatool_which_",
        "taskbench-huggingface": "taskbench_huggingface_",
        "taskbench-multimedia": "taskbench_multimedia_",
        "tool-be-honest": "tool_be_",
        "toolalpaca": "toolalpaca_tool_",
        "toolbench-sam": "toolbench_sam_",
    },
}

# 派生映射
_TASK_TO_GROUP = {s: g for g, subs in TREX_GROUP_SUBSETS.items() for s in subs}
_TASK_DOCID_PREFIX = {s: p for subs in TREX_GROUP_SUBSETS.values() for s, p in subs.items()}

TREX_GROUPS = list(TREX_GROUP_SUBSETS.keys())
TREX_TASKS = list(_TASK_TO_GROUP.keys())


# 内部加载

_QUERY_REPO = "Lux1997/Tool-REX-Queries"
_TOOL_REPO = "Lux1997/Tool-REX-Tools"

_tools_cache: dict[str, list[Document]] = {}


def _subset_from_docid(docid: str, group: str) -> str | None:
    """通过数据集公开的 docid 前缀恢复 category/subset。"""
    candidates = TREX_GROUP_SUBSETS.get(group, {})
    matches = [
        (len(prefix), subset)
        for subset, prefix in candidates.items()
        if docid.startswith(prefix)
    ]
    return max(matches)[1] if matches else None


def _extract_raw_hierarchy(doc: Document, subset: str) -> tuple[str, str] | None:
    """从工具文档的真实元数据中提取 (domain_name, category_name)。无有效字段则返回 None。"""
    if hasattr(doc, "_parse_doc_text"):
        raw = doc._parse_doc_text()
    else:
        raw = doc.doc_text
        for _ in range(2):
            try:
                obj = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                break
            if isinstance(obj, str) and obj != raw:
                raw = obj
            else:
                raw = obj
                break

    if not isinstance(raw, dict):
        return None

    category_name = str(raw.get("category_name") or "").strip()
    if category_name:
        tool_name = str(raw.get("tool_name") or "").strip()
        if tool_name:
            return category_name, tool_name
        return subset, category_name

    raw_domain = str(raw.get("domain") or "").strip()
    if raw_domain:
        framework = str(raw.get("framework") or "").strip()
        return (framework or subset), raw_domain

    raw_cat = str(raw.get("category") or "").strip()
    if raw_cat:
        if " - " in raw_cat:
            dom_part, cat_part = (p.strip() for p in raw_cat.split(" - ", 1))
            if dom_part and cat_part:
                return dom_part, cat_part
        return subset, raw_cat

    nm = str(raw.get("name") or doc.name or "").strip()
    url = str(raw.get("url") or "").strip()
    if subset in ("t-eval-dialog", "t-eval-step", "toolbench-sam"):
        if "." in nm:
            pref = nm.split(".", 1)[0].strip()
            if pref:
                return subset, pref
    elif subset in ("restgpt-spotify", "restgpt-tmdb", "autotools-food"):
        path = urlparse(url).path if url.startswith("http") else url
        segs = [
            s
            for s in path.strip("/").split("/")
            if s and not re.match(r"^(v?\d+|\{.*\})$", s)
        ]
        if segs:
            return subset, segs[0]
    elif subset == "autotools-music":
        path = urlparse(nm).path if nm.startswith("http") else urlparse(url).path
        segs = [
            s
            for s in path.strip("/").split("/")
            if s and not re.match(r"^(v?\d+|\{.*\})$", s)
        ]
        if segs:
            return subset, segs[0]

    return None


def _build_toolrex_hierarchy(corpus: dict[str, Document]) -> ToolHierarchy | None:
    """仅基于各子集内部真实的元数据构建稀疏层次结构；缺失或单一占位符的子集直接省略（回退为协作边）。"""
    entries_by_subset: dict[str, list[tuple[str, str, str]]] = {}

    for docid, doc in corpus.items():
        subset = str(doc.metadata.get("subset", "")).strip()
        if not subset:
            continue
        parsed = _extract_raw_hierarchy(doc, subset)
        if parsed is None:
            continue
        domain_name, category_name = parsed
        entries_by_subset.setdefault(subset, []).append((docid, domain_name, category_name))

    tool_to_category: dict[str, str] = {}
    category_to_domain: dict[str, str] = {}
    category_texts: dict[str, str] = {}
    domain_texts: dict[str, str] = {}

    for subset, entries in entries_by_subset.items():
        unique_categories = {cat for _, _, cat in entries}
        if len(unique_categories) <= 1:
            # 过滤所有工具共用同一个占位符类别的子集（如 mnms / taskbench-*）
            continue
        for docid, domain_name, category_name in entries:
            domain_id = f"toolrex:{subset}:domain:{domain_name}"
            category_id = f"toolrex:{subset}:category:{domain_name}/{category_name}"
            tool_to_category[docid] = category_id
            category_to_domain[category_id] = domain_id
            category_texts[category_id] = f"Tool category: {category_name}"
            domain_texts[domain_id] = f"Tool domain: {domain_name}"

    if not tool_to_category:
        return None
    return ToolHierarchy(
        tool_to_category=tool_to_category,
        category_to_domain=category_to_domain,
        category_texts=category_texts,
        domain_texts=domain_texts,
    )


def _load_subset_queries(subset: str) -> list[tuple[Query, list[str]]]:
    """从 HuggingFace 加载指定 subset 的查询数据

    Returns:
        [(Query, [docid, ...]), ...] — 每个查询及其相关文档 ID
    """
    from datasets import load_dataset

    hf_ds = load_dataset(_QUERY_REPO, subset)
    hf_queries = hf_ds["queries"]

    result: list[tuple[Query, list[str]]] = []

    for item in hf_queries:
        query = ToolRexQuery(
            query_id=item["id"],
            query_text=item["query"],
            instruction=item["instruction"],
            metadata={"category": item["category"]},
        )

        raw_labels = item.get("labels", [])
        if isinstance(raw_labels, str):
            raw_labels = json.loads(raw_labels)

        label_docids = [str(lb["id"]) for lb in raw_labels if lb.get("relevance", 0) > 0]
        result.append((query, label_docids))

    print(f"[ToolREX.{subset}] Loaded {len(result)} queries")
    return result


def _load_group_tools(group: str) -> list[Document]:
    """加载指定组的工具语料（code/web/customized，带缓存）"""
    if group in _tools_cache:
        print(f"[ToolREX] Reusing cached documents for corpus from {group} domain")
        return _tools_cache[group]

    from datasets import load_dataset

    print(f"[ToolREX] Loading documents for corpus from {group} domain...")

    hf_ds = load_dataset(_TOOL_REPO)
    hf_tools = hf_ds[group]

    documents = []
    for item in hf_tools:
        doc_raw = item.get("documentation", item)
        docid = str(item["id"])
        doc_text = doc_raw if isinstance(doc_raw, str) else json.dumps(doc_raw, ensure_ascii=False)

        # 提取 name
        name = ""
        if isinstance(doc_raw, dict):
            name = doc_raw.get("name", "")
        elif isinstance(doc_raw, str):
            try:
                parsed = json.loads(doc_raw)
                if isinstance(parsed, dict):
                    name = parsed.get("name", "")
            except (json.JSONDecodeError, TypeError):
                pass

        documents.append(
            ToolRexDocument(
                docid=docid,
                name=name,
                doc_text=doc_text,
                category=group,
                metadata={
                    "domain": group,
                    "subset": _subset_from_docid(docid, group) or "",
                },
            )
        )

    _tools_cache[group] = documents
    return documents


# 子集类
from tool_retrieval.config import exconfig

def _trex_dir() -> Path:
    return exconfig.data_dir / "toolrex"


def _trex_graph_path() -> Path:
    return _trex_dir() / "graph_edges.json"


def _trex_queryshots_dir() -> Path:
    return _trex_dir() / "query_shots"


class ToolRexSubset(BaseDataset):
    """Tool-REX 子集"""

    def __init__(self, subset: str):
        if subset not in _TASK_TO_GROUP:
            raise ValueError(f"Unknown subset: '{subset}'.\nAvailable: {TREX_TASKS}")

        super().__init__(name=f"ToolREX.{subset}")

        self.subset = subset
        self._group = _TASK_TO_GROUP[subset]

    def _get_corpus(self) -> dict[str, Document]:
        all_tools = _load_group_tools(self._group)
        prefix = _TASK_DOCID_PREFIX.get(self.subset, f"{self.subset}_tool_")

        subset_tools = [doc for doc in all_tools if doc.docid.startswith(prefix)]
        print(f'[ToolREX] Loaded {len(subset_tools)} corpus with prefix "{prefix}" from group {self._group}')

        return {doc.docid: doc for doc in subset_tools}

    def get_test_data(self) -> list[tuple[Query, list[str]]]:
        return _load_subset_queries(self.subset)

    def get_train_data(self) -> list[tuple[Query, list[str]]]:
        return []

    def available_subsets(self) -> list[str]:
        return TREX_TASKS

    def load_queryshot(self, source: str) -> dict[str, list[str]]:
        from tool_retrieval.dataset.base import load_queryshot_jsonl

        path = _trex_queryshots_dir() / self.subset / f"query_shot_from_{source}.jsonl"
        if path.exists():
            return load_queryshot_jsonl(path)
        return {}

    def load_toolgraph(self) -> list[tuple[str, str, str]] | None:
        graph_path = _trex_graph_path()
        if not graph_path.exists():
            return None
        with open(graph_path) as f:
            raw = json.load(f)
        edges = raw.get(self.subset)
        if not edges:
            return None
        return [(str(e[0]), str(e[1]), str(e[2])) for e in edges]

    def load_tool_hierarchy(self) -> ToolHierarchy | None:
        return _build_toolrex_hierarchy(self.corpus)


class ToolRexGroupSubset(BaseDataset):
    """Tool-REX 组子集（聚合组内所有子集）"""

    def __init__(self, subset: str):
        if subset not in TREX_GROUPS:
            raise ValueError(f"Unknown subset: '{subset}'.\nAvailable: {TREX_GROUPS}")

        super().__init__(name=f"ToolREX.{subset}")

        self.subset = subset
        self._tasks = [t for t, c in _TASK_TO_GROUP.items() if c == subset]

    def _get_corpus(self) -> dict[str, Document]:

        # 加载所有语料库
        docs1 = _load_group_tools("web")
        docs2 = _load_group_tools("code")
        docs3 = _load_group_tools("customized")
        docs = docs1 + docs2 + docs3
        print(f"[ToolREX] Loaded full corpus about {len(docs)} documents from all domains.")

        return {d.docid: d for d in docs}

    def get_test_data(self) -> list[tuple[Query, list[str]]]:
        result = []
        for task in self._tasks:
            result.extend(_load_subset_queries(task))

        print(f"[{self.name}] {len(result)} queries")
        return result

    def get_train_data(self) -> list[tuple[Query, list[str]]]:
        return []

    def available_subsets(self) -> list[str]:
        return TREX_GROUPS

    def load_queryshot(self, source: str) -> dict[str, list[str]]:
        """合并所有领域的 Query-shot。仅在各任务均未加载到数据时读取顶层文件。"""
        from tool_retrieval.dataset.base import load_queryshot_jsonl

        merged: dict[str, list[str]] = {}

        for task in TREX_TASKS:
            path = _trex_queryshots_dir() / task / f"query_shot_from_{source}.jsonl"
            if path.exists():
                data = load_queryshot_jsonl(path)
                merged.update(data)

        if not merged:
            path = _trex_dir() / f"query_shot_from_{source}.jsonl"
            if path.exists():
                merged = load_queryshot_jsonl(path)

        return merged

    def load_toolgraph(self) -> list[tuple[str, str, str]] | None:
        graph_path = _trex_graph_path()
        if not graph_path.exists():
            return None
        with open(graph_path) as f:
            raw = json.load(f)
        merged = []

        # 全量加载 graph 数据
        for task in TREX_TASKS:
            edges = raw.get(task)
            if edges:
                merged.extend((str(e[0]), str(e[1]), str(e[2])) for e in edges)
        return merged if merged else None

    def load_tool_hierarchy(self) -> ToolHierarchy | None:
        return _build_toolrex_hierarchy(self.corpus)
