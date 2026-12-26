"""Tool-REX 测试查询全量分析脚本

对 Lux1997/Tool-REX-Queries 的35个subset：
1. Python精确计算15个统计指标
2. 拼接全量查询（按词数排序）发给大模型做定性分析
3. 35个请求并发执行，结果写入JSONL（支持断点续跑）

用法：
    python -m scripts.toolrex.analyze_queries --help
"""

import argparse
import asyncio
import json
import logging
import re
import string
from collections import Counter
from pathlib import Path

from datasets import get_dataset_config_names, load_dataset
from tool_retrieval.config import exconfig
from tool_retrieval.llm_client import LLMConfig, Processor, Task

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# 统计指标计算

# 常见英文动词（用于判断祈使句和提取高频动作）
_VERB_LEMMAS = {
    "find", "get", "show", "search", "create", "make", "give", "tell",
    "help", "list", "check", "fetch", "send", "provide", "generate",
    "calculate", "convert", "translate", "write", "read", "download",
    "upload", "delete", "update", "add", "remove", "set", "play",
    "open", "close", "start", "stop", "run", "build", "install",
    "save", "load", "process", "analyze", "extract", "identify",
    "detect", "recognize", "predict", "recommend", "suggest", "compare",
    "sort", "filter", "map", "reduce", "merge", "split", "join",
    "connect", "send", "receive", "accept", "reject", "allow", "block",
    "enable", "disable", "turn", "look", "watch", "listen", "read",
    "use", "apply", "implement", "develop", "design", "define",
}

# 正式表达词汇
_FORMAL_PATTERNS = [
    r"\bgiven\b", r"\bprovided\b", r"\bfacilitate\b", r"\bretrieve\b",
    r"\bsubsequently\b", r"\btherefore\b", r"\bhence\b", r"\bwherein\b",
    r"\baforementioned\b", r"\bhereby\b", r"\butilize\b", r"\bimplement\b",
    r"\bprocess(?:ing)?\b", r"\bparameters?\b", r"\bfunctionality\b",
    r"\bcomprehensive\b", r"\befficient(?:ly)?\b",
]

# 口语化表达词汇
_CASUAL_PATTERNS = [
    r"\bi want\b", r"\bi need\b", r"\bcan you\b", r"\bcould you\b",
    r"\bhelp me\b", r"\bplease\b", r"\bhey\b", r"\bhi\b", r"\bhello\b",
    r"\bgonna\b", r"\bwanna\b", r"\bgotta\b", r"\bthanks\b",
    r"\bthank you\b", r"\bhow do i\b", r"\bhow can i\b",
]

# 多步骤标记
_MULTI_STEP_PATTERNS = [
    r"\band then\b", r"\balso\b", r"\bafter that\b", r"\bfirst\b.*\bthen\b",
    r"\bstep \d\b", r"\bnext\b", r"\bsubsequently\b", r"\bin addition\b",
    r"\bmoreover\b", r"\badditionally\b", r"\bas well as\b",
]


def _count_pattern(text: str, patterns: list[str]) -> int:
    """统计文本中匹配正则模式的数量"""
    count = 0
    for pat in patterns:
        count += len(re.findall(pat, text, re.IGNORECASE))
    return count


def _extract_top_words(queries: list[str], n: int = 10) -> list[tuple[str, int]]:
    """提取高频词（去除停用词和标点）"""
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "could",
        "should", "may", "might", "shall", "can", "to", "of", "in", "for",
        "on", "with", "at", "by", "from", "as", "into", "through", "during",
        "before", "after", "above", "below", "between", "out", "off", "over",
        "under", "again", "further", "then", "once", "here", "there", "when",
        "where", "why", "how", "all", "both", "each", "few", "more", "most",
        "other", "some", "such", "no", "nor", "not", "only", "own", "same",
        "so", "than", "too", "very", "just", "because", "but", "and", "or",
        "if", "while", "about", "up", "it", "its", "i", "me", "my", "we",
        "our", "you", "your", "he", "him", "his", "she", "her", "they",
        "them", "their", "this", "that", "these", "those", "what", "which",
        "who", "whom", "am", "that", "don", "t", "s", "re", "ve", "ll",
        "d", "m", "didn", "doesn", "isn", "wasn", "aren", "weren",
    }
    counter = Counter()
    for q in queries:
        words = q.lower().translate(str.maketrans("", "", string.punctuation)).split()
        words = [w for w in words if w not in stopwords and len(w) > 2]
        counter.update(words)
    return counter.most_common(n)


def compute_metrics(task_name: str, queries: list[str], categories: list[str]) -> dict:
    """计算单个task的15个统计指标"""
    n = len(queries)

    # 基础统计
    word_counts = [len(q.split()) for q in queries]
    char_counts = [len(q) for q in queries]

    # 句式特征
    question_count = sum(1 for q in queries if "?" in q)
    # 祈使句：以动词开头
    imperative_count = 0
    for q in queries:
        first_word = q.strip().split()[0].lower().strip(string.punctuation) if q.strip() else ""
        if first_word in _VERB_LEMMAS:
            imperative_count += 1
    declarative_count = n - question_count - imperative_count

    sentence_counts = []
    for q in queries:
        sents = re.split(r'[.?!]+', q)
        sents = [s.strip() for s in sents if s.strip()]
        sentence_counts.append(len(sents))

    # 语义特征
    all_verbs = Counter()
    for q in queries:
        words = q.lower().translate(str.maketrans("", "", string.punctuation)).split()
        for w in words:
            if w in _VERB_LEMMAS:
                all_verbs[w] += 1

    top_nouns = _extract_top_words(queries, 10)
    multi_step_count = sum(1 for q in queries if _count_pattern(q, _MULTI_STEP_PATTERNS) > 0)

    # 风格特征
    formal_count = sum(1 for q in queries if _count_pattern(q, _FORMAL_PATTERNS) > 0)
    casual_count = sum(1 for q in queries if _count_pattern(q, _CASUAL_PATTERNS) > 0)

    # 具体程度：含数字、引号、专有名词的比例
    specific_count = 0
    for q in queries:
        has_number = bool(re.search(r'\d+', q))
        has_quote = '"' in q or '"' in q or "'" in q
        if has_number or has_quote:
            specific_count += 1

    # 标签分布
    cat_counter = Counter(categories)
    # category 可能是逗号分隔的
    expanded_cats = Counter()
    for cat_list in categories:
        for c in str(cat_list).split(","):
            c = c.strip()
            if c:
                expanded_cats[c] += 1

    return {
        "task": task_name,
        "count": n,
        # 基础统计
        "avg_word_count": round(sum(word_counts) / n, 1) if n else 0,
        "word_count_min": min(word_counts) if n else 0,
        "word_count_max": max(word_counts) if n else 0,
        "avg_char_count": round(sum(char_counts) / n, 1) if n else 0,
        # 句式特征
        "question_rate": round(question_count / n * 100, 1) if n else 0,
        "imperative_rate": round(imperative_count / n * 100, 1) if n else 0,
        "declarative_rate": round(declarative_count / n * 100, 1) if n else 0,
        "avg_sentence_count": round(sum(sentence_counts) / n, 1) if n else 0,
        # 语义特征
        "top_verbs": all_verbs.most_common(10),
        "top_nouns": top_nouns,
        "multi_step_rate": round(multi_step_count / n * 100, 1) if n else 0,
        # 风格特征
        "formal_rate": round(formal_count / n * 100, 1) if n else 0,
        "casual_rate": round(casual_count / n * 100, 1) if n else 0,
        "specificity_rate": round(specific_count / n * 100, 1) if n else 0,
        # 类别
        "categories": dict(expanded_cats.most_common()),
    }


# 数据加载

def load_all_subsets(limit_per_task: int | None = None) -> dict[str, dict]:
    """加载所有subset，返回 {task_name: {"queries": [...], "categories": [...]}}"""
    configs = get_dataset_config_names("Lux1997/Tool-REX-Queries")
    logger.info(f"发现 {len(configs)} 个 subset")

    all_data = {}
    for task in configs:
        try:
            ds = load_dataset("Lux1997/Tool-REX-Queries", task, split="queries")
            queries = ds["query"]
            categories = ds["category"]
            if limit_per_task:
                queries = queries[:limit_per_task]
                categories = categories[:limit_per_task]
            all_data[task] = {"queries": queries, "categories": categories}
            logger.info(f"  {task}: {len(queries)} 条")
        except Exception as e:
            logger.warning(f"  {task}: 加载失败 - {e}")
    return all_data


# LLM 定性分析

_SYSTEM_PROMPT = """You are an expert at analyzing user query distributions for tool retrieval tasks. Your job is to examine all real test queries of a given task and produce a structured analysis report that directly guides LLM-based query synthesis.

Analyze these dimensions (answer each one):

1. **Sentence patterns**: Extract 3-5 high-frequency sentence templates with their ratios and real examples. E.g.: "Can you...?"(91%), "I need to..."(40%)

2. **Top openings**: What are the 3 most common opening words? What percentage does each account for?

3. **Length distribution**: Average length? Min/max? Where do most queries cluster? Single or multi-sentence?

4. **Multi-step ratio**: Do queries combine multiple sub-tasks? What percentage uses "also/and/then/after that"?

5. **Tone and formality**: Formal or casual? Polite requests or direct commands? Any persona/scenario descriptions?

6. **Specificity**: Do queries include concrete values (numbers, dates, names, file paths, URLs)? What percentage?

7. **Representative samples**: Pick 5 real queries that best represent the task's style (covering short/medium/long, different patterns).

8. **Synthesis guidance**: Based on the analysis, give 3 specific prompt design tips. Each tip must include:
   - The tip (how to write the prompt)
   - Evidence (which distribution pattern supports it)
   - Expected effect

Respond in English with JSON format:
{
  "task_name": "task name",
  "sentence_patterns": [{"pattern": "sentence template", "ratio": "estimated %", "example": "real example"}],
  "top_openings": [{"word": "opening word", "ratio": "estimated %"}],
  "length_distribution": "description of length stats",
  "multi_step_description": "multi-step characteristics",
  "tone_and_formality": "tone and formality description",
  "specificity_description": "specificity description",
  "representative_queries": ["5 representative real queries"],
  "prompt_tips": [
    {"tip": "tip content", "reason": "data evidence", "expected_effect": "expected effect"},
    {"tip": "...", "reason": "...", "expected_effect": "..."},
    {"tip": "...", "reason": "...", "expected_effect": "..."}
  ]
}"""


def build_analysis_prompt(task_name: str, metrics: dict, queries_sorted: list[str]) -> list[dict]:
    """构建单个task的分析prompt"""
    # 统计量摘要 — 突出关键指标
    verbs = ", ".join(f"{w}({c})" for w, c in metrics.get("top_verbs", [])[:5])
    nouns = ", ".join(f"{w}({c})" for w, c in metrics.get("top_nouns", [])[:5])

    stats_text = f"""## 任务: {task_name}（共 {metrics['count']} 条真实测试查询）

### 已计算的定量指标
| 指标 | 值 |
|------|-----|
| 平均词数 | {metrics['avg_word_count']}（范围 {metrics['word_count_min']}~{metrics['word_count_max']}） |
| 平均字符数 | {metrics['avg_char_count']} |
| 问句比例（含?） | {metrics['question_rate']}% |
| 祈使句比例（动词开头） | {metrics['imperative_rate']}% |
| 陈述句比例 | {metrics['declarative_rate']}% |
| 平均句子数 | {metrics['avg_sentence_count']} |
| 多步骤比例（含also/then等） | {metrics['multi_step_rate']}% |
| 正式表达比例 | {metrics['formal_rate']}% |
| 口语化比例 | {metrics['casual_rate']}% |
| 含具体数值/引号比例 | {metrics['specificity_rate']}% |
| 高频动词 | {verbs} |
| 高频名词 | {nouns} |
| 标签分布 | {metrics.get('categories', {})} |
"""

    # 全量查询（按词数排序，短的在前）
    queries_text = "### 全量测试查询（按词数从短到长排序）\n\n"
    for i, q in enumerate(queries_sorted, 1):
        queries_text += f"{i}. {q}\n"

    user_content = stats_text + "\n\n" + queries_text

    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# 主流程

def main():
    parser = argparse.ArgumentParser(description="Tool-REX 测试查询全量分析")
    parser.add_argument("--limit", type=int, default=None, help="每个task最多加载的条目数（默认全量）")
    parser.add_argument("--output", type=Path, default=exconfig.data_dir / "toolrex/query_analysis.jsonl", help="输出JSONL路径")
    parser.add_argument("--stats-output", type=Path, default=exconfig.data_dir / "toolrex/query_stats.json", help="统计量JSON输出路径")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path = Path(args.stats_output)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    # Step 1: 加载数据 & 计算统计量
    logger.info("=" * 60)
    logger.info("Step 1: 加载所有subset并计算统计指标")
    logger.info("=" * 60)

    all_data = load_all_subsets(limit_per_task=args.limit)
    all_metrics = {}

    for task_name, data in all_data.items():
        metrics = compute_metrics(task_name, data["queries"], data["categories"])
        all_metrics[task_name] = metrics
        logger.info(
            f"  {task_name}: count={metrics['count']}, "
            f"avg_w={metrics['avg_word_count']}, "
            f"q%={metrics['question_rate']}, "
            f"multi%={metrics['multi_step_rate']}"
        )

    # 保存统计量
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, ensure_ascii=False, indent=2)
    logger.info(f"统计量已保存到 {stats_path}")

    # Step 2: 构建LLM任务
    logger.info("=" * 60)
    logger.info("Step 2: 构建35个LLM分析任务")
    logger.info("=" * 60)

    llm_config = LLMConfig(thinking=True)

    tasks = []
    for task_name, data in all_data.items():
        # 按词数排序
        queries = data["queries"]
        paired = sorted(zip(queries, data["categories"]), key=lambda x: len(x[0].split()))
        queries_sorted = [q for q, _ in paired]

        metrics = all_metrics[task_name]
        messages = build_analysis_prompt(task_name, metrics, queries_sorted)

        task = Task(
            task_id=f"analyze_{task_name}",
            messages=messages,
            metadata={"task_name": task_name, "count": len(queries)},
        )
        tasks.append(task)

    logger.info(f"共 {len(tasks)} 个任务待处理")

    # Step 3: 并发执行
    logger.info("=" * 60)
    logger.info("Step 3: 并发执行LLM分析")
    logger.info("=" * 60)

    def result_parser(raw_response: str, task) -> dict:
        """解析LLM返回的JSON"""
        text = raw_response.strip()
        # 尝试直接解析
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
        # 尝试提取```json```块
        match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1).strip())
            except json.JSONDecodeError:
                pass
        # 尝试找第一个{...}
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
        raise ValueError(f"无法解析LLM响应为JSON")

    processor = Processor(
        config=llm_config,
        output_file=str(output_path),
        result_parser=result_parser,
        response_format={"type": "json_object"},
    )
    processor.add_tasks(tasks)
    processor.run()

    stats = processor.get_stats()
    logger.info(f"分析完成: {stats}")
    logger.info(f"结果已保存到 {output_path}")


if __name__ == "__main__":
    main()
