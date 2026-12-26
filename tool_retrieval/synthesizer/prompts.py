# 注册表：数据集 → 提示词列表

from tool_retrieval.synthesizer._prompts import _TOOLBENCH_PROMPTS, _TOOREX_PROMPTS

PROMPT_REGISTRY: dict[str, list[dict]] = {}

for _subset, _prompts in _TOOLBENCH_PROMPTS.items():
    # 注册 toolbench 多个类别的专属提示词
    PROMPT_REGISTRY[f"toolbench.{_subset}"] = _prompts

for _subset, _prompts in _TOOREX_PROMPTS.items():
    # 注册 toolrex 35 个 task 的专属提示词
    PROMPT_REGISTRY[f"toolrex.{_subset}"] = _prompts


def get_round_config(dataset: str, round_id: int) -> dict:
    """获取提示词配置（dataset 为点路径，如 toolrex.apigen）"""
    prompts = PROMPT_REGISTRY.get(dataset)

    if prompts is None:
        raise ValueError(f"Unknown dataset: '{dataset}'. Available: {list(PROMPT_REGISTRY.keys())}")
    if round_id < 0 or round_id >= len(prompts):
        raise ValueError(f"round_id={round_id} out of range. Valid: 0-{len(prompts) - 1}")

    return prompts[round_id]


def get_all_round_names(dataset: str) -> list[str]:
    """获取所有轮次名称（dataset 为点路径）"""
    prompts = PROMPT_REGISTRY.get(dataset, [])
    return [p["name"] for p in prompts]


from tool_retrieval.dataset import Document


def build_batch_prompt(
    docs: list[Document],
    dataset: str,
    round_id: int,
) -> list[dict[str, str]]:
    """构建批量合成 prompt

    Args:
        docs: Document 对象列表
        dataset: 数据集点路径 (如 toolrex.apigen)
        round_id: 轮次 ID

    Returns:
        messages 列表 [{"role": "system", ...}, {"role": "user", ...}]
    """
    config = get_round_config(dataset, round_id)
    system_prompt = config["system_prompt"]

    # 构建工具信息列表
    tool_entries = [f"[{i}] {doc.to_text()}" for i, doc in enumerate(docs, 1)]

    user_prompt = (
        f"Generate one `user query` for each of the following {len(docs)} tools:\n\n"
        + "\n\n".join(tool_entries)
        + "\n\nRespond with a JSON object where each key is the tool index:"
        + "\n{"
        + ",\n".join(f'  "{i}": "..."' for i in range(1, len(docs) + 1))
        + "\n}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
