"""计算工具集合与依赖边的 F1 分数，以及工具序列的归一化编辑距离。"""

from typing import List, Dict, Set, Tuple
from collections import Counter


def compute_node_f1(
    predicted_tools: List[str],
    gold_tools: List[str],
) -> Dict[str, float]:
    """
    计算 Node F1-Score

    检查预测的工具集合是否选择了正确的工具。
    使用 multiset (多重集) 处理重复工具。

    Args:
        predicted_tools: 预测的工具名称列表 (有序)
        gold_tools: 真实的工具名称列表 (有序)

    Returns:
        dict with precision, recall, f1
    """
    pred_counter = Counter(predicted_tools)
    gold_counter = Counter(gold_tools)

    # 计算交集 (考虑重复)
    common = pred_counter & gold_counter
    tp = sum(common.values())

    pred_total = sum(pred_counter.values())
    gold_total = sum(gold_counter.values())

    precision = tp / pred_total if pred_total > 0 else 0.0
    recall = tp / gold_total if gold_total > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {'precision': precision, 'recall': recall, 'f1': f1}


def compute_link_f1(
    predicted_trajectory: List[str],
    gold_trajectory: List[str],
) -> Dict[str, float]:
    """
    计算 Link F1-Score

    检查预测的工具序列是否保留了正确的拓扑依赖信息。
    从轨迹中提取连续的工具对作为"边"，比较预测和真实的边集合。

    Args:
        predicted_trajectory: 预测的工具轨迹 (有序)
        gold_trajectory: 真实的工具轨迹 (有序)

    Returns:
        dict with precision, recall, f1
    """
    def extract_edges(traj: List[str]) -> Set[Tuple[str, str]]:
        """从轨迹中提取连续边"""
        return {(traj[i], traj[i + 1]) for i in range(len(traj) - 1)}

    pred_edges = extract_edges(predicted_trajectory)
    gold_edges = extract_edges(gold_trajectory)

    if not gold_edges and not pred_edges:
        return {'precision': 1.0, 'recall': 1.0, 'f1': 1.0}

    tp = len(pred_edges & gold_edges)
    precision = tp / len(pred_edges) if pred_edges else 0.0
    recall = tp / len(gold_edges) if gold_edges else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {'precision': precision, 'recall': recall, 'f1': f1}


def compute_ned(
    predicted_trajectory: List[str],
    gold_trajectory: List[str],
) -> float:
    """
    计算 Normalized Edit Distance (NED)

    评估预测序列与真实序列的编辑距离，归一化到 [0, 1]。
    NED = edit_distance / max(len(pred), len(gold))

    Args:
        predicted_trajectory: 预测的工具轨迹
        gold_trajectory: 真实的工具轨迹

    Returns:
        NED 值 (越低越好)
    """
    if not predicted_trajectory and not gold_trajectory:
        return 0.0

    n = len(predicted_trajectory)
    m = len(gold_trajectory)

    # 动态规划计算编辑距离
    dp = [[0] * (m + 1) for _ in range(n + 1)]

    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if predicted_trajectory[i - 1] == gold_trajectory[j - 1]:
                cost = 0
            else:
                cost = 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # 删除
                dp[i][j - 1] + 1,       # 插入
                dp[i - 1][j - 1] + cost, # 替换
            )

    edit_dist = dp[n][m]
    max_len = max(n, m)
    return edit_dist / max_len if max_len > 0 else 0.0


def evaluate_single(
    predicted_trajectory: List[str],
    gold_trajectory: List[str],
) -> Dict[str, float]:
    """
    单个样本的评测

    Args:
        predicted_trajectory: 预测的工具轨迹 (工具名称列表)
        gold_trajectory: 真实的工具轨迹 (工具名称列表)

    Returns:
        dict with n-F1, l-F1, NED
    """
    node_metrics = compute_node_f1(predicted_trajectory, gold_trajectory)
    link_metrics = compute_link_f1(predicted_trajectory, gold_trajectory)
    ned = compute_ned(predicted_trajectory, gold_trajectory)

    return {
        'n-precision': node_metrics['precision'],
        'n-recall': node_metrics['recall'],
        'n-f1': node_metrics['f1'],
        'l-precision': link_metrics['precision'],
        'l-recall': link_metrics['recall'],
        'l-f1': link_metrics['f1'],
        'ned': ned,
    }


def evaluate_batch(
    predictions: List[List[str]],
    golds: List[List[str]],
) -> Dict[str, float]:
    """
    批量评测

    Args:
        predictions: 预测的工具轨迹列表
        golds: 真实的工具轨迹列表

    Returns:
        dict with averaged metrics
    """
    assert len(predictions) == len(golds), \
        f"predictions ({len(predictions)}) != golds ({len(golds)})"

    all_metrics = []
    for pred, gold in zip(predictions, golds):
        metrics = evaluate_single(pred, gold)
        all_metrics.append(metrics)

    # 平均
    avg_metrics = {}
    for key in all_metrics[0].keys():
        avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)

    return avg_metrics


def print_gtool_metrics(metrics: Dict[str, float], method_name: str = "GTool") -> None:
    """
    打印 GTool 评测指标

    Args:
        metrics: evaluate_batch 返回的指标字典
        method_name: 方法名称
    """
    print("\n" + "=" * 60)
    print(f"Method: {method_name}")
    print("-" * 60)
    print(f"{'Metric':<20} {'Value':>10}")
    print("-" * 60)

    ordered_keys = [
        ('n-f1', 'n-F1 ↑'),
        ('l-f1', 'l-F1 ↑'),
        ('ned', 'NED ↓'),
        ('n-precision', 'n-Precision'),
        ('n-recall', 'n-Recall'),
        ('l-precision', 'l-Precision'),
        ('l-recall', 'l-Recall'),
    ]

    for key, label in ordered_keys:
        if key in metrics:
            print(f"{label:<20} {metrics[key]:>10.4f}")

    print("=" * 60)


if __name__ == '__main__':
    # 测试评测指标
    gold = ["Tool1", "Tool2", "Tool3", "Tool4"]
    pred_good = ["Tool1", "Tool2", "Tool3", "Tool4"]
    pred_ok = ["Tool1", "Tool3", "Tool2", "Tool4"]
    pred_bad = ["Tool5", "Tool6"]

    print("=== Test Evaluation Metrics ===\n")

    for name, pred in [("Perfect", pred_good), ("Reordered", pred_ok), ("Wrong", pred_bad)]:
        metrics = evaluate_single(pred, gold)
        print(f"{name}:")
        print(f"  n-F1: {metrics['n-f1']:.4f}")
        print(f"  l-F1: {metrics['l-f1']:.4f}")
        print(f"  NED:  {metrics['ned']:.4f}")
        print()

    # 批量评测测试
    predictions = [pred_good, pred_ok, pred_bad]
    golds = [gold, gold, gold]
    avg = evaluate_batch(predictions, golds)
    print("Batch Average:")
    print_gtool_metrics(avg, "Test")
