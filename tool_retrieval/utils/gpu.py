"""
GPU 自动选择工具

在多卡服务器上自动检测显存占用，选择最空闲的 GPU。
"""

import subprocess
from dataclasses import dataclass


@dataclass
class GPUInfo:
    """单张 GPU 的状态信息"""

    index: int
    name: str
    total_mb: int  # 总显存 (MB)
    used_mb: int  # 已用显存 (MB)
    free_mb: int  # 空闲显存 (MB)
    utilization: int  # GPU 利用率 (%)

    @property
    def usage_ratio(self) -> float:
        """显存使用率 (0~1)"""
        return self.used_mb / self.total_mb if self.total_mb > 0 else 1.0

    def __repr__(self) -> str:
        return (
            f"GPU {self.index}: {self.name} | "
            f"{self.used_mb}/{self.total_mb} MB ({self.usage_ratio*100:.1f}%) | "
            f"util={self.utilization}%"
        )


def query_gpus() -> list[GPUInfo]:
    """
    通过 nvidia-smi 查询所有 GPU 的显存和利用率。

    Returns:
        GPUInfo 列表，按 GPU index 排序
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            raise RuntimeError(f"nvidia-smi failed: {result.stderr}")
    except FileNotFoundError:
        raise RuntimeError("nvidia-smi not found. Is NVIDIA driver installed?")

    gpus = []
    for line in result.stdout.strip().split("\n"):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        gpus.append(
            GPUInfo(
                index=int(parts[0]),
                name=parts[1],
                total_mb=int(parts[2]),
                used_mb=int(parts[3]),
                free_mb=int(parts[4]),
                utilization=int(parts[5]),
            )
        )
    return gpus


def select_gpu(
    min_free_mb: int = 2048,
    exclude: list[int] = None,
    strategy: str = "max_free",
) -> int:
    """
    自动选择最空闲的 GPU。

    Args:
        min_free_mb: 最低空闲显存要求 (MB)，低于此值的 GPU 不予考虑
        exclude: 排除的 GPU index 列表
        strategy: 选择策略
            - "max_free": 选空闲显存最多的（默认，推荐）
            - "min_usage": 选使用率最低的
            - "min_util": 选 GPU 利用率最低的

    Returns:
        选中的 GPU index，如果没有符合条件的返回 None
    """
    exclude = set(exclude or [])
    gpus = query_gpus()

    candidates = [g for g in gpus if g.index not in exclude and g.free_mb >= min_free_mb]

    if not candidates:
        return None

    if strategy == "max_free":
        best = max(candidates, key=lambda g: g.free_mb)
    elif strategy == "min_usage":
        best = min(candidates, key=lambda g: g.usage_ratio)
    elif strategy == "min_util":
        best = min(candidates, key=lambda g: g.utilization)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return best.index


def auto_select_device(
    min_free_mb: int = 2048,
    exclude: list[int] = None,
    strategy: str = "max_free",
    fallback: str = "cuda:0",
    verbose: bool = True,
) -> str:
    """
    自动选择空闲 GPU 并返回 device 字符串。

    无可用 GPU 时回退到 fallback。

    Args:
        min_free_mb: 最低空闲显存 (MB)
        exclude: 排除的 GPU index
        strategy: 选择策略
        fallback: 无可用 GPU 时的回退 device
        verbose: 是否打印选择信息

    Returns:
        device 字符串，如 "cuda:2"
    """
    gpus = query_gpus()

    if verbose:
        print("\n[GPU] Status:")
        for g in gpus:
            marker = ""
            if g.index in (exclude or set()):
                marker = " (excluded)"
            elif g.free_mb < min_free_mb:
                marker = " (low memory)"
            print(f"  {g}{marker}")

    selected = select_gpu(min_free_mb=min_free_mb, exclude=exclude, strategy=strategy)

    if selected is not None:
        device = f"cuda:{selected}"
        if verbose:
            print(f"[GPU] Selected: {device} ({gpus[selected].free_mb} MB free)\n")
        return device
    else:
        if verbose:
            print(f"[GPU] No GPU meets min_free_mb={min_free_mb}, falling back to {fallback}\n")
        return fallback


def print_gpu_status() -> None:
    """打印所有 GPU 状态的便捷函数"""
    gpus = query_gpus()
    print(f"\n{'='*70}")
    print(f"GPU Status ({len(gpus)} devices)")
    print(f"{'='*70}")
    for g in gpus:
        bar_len = 30
        filled = int(g.usage_ratio * bar_len)
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"  GPU {g.index}: {g.name}")
        print(f"       [{bar}] {g.used_mb:>6}/{g.total_mb} MB ({g.usage_ratio*100:.1f}%)  util={g.utilization}%")
    print(f"{'='*70}\n")
