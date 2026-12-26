"""速率限制器：滑动窗口"""

import asyncio
import logging
import random
import time
from collections import deque

logger = logging.getLogger(__name__)


class SlidingWindowRateLimiter:
    """滑动窗口速率限制器

    - 60s 内请求数 <= rpm（硬上限）
    - 窗口未满 → 立即放行，充分利用并发槽
    - 窗口满 → 等最早记录过期 + 随机抖动，避免雷群

    Args:
        rpm: 每分钟最大请求数，0 表示不限制
    """

    def __init__(self, rpm: int = 100):
        self.rpm = rpm
        self._timestamps = deque()
        self._lock = asyncio.Lock()
        self._backoff_until: float = 0.0

    async def acquire(self):
        """获取一个请求许可"""
        if self.rpm <= 0:
            return

        while True:
            wait = 0.0
            async with self._lock:
                now = time.monotonic()

                # 退避
                if self._backoff_until > now:
                    wait = max(wait, self._backoff_until - now)

                # 清理过期记录
                cutoff = now - 60.0
                while self._timestamps and self._timestamps[0] < cutoff:
                    self._timestamps.popleft()

                # 窗口满 → 等最早记录过期 + 抖动
                if len(self._timestamps) >= self.rpm:
                    wait = max(wait, self._timestamps[0] + 60.0 - now) * random.uniform(0.8, 1.2)

                if wait == 0:
                    self._timestamps.append(now)
                    return

            await asyncio.sleep(wait)

    def report_rate_limit(self, wait_seconds: float):
        """设置全局退避截止时间"""
        deadline = time.monotonic() + wait_seconds
        if deadline > self._backoff_until:
            self._backoff_until = deadline
            logger.debug(f"全局退避 {wait_seconds:.1f}s")

    def reset(self):
        """重置速率限制器"""
        self._timestamps.clear()
        self._backoff_until = 0.0
