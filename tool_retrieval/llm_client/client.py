"""异步 LLM 客户端（带速率控制和重试）"""

import asyncio
import logging
from typing import Any

import openai

from .config import LLMConfig
from .exceptions import APIError, MaxRetriesExceeded
from .rate_limiter import SlidingWindowRateLimiter

logger = logging.getLogger(__name__)


class AsyncLLMClient:
    """异步 LLM 客户端

    基于 openai.AsyncOpenAI，集成：
    - asyncio.Semaphore 控制最大并发数
    - SlidingWindowRateLimiter 控制 RPM
    - 指数退避重试

    Args:
        config: LLMConfig 配置实例
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self._client = openai.AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url if config.base_url else None,
            timeout=config.timeout,
            max_retries=0,  # 禁用 SDK 内置重试，由我们自己控制
        ).with_options(timeout=1800.0)
        self._semaphore = asyncio.Semaphore(config.max_concurrency)
        self._rate_limiter = SlidingWindowRateLimiter(config.rpm)

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    async def close(self):
        """关闭底层 HTTP 客户端"""
        await self._client.close()

    async def complete(
        self,
        messages: list[dict[str, Any]],
        temperature: float = None,
        max_tokens: int = None,
        response_format: dict = None,
        thinking: bool = None,
    ) -> tuple[str, str]:
        """发送单条请求，返回 (thinking, text) 元组

        自动处理并发控制、速率限制和失败重试。

        Args:
            messages: 对话消息列表
            temperature: 温度参数，None 则使用配置默认值
            max_tokens: 最大 token 数，None 则使用配置默认值
            response_format: OpenAI 响应格式，如 {"type": "json_object"}
            thinking: 思考模式开关。None 使用默认行为，False 禁用思考，True 启用思考

        Returns:
            (reasoning_content, content) 元组，思考内容和最终回复文本

        Raises:
            MaxRetriesExceeded: 超过最大重试次数
        """
        last_error = None
        attempt = 0

        while attempt <= self.config.max_retries:
            try:
                async with self._semaphore:
                    await self._rate_limiter.acquire()

                    kwargs = dict(
                        model=self.config.model,
                        messages=messages,
                        temperature=temperature if temperature is not None else self.config.temperature,
                        max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
                    )
                    if response_format is not None:
                        kwargs["response_format"] = response_format
                    use_thinking = thinking if thinking is not None else self.config.thinking
                    kwargs["extra_body"] = {"thinking": {"type": "enabled" if use_thinking else "disabled"}}

                    response = await self._client.chat.completions.create(**kwargs)
                    text = response.choices[0].message.content or ""
                    reasoning = getattr(response.choices[0].message, "reasoning_content", None) or ""
                    return reasoning, text

            except openai.RateLimitError as e:
                wait = self.config.retry_base_delay * 5
                self._rate_limiter.report_rate_limit(wait)
                last_error = e

            except (openai.APIError, openai.APIConnectionError, openai.APITimeoutError) as e:
                attempt += 1
                if attempt <= self.config.max_retries:
                    wait = self.config.retry_base_delay * (2**attempt)
                    logger.warning(f"API 错误: {e}，等待 {wait:.1f}s 后重试 (第 {attempt} 次)")
                    await asyncio.sleep(wait)
                    last_error = e
                else:
                    raise APIError(f"API 调用失败: {e}", status_code=getattr(e, "status_code", None)) from e

            except Exception as e:
                raise APIError(f"未知错误: {e}") from e

        raise MaxRetriesExceeded(
            query_id="",
            retries=self.config.max_retries,
            last_error=last_error,
        )
