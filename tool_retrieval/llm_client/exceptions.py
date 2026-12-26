class LLMClientError(Exception):
    """llm_client 基础异常"""

    pass


class APIError(LLMClientError):
    """API 调用异常（非速率限制的其他错误）"""

    def __init__(self, message: str, status_code: int = None, response: dict = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class TaskNotFoundError(LLMClientError):
    """任务未找到"""

    def __init__(self, query_id: str):
        super().__init__(f"任务未找到: {query_id}")
        self.query_id = query_id


class MaxRetriesExceeded(LLMClientError):
    """超过最大重试次数"""

    def __init__(self, query_id: str, retries: int, last_error: Exception):
        super().__init__(f"任务 {query_id} 重试 {retries} 次后仍失败: {last_error}")
        self.query_id = query_id
        self.retries = retries
        self.last_error = last_error


class ValidationError(LLMClientError):
    """结果校验失败 — 由 result_parser 抛出，触发 Processor 重试 LLM 调用

    与返回 None 不同：抛出此异常会触发重试，返回 None 视为最终结果。
    """

    pass
