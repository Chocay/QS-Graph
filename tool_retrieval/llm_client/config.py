"""LLM 客户端配置中心（基于 pydantic v2 BaseSettings）

api_key、base_url、model 从环境变量读取，其余参数使用默认值。
"""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LLMConfig(BaseSettings):
    """LLM 客户端配置

    环境变量：
        LLM_API_KEY: API 密钥
        LLM_BASE_URL: API 基础地址
        LLM_MODEL: 模型名称
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    api_key: str = Field(..., alias="LLM_API_KEY")
    base_url: str = Field(..., alias="LLM_BASE_URL")
    model: str = Field(..., alias="LLM_MODEL")
    rpm: int = Field(..., alias="LLM_RPM")

    max_tokens: int | None = None
    temperature: float = 1.0
    thinking: bool = False
    
    max_concurrency: int = 10
    max_retries: int = 5
    retry_base_delay: float = 1
    timeout: float = 60
