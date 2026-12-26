"""合成器配置"""

from pathlib import Path

from pydantic import BaseModel, model_validator

from tool_retrieval.config import exconfig


class SynthesizerConfig(BaseModel):
    """批量查询合成配置"""

    dataset: str = "toolrex.apibank"

    batch_size: int = 10
    num_rounds: int = 3
    output_name: str = "query_shot_from_synth.jsonl"

    max_concurrency: int = 20
    timeout: int = 120
    limit: int | None = None

    @property
    def max_tokens(self) -> int:
        return self.batch_size * 128

    @property
    def output_dir(self) -> Path:
        parts = self.dataset.split(".")
        if parts[0] == "toolrex":
            return exconfig.data_dir / "toolrex" / "query_shots" / Path(*parts[1:])
        if parts[0] == "toolbench":
            return exconfig.data_dir / "toolbench"
        return exconfig.data_dir.joinpath(*parts)

    @property
    def checkpoint_dir(self) -> Path:
        return exconfig.query_synth_runs_dir.joinpath(*self.dataset.split("."))

    @model_validator(mode="after")
    def validate_dataset(self):
        from tool_retrieval.dataset import get_dataset

        get_dataset(self.dataset)  # 不存在则抛 ValueError
        return self

    def get_checkpoint_file(self, round_id: int) -> Path:
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        return self.checkpoint_dir / f".checkpoint_synth_round_{round_id}.jsonl"

    def get_final_output(self) -> Path:
        return self.output_dir / self.output_name
