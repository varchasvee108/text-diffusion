from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FLOW_SAMPLERS = ("euler",)
MASKED_SAMPLERS = ("confidence", "ancestral")


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectConfig(_Section):
    name: str = "text-diffusion"
    seed: int = Field(1008, ge=0)
    checkpoint_dir: str = "checkpoints"
    output_dir: str = "outputs"


class DataConfig(_Section):
    dataset: str | None = "roneneldan/TinyStories"
    subset: str | None = None
    train_split: str = "train"
    val_split: str | None = "validation"
    train_files: list[str] = []
    val_files: list[str] = []
    format: Literal["text", "json", "csv", "parquet"] | None = None
    sample_by: Literal["line", "paragraph", "document"] = "paragraph"
    separator: str | None = None
    text_field: str = "text"
    val_fraction: float = Field(0.01, gt=0.0, lt=0.5)
    fix_mojibake: bool = False
    tokenizer: str = "gpt2"
    cache_dir: str = "data/cache"
    block_size: int = Field(256, ge=16, le=4096)
    packing: bool = False
    num_workers: int = Field(4, ge=0)
    num_proc: int = Field(8, ge=1)

    @field_validator("train_files", "val_files", mode="before")
    @classmethod
    def _as_list(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_source(self) -> "DataConfig":
        if not self.train_files and not self.dataset:
            raise ValueError("Set data.train_files (local files) or data.dataset (HuggingFace dataset)")
        if self.val_files and not self.train_files:
            raise ValueError("data.val_files requires data.train_files")
        return self

    @property
    def is_local(self) -> bool:
        return bool(self.train_files)


class ModelConfig(_Section):
    d_model: int = Field(768, gt=0)
    n_layers: int = Field(12, gt=0)
    n_heads: int = Field(12, gt=0)
    mlp_ratio: float = Field(4.0, gt=0)
    dropout: float = Field(0.0, ge=0.0, lt=1.0)
    tie_embeddings: bool = True
    gradient_checkpointing: bool = False

    @model_validator(mode="after")
    def _check_heads(self) -> "ModelConfig":
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dim must be even for rotary embeddings")
        return self


class DiffusionConfig(_Section):
    kind: Literal["flow", "masked"] = "flow"
    t_eps: float = Field(1e-3, gt=0.0, lt=0.5)
    embed_dim: int = Field(128, gt=0)
    time_shift: float = Field(3.0, gt=0.0)
    self_condition: bool = True
    sampler: Literal["euler", "confidence", "ancestral"] | None = None
    sampling_steps: int = Field(256, gt=0)
    block_length: int | None = Field(32, gt=0)
    temperature: float = Field(1.0, gt=0.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_sampler(self) -> "DiffusionConfig":
        allowed = FLOW_SAMPLERS if self.kind == "flow" else MASKED_SAMPLERS
        if self.sampler is None:
            self.sampler = allowed[0]
        if self.sampler not in allowed:
            raise ValueError(f"sampler {self.sampler!r} is not valid for kind={self.kind!r}; use one of {allowed}")
        return self


class TrainingConfig(_Section):
    micro_batch_size: int = Field(32, gt=0)
    grad_accum_steps: int = Field(2, gt=0)
    max_steps: int = Field(80_000, gt=0)
    lr: float = Field(3e-4, gt=0.0)
    min_lr_ratio: float = Field(0.1, ge=0.0, le=1.0)
    warmup_steps: int = Field(2_000, ge=0)
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = Field(0.1, ge=0.0)
    grad_clip: float = Field(1.0, gt=0.0)
    ema_decay: float = Field(0.9999, ge=0.0, lt=1.0)
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    compile: bool = True
    log_interval: int = Field(50, gt=0)
    eval_interval: int = Field(2_000, gt=0)
    eval_batches: int = Field(50, gt=0)
    sample_interval: int = Field(5_000, gt=0)
    num_samples: int = Field(4, gt=0)
    save_interval: int = Field(1_000, gt=0)


class LoggingConfig(_Section):
    wandb: bool = True
    wandb_project: str = "text-diffusion"
    run_name: str | None = None


class Config(_Section):
    project: ProjectConfig = ProjectConfig()
    data: DataConfig = DataConfig()
    model: ModelConfig = ModelConfig()
    diffusion: DiffusionConfig = DiffusionConfig()
    training: TrainingConfig = TrainingConfig()
    logging: LoggingConfig = LoggingConfig()

    @classmethod
    def load(cls, path: str | Path, overrides: list[str] | None = None) -> "Config":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Config file not found at {path}")
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        for item in overrides or []:
            apply_override(raw, item)
        return cls.model_validate(raw)


def _parse_value(text: str) -> Any:
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def apply_override(raw: dict, item: str) -> None:
    if "=" not in item:
        raise ValueError(f"Override must look like section.key=value, got {item!r}")
    key, value = item.split("=", 1)
    *parents, leaf = key.strip().split(".")
    node = raw
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = _parse_value(value.strip())
