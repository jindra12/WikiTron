"""Validated configuration loaded from JSON or TOML."""

from __future__ import annotations

import json
import math
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping

from .resources import ResourceLimits

RAG_BUNDLE_SIZES = ("small", "medium", "large")


def _from_dict(cls: type, values: Mapping[str, Any]):
    if not isinstance(values, Mapping):
        raise ValueError(f"{cls.__name__} settings must be a mapping")
    known = {item.name for item in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} settings: {sorted(unknown)}")
    return cls(**dict(values))


@dataclass(frozen=True)
class ClientConfig:
    url: str = "http://127.0.0.1:8000/v1"
    model: str = "cascade"
    api_key_env: str = "WIKITRON_API_KEY"
    reasoning_effort: str = ""
    max_tokens: int = 512
    temperature: float = 0.2
    timeout_seconds: float = 60.0

    def validate(self) -> None:
        if not self.url or not self.model:
            raise ValueError("client url and model are required")
        if not isinstance(self.reasoning_effort, str):
            raise ValueError("reasoning_effort must be a string")
        if self.max_tokens <= 0 or self.timeout_seconds <= 0:
            raise ValueError("client limits must be positive")
        if not 0 <= self.temperature <= 2:
            raise ValueError("temperature must be between 0 and 2")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "ClientConfig":
        return _from_dict(cls, values)


@dataclass(frozen=True)
class RetrieverConfig:
    url: str = "http://127.0.0.1:8001/search"
    timeout_seconds: float = 30.0
    input: str = ""
    file: str = ""
    revision: str = ""
    repo_type: str = "auto"
    output_dir: str = "rag/hf"
    index_path: str = "rag/retriever.sqlite3"

    def validate(self) -> None:
        if not self.url and not self.input:
            raise ValueError("retriever url or input is required")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        for name in ("input", "file", "revision", "output_dir", "index_path"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"retriever {name} must be a string")
        if not self.output_dir or not self.index_path:
            raise ValueError("retriever output_dir and index_path are required")
        if self.repo_type not in {"auto", "model", "dataset"}:
            raise ValueError("retriever repo_type must be auto, model, or dataset")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "RetrieverConfig":
        return _from_dict(cls, values)


@dataclass(frozen=True)
class DatasetConfig:
    base_prompt_set_size: int = 64
    training_set_size: int = 4096
    final_validation_set_size: int = 512
    topics: tuple[str, ...] = (
        "agentic coding",
        "cybersecurity/terminal work",
        "math/STEM",
    )
    adaptive: bool = True

    def validate(self) -> None:
        sizes = (
            self.base_prompt_set_size,
            self.training_set_size,
            self.final_validation_set_size,
        )
        if any(size <= 0 for size in sizes):
            raise ValueError("dataset sizes must be positive")
        if not self.topics or any(not topic.strip() for topic in self.topics):
            raise ValueError("at least one non-empty topic is required")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "DatasetConfig":
        values = dict(values)
        if "topics" in values:
            if isinstance(values["topics"], str):
                raise ValueError("topics must be a list")
            values["topics"] = tuple(values["topics"])
        return _from_dict(cls, values)


@dataclass(frozen=True)
class CapabilityConfig:
    count: int = 64
    database: str = "data/capabilities.sqlite3"
    capabilities: str = "agentic coding, cybersecurity/terminal work, mathematics and STEM"
    batch_size: int = 8
    baseline: ClientConfig | None = None
    candidate: ClientConfig | None = None

    def validate(self) -> None:
        if self.count <= 0 or self.batch_size <= 0:
            raise ValueError("capability count and batch size must be positive")
        if not self.database or not self.capabilities.strip():
            raise ValueError("capability database and description are required")
        if self.baseline is not None:
            self.baseline.validate()
        if self.candidate is not None:
            self.candidate.validate()

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "CapabilityConfig":
        values = dict(values)
        for name in ("baseline", "candidate"):
            if name in values and values[name] is not None:
                values[name] = ClientConfig.from_dict(values[name])
        return _from_dict(cls, values)


@dataclass(frozen=True)
class MainTrainingConfig:
    question_count: int = 3000
    batch_size: int = 16
    database: str = "data/capabilities.sqlite3"
    output_dir: str = "data/main-training"
    agents_policy_path: str = "AGENTS.md"
    improvement_std_dev: float = 2.5
    regression_std_dev: float = 2.0
    baseline: ClientConfig | None = None
    candidate: ClientConfig | None = None

    def validate(self) -> None:
        if self.question_count <= 0 or self.batch_size <= 0:
            raise ValueError("main training counts must be positive")
        if self.improvement_std_dev < 0 or self.regression_std_dev < 0:
            raise ValueError("main training standard-deviation gates cannot be negative")
        if not self.database or not self.output_dir or not self.agents_policy_path:
            raise ValueError("main training database, output directory, and policy path are required")
        if self.baseline is not None:
            self.baseline.validate()
        if self.candidate is not None:
            self.candidate.validate()

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "MainTrainingConfig":
        values = dict(values)
        # Ignore legacy provider-specific keys so existing configs can be migrated.
        values.pop("search", None)
        values.pop("max_tool_rounds", None)
        for name in ("baseline", "candidate"):
            if name in values and values[name] is not None:
                values[name] = ClientConfig.from_dict(values[name])
        return _from_dict(cls, values)


@dataclass(frozen=True)
class TrainingConfig:
    model_path: str = "models/model.gguf"
    model_file: str = ""
    model_revision: str = ""
    model_output_dir: str = "models"
    inference_binary: str = ""
    skip_model_validation: bool = False
    trainer_path: str = "vendor/llama-tq/build/bin/llama-finetune"
    data_path: str = "data/train.jsonl"
    output_prefix: str = "artifacts/adapter"
    working_directory: str = "."
    target_regex: str = r"attn_(q|k|v|output)\.weight|ffn_(gate|down|up)_exps\.weight"
    rank: int = 16
    alpha: float = 32.0
    learning_rate: float = 1e-4
    optimizer: str = "adamw"
    epochs: int = 2
    reasoning: str = "off"
    validation_split: float = 0.05
    early_stop: int = 0
    stop_after: int = 0
    gradient_checkpoint: bool = True
    flash_attention: str = "on"
    resources: ResourceLimits = field(default_factory=ResourceLimits)

    def validate(self) -> None:
        for name in ("model_path", "model_output_dir", "trainer_path", "data_path", "output_prefix"):
            if not getattr(self, name):
                raise ValueError(f"{name} is required")
        for name in ("model_file", "model_revision", "inference_binary"):
            if not isinstance(getattr(self, name), str):
                raise ValueError(f"{name} must be a string")
        if not isinstance(self.skip_model_validation, bool):
            raise ValueError("skip_model_validation must be a boolean")
        if self.rank <= 0 or self.alpha <= 0 or self.learning_rate <= 0:
            raise ValueError("LoRA rank, alpha, and learning rate must be positive")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.optimizer not in {"adamw", "sgd"}:
            raise ValueError("optimizer must be adamw or sgd")
        if self.reasoning not in {"on", "off", "auto"}:
            raise ValueError("reasoning must be on, off, or auto")
        if not 0 <= self.validation_split < 1:
            raise ValueError("validation_split must be in [0, 1)")
        if self.early_stop < 0 or self.stop_after < 0:
            raise ValueError("early_stop and stop_after cannot be negative")
        if self.flash_attention not in {"on", "off", "auto"}:
            raise ValueError("flash_attention must be on, off, or auto")
        self.resources.validate()

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "TrainingConfig":
        values = dict(values)
        if "resources" in values:
            values["resources"] = ResourceLimits.from_dict(values["resources"])
        return _from_dict(cls, values)


@dataclass(frozen=True)
class RagConfig:
    size: str = "small"
    root: str = "rag"
    articles: int = 0
    rag_time_budget_hours: float = 24.0
    category: str = "auto"
    category_count: int = 3
    dump_url: str = ""
    model: str = "gpt-4.1"
    embedding_model: str = "text-embedding-3-large"
    method: str = "standard"
    concurrent_requests: int = 2
    chunk_size: int = 262144
    chunk_overlap: int = 100
    chunk_encoding_model: str = "o200k_base"
    embedding_batch_size: int = 4
    max_gleanings: int = 0
    api_base: str = ""
    api_key_env: str = "GRAPHRAG_API_KEY"
    use_validator: bool = True
    timeout_seconds: float = 86400.0
    # None auto-enables unobtrusive mode for loopback APIs.
    unobtrusive: bool | None = None
    unobtrusive_router_url: str = ""
    unobtrusive_yield_seconds: float = 120.0
    unobtrusive_poll_seconds: float = 5.0

    def validate(self) -> None:
        if self.size not in RAG_BUNDLE_SIZES:
            raise ValueError(f"rag size must be one of {RAG_BUNDLE_SIZES}")
        if not self.root or not self.model or not self.embedding_model:
            raise ValueError("rag root, model, and embedding_model are required")
        if not isinstance(self.api_key_env, str) or not isinstance(self.use_validator, bool):
            raise ValueError("rag api_key_env must be a string and use_validator must be boolean")
        if self.articles < 0:
            raise ValueError("rag articles cannot be negative")
        if (
            isinstance(self.rag_time_budget_hours, bool)
            or not isinstance(self.rag_time_budget_hours, (int, float))
            or not math.isfinite(self.rag_time_budget_hours)
            or self.rag_time_budget_hours < 0
        ):
            raise ValueError("rag time budget must be a non-negative finite number")
        if not isinstance(self.category, str) or not self.category.strip():
            raise ValueError("rag category must be a non-empty string")
        if (
            not isinstance(self.category_count, int)
            or isinstance(self.category_count, bool)
            or self.category_count <= 0
        ):
            raise ValueError("rag category_count must be a positive integer")
        if self.method not in {"standard", "fast"}:
            raise ValueError("rag method must be standard or fast")
        if (
            not isinstance(self.concurrent_requests, int)
            or isinstance(self.concurrent_requests, bool)
            or self.concurrent_requests <= 0
        ):
            raise ValueError("rag concurrent_requests must be a positive integer")
        if self.timeout_seconds <= 0:
            raise ValueError("rag timeout_seconds must be positive")
        for name in ("chunk_size", "embedding_batch_size"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"rag {name} must be a positive integer")
        if (
            not isinstance(self.chunk_overlap, int)
            or isinstance(self.chunk_overlap, bool)
            or self.chunk_overlap < 0
            or self.chunk_overlap >= self.chunk_size
        ):
            raise ValueError("rag chunk_overlap must be non-negative and smaller than chunk_size")
        if not isinstance(self.chunk_encoding_model, str) or not self.chunk_encoding_model.strip():
            raise ValueError("rag chunk_encoding_model is required")
        if (
            not isinstance(self.max_gleanings, int)
            or isinstance(self.max_gleanings, bool)
            or self.max_gleanings < 0
        ):
            raise ValueError("rag max_gleanings must be a non-negative integer")
        if self.unobtrusive is not None and not isinstance(self.unobtrusive, bool):
            raise ValueError("rag unobtrusive must be a boolean or null")
        if not isinstance(self.unobtrusive_router_url, str):
            raise ValueError("rag unobtrusive_router_url must be a string")
        for name in ("unobtrusive_yield_seconds", "unobtrusive_poll_seconds"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"rag {name} must be a positive number")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "RagConfig":
        return _from_dict(cls, values)


@dataclass(frozen=True)
class Settings:
    datasets: DatasetConfig = field(default_factory=DatasetConfig)
    capabilities: CapabilityConfig = field(default_factory=CapabilityConfig)
    main_training: MainTrainingConfig = field(default_factory=MainTrainingConfig)
    trainee: ClientConfig = field(default_factory=ClientConfig)
    verifier: ClientConfig = field(default_factory=ClientConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    rag: RagConfig = field(default_factory=RagConfig)
    verifier_command: str = ""

    def validate(self) -> None:
        if not isinstance(self.verifier_command, str):
            raise ValueError("verifier_command must be a string")
        self.datasets.validate()
        self.capabilities.validate()
        self.main_training.validate()
        self.trainee.validate()
        self.verifier.validate()
        self.retriever.validate()
        self.training.validate()
        self.rag.validate()

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "Settings":
        if not isinstance(values, Mapping):
            raise ValueError("configuration must be a mapping")
        known = {item.name for item in fields(cls)}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown configuration sections: {sorted(unknown)}")
        settings = cls(
            datasets=DatasetConfig.from_dict(values.get("datasets", {})),
            capabilities=CapabilityConfig.from_dict(values.get("capabilities", {})),
            main_training=MainTrainingConfig.from_dict(values.get("main_training", {})),
            trainee=ClientConfig.from_dict(values.get("trainee", {})),
            verifier=ClientConfig.from_dict(values.get("verifier", {})),
            retriever=RetrieverConfig.from_dict(values.get("retriever", {})),
            training=TrainingConfig.from_dict(values.get("training", {})),
            rag=RagConfig.from_dict(values.get("rag", {})),
            verifier_command=values.get("verifier_command", ""),
        )
        settings.validate()
        return settings


def load_config(path: str | Path) -> Settings:
    """Load JSON or TOML and validate all sections."""

    config_path = Path(path)
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() == ".toml":
        values = tomllib.loads(text)
    else:
        values = json.loads(text)
    return Settings.from_dict(values)
