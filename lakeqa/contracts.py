from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class QuestionRecord:
    id: str
    question: str
    row_index: int


@dataclass(frozen=True)
class AnswerContract:
    multiline_allowed: bool = False
    uppercase_only: bool = False
    rounding_digits: int | None = None
    multiple_choice: bool = False


@dataclass
class AnswerRecord:
    id: str
    answer: str
    evidences: list[str]
    trace: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Candidate:
    path: str
    score: float
    locator: str = ""
    kind: str = "file"
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunConfig:
    provider_base_url: str = "http://192.168.2.75:8010/v1"
    text_base_url: str = ""
    vision_base_url: str = ""
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    audio_base_url: str = ""
    audio_api_key: str = ""
    text_model: str = ""
    vision_model: str = ""
    embedding_model: str = ""
    audio_model: str = "openai/whisper-large-v3"
    local_audio_model: str = "base.en"
    retrieval_top_k: int = 8
    max_question_calls: int = 24
    max_run_calls: int = 300
    max_question_seconds: int = 600
    temperature: float = 0.0
    max_output_tokens: int = 1024
    max_retry: int = 3
    enable_thinking: bool = False

    max_context_chars: int = 30000
    expand_linked_files: bool = True
    csv_rows_per_chunk: int = 200
    workbook_preview_rows: int = 250
    parquet_max_cells: int = 100000
    local_ocr: bool = True
    vision_ocr: bool = False
    api_key_env: str = "LOCAL_MODEL_API_KEY"
    api_key_required: bool = False
    app_name: str = "LakeQA"

    @classmethod
    def from_yaml(cls, path: Path | None) -> "RunConfig":
        if path is None:
            return cls()
        import yaml

        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        models = raw.get("models", {})
        provider = raw.get("provider", raw.get("openrouter", {}))
        retrieval = raw.get("retrieval", {})
        limits = raw.get("limits", {})
        generation = raw.get("generation", {})
        indexing = raw.get("indexing", {})
        fallback_url = provider.get("base_url", cls.provider_base_url)

        def model(role: str) -> tuple[str, str]:
            value = models.get(role, "")
            if isinstance(value, dict):
                return str(value.get("id", "")), str(value.get("base_url", fallback_url))
            return str(value), fallback_url

        text_model, text_base_url = model("text")
        vision_model, vision_base_url = model("vision")
        embedding_model, embedding_base_url = model("embedding")
        audio_model, audio_base_url = model("audio")
        audio_config = models.get("audio", {})
        embedding_config = models.get("embedding", {})
        local_audio_model = (
            str(audio_config.get("local_model", "base.en"))
            if isinstance(audio_config, dict)
            else "base.en"
        )
        return cls(
            provider_base_url=fallback_url,
            text_base_url=text_base_url,
            vision_base_url=vision_base_url,
            embedding_base_url=embedding_base_url,
            embedding_api_key=(
                str(embedding_config.get("api_key", ""))
                if isinstance(embedding_config, dict)
                else ""
            ),
            audio_base_url=audio_base_url,
            audio_api_key=(
                str(audio_config.get("api_key", ""))
                if isinstance(audio_config, dict)
                else ""
            ),
            text_model=text_model,
            vision_model=vision_model,
            embedding_model=embedding_model,
            audio_model=audio_model,
            local_audio_model=local_audio_model,
            retrieval_top_k=int(retrieval.get("top_k", cls.retrieval_top_k)),
            max_context_chars=int(retrieval.get("max_context_chars", cls.max_context_chars)),
            expand_linked_files=bool(retrieval.get("expand_linked_files", True)),
            max_question_calls=int(limits.get("max_question_calls", cls.max_question_calls)),
            max_run_calls=int(limits.get("max_run_calls", cls.max_run_calls)),
            max_question_seconds=int(limits.get("max_question_seconds", cls.max_question_seconds)),
            temperature=float(generation.get("temperature", cls.temperature)),
            max_output_tokens=int(
                generation.get("max_output_tokens", cls.max_output_tokens)
            ),
            max_retry=int(generation.get("max_retry", cls.max_retry)),
            enable_thinking=bool(generation.get("enable_thinking", False)),
            csv_rows_per_chunk=int(indexing.get("csv_rows_per_chunk", cls.csv_rows_per_chunk)),
            workbook_preview_rows=int(indexing.get("workbook_preview_rows", cls.workbook_preview_rows)),
            parquet_max_cells=int(indexing.get("parquet_max_cells", cls.parquet_max_cells)),
            local_ocr=bool(indexing.get("local_ocr", True)),
            vision_ocr=bool(indexing.get("vision_ocr", False)),
            api_key_env=provider.get("api_key_env", cls.api_key_env),
            api_key_required=bool(provider.get("api_key_required", False)),
            app_name=provider.get("app_name", cls.app_name),
        )
