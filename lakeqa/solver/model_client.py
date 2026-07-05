from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import re
import time
from io import BytesIO
from pathlib import Path
from typing import Any

import requests
from PIL import Image

from ..contracts import RunConfig
from .budget import BudgetLedger


class ModelError(RuntimeError):
    pass


def _json_from_text(value: str | None) -> dict[str, Any]:
    if not value:
        raise ModelError("Model returned no content; completion may have exhausted its token budget")
    value = value.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*|\s*```$", "", value, flags=re.IGNORECASE)
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", value, re.DOTALL)
        if not match:
            raise ModelError("Model did not return a JSON object")
        parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ModelError("Model JSON must be an object")
    return parsed


def _choice_content(data: dict[str, Any], modality: str) -> str:
    choices = data.get("choices") or []
    if not choices:
        raise ModelError(f"Model server returned no {modality} choices")
    return choices[0].get("message", {}).get("content", "")


def _required_fields_from_truncated_json(
    value: str | None, schema: dict[str, Any]
) -> dict[str, Any] | None:
    """Recover complete required values when a model appends text past a valid prefix."""
    if not value:
        return None
    decoder = json.JSONDecoder()
    properties = schema.get("properties", {})
    result: dict[str, Any] = {}
    for name in schema.get("required", []):
        match = re.search(rf'"{re.escape(name)}"\s*:\s*', value)
        if not match:
            return None
        try:
            item, _ = decoder.raw_decode(value[match.end() :])
        except json.JSONDecodeError:
            return None
        expected = properties.get(name, {})
        expected_type = expected.get("type")
        if expected_type == "string" and not isinstance(item, str):
            return None
        if expected_type == "number" and (not isinstance(item, (int, float)) or isinstance(item, bool)):
            return None
        if expected_type == "boolean" and not isinstance(item, bool):
            return None
        if "enum" in expected and item not in expected["enum"]:
            return None
        result[name] = item
    return result


class OpenAICompatibleClient:
    def __init__(self, config: RunConfig, cache_dir: Path, ledger: BudgetLedger):
        self.config = config
        self.cache_dir = cache_dir / "model-server"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger
        self.api_key = os.environ.get(config.api_key_env, "")

    @property
    def available(self) -> bool:
        has_model = any(
            (
                self.config.text_model and self.config.text_base_url,
                self.config.vision_model and self.config.vision_base_url,
                self.config.embedding_model and self.config.embedding_base_url,
                self.config.audio_model and self.config.audio_base_url,
            )
        )
        return bool(has_model) and (
            not self.config.api_key_required or bool(self.api_key)
        )

    def _headers(self, api_key: str = "") -> dict[str, str]:
        selected_key = api_key or self.api_key
        if self.config.api_key_required and not selected_key:
            raise ModelError(f"Environment variable {self.config.api_key_env} is not set")
        headers = {
            "Content-Type": "application/json",
            "X-Title": self.config.app_name,
        }
        if selected_key:
            headers["Authorization"] = f"Bearer {selected_key}"
        return headers

    def _cached_post(
        self,
        endpoint: str,
        payload: dict[str, Any],
        operation: str,
        model: str,
        base_url: str,
        timeout: int = 300,
        api_key: str = "",
    ) -> tuple[dict[str, Any], bool]:
        cache_payload = {"base_url": base_url, "endpoint": endpoint, "payload": payload}
        key = hashlib.sha256(
            json.dumps(cache_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            return json.loads(cache_path.read_text(encoding="utf-8")), True
        self.ledger.before_call()
        for attempt in range(4):
            response = requests.post(
                f"{base_url.rstrip('/')}/{endpoint.lstrip('/')}",
                headers=self._headers(api_key),
                json=payload,
                timeout=timeout,
            )
            if response.status_code not in {429, 502, 503, 504} or attempt == 3:
                break
            time.sleep(2**attempt)
        if not response.ok:
            raise ModelError(f"Model server {response.status_code}: {response.text[:1000]}")
        data = response.json()
        cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        self.ledger.record(operation, model, data.get("usage", {}))
        return data, False

    def text_json(
        self,
        system: str,
        user: str,
        schema_name: str,
        schema: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        model = self.config.text_model
        if not model:
            raise ModelError("models.text is blank in config.yaml")
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_output_tokens,
            "reasoning_effort": "low",
            "chat_template_kwargs": {"enable_thinking": self.config.enable_thinking},
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        try:
            data, cached = self._cached_post(
                "chat/completions", payload, "text", model, self.config.text_base_url
            )
        except ModelError as first_error:
            fallback = dict(payload)
            fallback["response_format"] = {"type": "json_object"}
            fallback["messages"] = [
                fallback["messages"][0],
                {"role": "user", "content": user + "\nReturn valid JSON only."},
            ]
            try:
                data, cached = self._cached_post(
                    "chat/completions",
                    fallback,
                    "text_json_fallback",
                    model,
                    self.config.text_base_url,
                )
            except ModelError:
                raise first_error
        choices = data.get("choices") or []
        if not choices:
            raise ModelError("Model server returned no text choices")
        content = choices[0].get("message", {}).get("content", "")
        for token_limit in (
            max(2048, self.config.max_output_tokens * 2),
            max(4096, self.config.max_output_tokens * 4),
            max(8192, self.config.max_output_tokens * 8),
        ):
            if content:
                break
            retry_messages = list(payload["messages"])
            retry_messages[-1] = {
                **retry_messages[-1],
                "content": (
                    retry_messages[-1]["content"]
                    + "\nYou cannot open files or call tools. Use only the supplied context and return "
                    "the required JSON object now."
                ),
            }
            retry = {**payload, "messages": retry_messages, "max_tokens": token_limit}
            data, cached = self._cached_post(
                "chat/completions",
                retry,
                "text_empty_retry",
                model,
                self.config.text_base_url,
            )
            choices = data.get("choices") or []
            if not choices:
                raise ModelError("Model server returned no text choices")
            content = choices[0].get("message", {}).get("content", "")
        first_parse_error: Exception | None = None
        try:
            return _json_from_text(content), cached
        except (ModelError, json.JSONDecodeError) as exc:
            first_parse_error = exc

        assert first_parse_error is not None
        last_error: Exception = first_parse_error
        for attempt in range(1, self.config.max_retry + 1):
            retry_messages = list(payload["messages"])
            retry_messages[-1] = {
                **retry_messages[-1],
                "content": (
                    retry_messages[-1]["content"]
                    + f"\nJSON RETRY {attempt}: Return one compact object with every required field. "
                    "Do not include analysis, markdown, or prose."
                ),
            }
            retry = {
                **payload,
                "messages": retry_messages,
                "max_tokens": max(2048, self.config.max_output_tokens * 2),
                "response_format": {"type": "json_object"},
            }
            data, retry_cached = self._cached_post(
                "chat/completions",
                retry,
                "text_parse_retry",
                model,
                self.config.text_base_url,
            )
            retry_content = _choice_content(data, "text")
            try:
                return _json_from_text(retry_content), retry_cached
            except (ModelError, json.JSONDecodeError) as exc:
                last_error = exc
        raise ModelError(
            f"Model did not return valid JSON after {self.config.max_retry} retries: {last_error}"
        ) from last_error

    @staticmethod
    def _data_url(path: Path) -> str:
        with Image.open(path) as image:
            image.load()
            if max(image.size) > 1200:
                image.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
            if image.mode not in {"RGB", "L"}:
                image = image.convert("RGB")
            output = BytesIO()
            image.save(output, format="PNG", optimize=True)
        encoded = base64.b64encode(output.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"

    def vision_json(
        self,
        image_path: Path,
        prompt: str,
        schema_name: str,
        schema: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        model = self.config.vision_model
        if not model:
            raise ModelError("models.vision is blank in config.yaml")
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt + "\nReturn JSON only."},
                        {"type": "image_url", "image_url": {"url": self._data_url(image_path)}},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 512,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            },
        }
        first_error: ModelError | None = None
        try:
            data, cached = self._cached_post(
                "chat/completions",
                payload,
                "vision",
                model,
                self.config.vision_base_url,
                timeout=600,
            )
            content = _choice_content(data, "vision")
            try:
                return _json_from_text(content), cached
            except ModelError:
                recovered = _required_fields_from_truncated_json(content, schema)
                if recovered is not None:
                    return recovered, cached
                raise
        except ModelError as exc:
            first_error = exc

        if schema_name == "visual_match":
            format_instruction = (
                'Reply with exactly one compact JSON object like '
                '{"matches":"yes","finding":"short observation","confidence":0.9}. '
                'The matches value must be "yes" or "no".'
            )
        else:
            format_instruction = (
                'Reply with exactly one compact JSON object like '
                '{"answer":"short answer","finding":"short observation","confidence":0.9}.'
            )
        last_error: ModelError = first_error
        for attempt in range(1, self.config.max_retry + 1):
            fallback = {
                **payload,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"{prompt}\nJSON RETRY {attempt}: {format_instruction}",
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": self._data_url(image_path)},
                            },
                        ],
                    }
                ],
                "max_tokens": 192,
                "response_format": {"type": "json_object"},
            }
            try:
                data, cached = self._cached_post(
                    "chat/completions",
                    fallback,
                    "vision_compact_retry",
                    model,
                    self.config.vision_base_url,
                    timeout=600,
                )
                content = _choice_content(data, "vision")
                try:
                    return _json_from_text(content), cached
                except ModelError as exc:
                    recovered = _required_fields_from_truncated_json(content, schema)
                    if recovered is not None:
                        return recovered, cached
                    last_error = exc
            except ModelError as exc:
                last_error = exc
        raise ModelError(
            f"Vision model did not return valid JSON after {self.config.max_retry} retries: "
            f"{last_error}"
        ) from last_error

    def transcribe(self, audio_path: Path) -> tuple[str, bool]:
        model = self.config.audio_model
        if not model:
            return self._transcribe_local(audio_path)
        encoded = base64.b64encode(audio_path.read_bytes()).decode("ascii")
        payload = {
            "model": model,
            "input_audio": {"data": encoded, "format": audio_path.suffix.lstrip(".").casefold()},
        }
        data, cached = self._cached_post(
            "audio/transcriptions",
            payload,
            "audio",
            model,
            self.config.audio_base_url,
            timeout=1200,
            api_key=self.config.audio_api_key,
        )
        text = data.get("text", "")
        if not isinstance(text, str) or not text.strip():
            raise ModelError("Audio transcription returned no text")
        return text.strip(), cached

    def _transcribe_local(self, audio_path: Path) -> tuple[str, bool]:
        model_name = self.config.local_audio_model
        if not model_name:
            raise ModelError("No remote or local audio model is configured")
        digest = hashlib.sha256(audio_path.read_bytes()).hexdigest()
        key = hashlib.sha256(f"local-whisper\0{model_name}\0{digest}".encode()).hexdigest()
        cache_path = self.cache_dir / f"{key}.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            return str(data["text"]), True
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ModelError(
                "Local audio fallback requires `pip install faster-whisper`"
            ) from exc
        model_cache = self.cache_dir.parent / "whisper-models"
        model_cache.mkdir(parents=True, exist_ok=True)
        whisper = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            download_root=str(model_cache),
        )
        segments, _ = whisper.transcribe(str(audio_path), beam_size=5, vad_filter=True)
        text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
        if not text:
            raise ModelError("Local Whisper transcription returned no text")
        cache_path.write_text(
            json.dumps({"model": model_name, "text": text}, ensure_ascii=False),
            encoding="utf-8",
        )
        return text, False

    def embeddings(self, texts: list[str]) -> tuple[list[list[float]], bool]:
        model = self.config.embedding_model
        if not model:
            raise ModelError("models.embedding is blank in config.yaml")
        payload = {"model": model, "input": texts}
        data, cached = self._cached_post(
            "embeddings",
            payload,
            "embedding",
            model,
            self.config.embedding_base_url,
            api_key=self.config.embedding_api_key,
        )
        ordered = sorted(data.get("data", []), key=lambda item: item.get("index", 0))
        return [item["embedding"] for item in ordered], cached
