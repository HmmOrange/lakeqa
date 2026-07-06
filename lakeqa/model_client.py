from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import requests


class ModelClient:
    def __init__(self, config: dict[str, Any], role: str) -> None:
        models = config.get("models", {})
        self.settings = models.get(role, {}) if isinstance(models, dict) else {}
        self.temperature = config.get("generation", {}).get("temperature", 0.0)
        self.max_tokens = config.get("generation", {}).get("max_output_tokens", 1024)

    @property
    def available(self) -> bool:
        return bool(self.settings.get("base_url") and (self.settings.get("id") or self.settings.get("model")))

    def chat(self, messages: list[dict[str, Any]], timeout: int = 90) -> str | None:
        if not self.available:
            return None
        base_url = str(self.settings["base_url"]).rstrip("/")
        headers = {"Content-Type": "application/json"}
        if self.settings.get("api_key"):
            headers["Authorization"] = f"Bearer {self.settings['api_key']}"
        payload = {
            "model": self.settings.get("id") or self.settings.get("model"),
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        try:
            response = requests.post(
                f"{base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            return data["choices"][0]["message"]["content"].strip()
        except Exception:
            return None


def image_part(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/{mime};base64,{encoded}"}}


def audio_part(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower().lstrip(".") or "wav"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return {"type": "input_audio", "input_audio": {"data": encoded, "format": suffix}}
