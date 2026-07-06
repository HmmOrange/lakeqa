from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import requests


class AudioClient:
    def __init__(self, config: dict[str, Any]) -> None:
        models = config.get("models", {})
        self.settings = models.get("audio", {}) if isinstance(models, dict) else {}
        self.last_error = ""

    @property
    def available(self) -> bool:
        return bool(self.settings.get("base_url") and (self.settings.get("id") or self.settings.get("model")))

    def transcribe(self, path: Path, timeout: int = 180) -> str | None:
        self.last_error = ""
        if not self.available:
            self.last_error = "audio model is not configured"
            return None
        base_url = str(self.settings["base_url"]).rstrip("/")
        headers = {}
        if self.settings.get("api_key"):
            headers["Authorization"] = f"Bearer {self.settings['api_key']}"
        data = {"model": self.settings.get("id") or self.settings.get("model")}
        try:
            if "openrouter.ai" in base_url:
                response = requests.post(
                    f"{base_url}/audio/transcriptions",
                    headers={**headers, "Content-Type": "application/json"},
                    json={
                        "model": data["model"],
                        "input_audio": {
                            "data": base64.b64encode(path.read_bytes()).decode("ascii"),
                            "format": path.suffix.lower().lstrip(".") or "wav",
                        },
                    },
                    timeout=timeout,
                )
                response.raise_for_status()
                payload = response.json()
                text = payload.get("text") if isinstance(payload, dict) else None
                if not isinstance(text, str) or not text.strip():
                    self.last_error = "transcription response did not include text"
                return text.strip() if isinstance(text, str) and text.strip() else None
            with path.open("rb") as handle:
                response = requests.post(
                    f"{base_url}/audio/transcriptions",
                    headers=headers,
                    data=data,
                    files={"file": (path.name, handle)},
                    timeout=timeout,
                )
            response.raise_for_status()
            payload = response.json()
            text = payload.get("text") if isinstance(payload, dict) else None
            if not isinstance(text, str) or not text.strip():
                self.last_error = "transcription response did not include text"
            return text.strip() if isinstance(text, str) and text.strip() else None
        except Exception as exc:
            response = getattr(exc, "response", None)
            if response is not None:
                self.last_error = f"{response.status_code}: {response.text[:300]}"
            else:
                self.last_error = str(exc)
            return None


def transcribe_audio(path: Path, config: dict[str, Any]) -> tuple[str, str]:
    client = AudioClient(config)
    if not client.available:
        return "", "audio model is not configured"
    text = client.transcribe(path) or ""
    return text, client.last_error
