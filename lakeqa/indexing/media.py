from __future__ import annotations

import hashlib
import base64
import json
import re
import shutil
import subprocess
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

from ..contracts import RunConfig
from .types import ExtractionResult, IndexUnit


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".aac", ".flac", ".ogg"}


def _average_hash(image: Image.Image) -> str:
    sample = image.convert("L").resize((8, 8))
    pixels = list(sample.getdata())
    average = sum(pixels) / len(pixels)
    bits = "".join("1" if value >= average else "0" for value in pixels)
    return f"{int(bits, 2):016x}"


def _local_ocr(path: Path) -> tuple[str, str, float | None]:
    executable = shutil.which("tesseract")
    if executable is None:
        return "", "unavailable", None
    completed = subprocess.run(
        [executable, str(path), "stdout", "--psm", "6", "tsv"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    if completed.returncode != 0:
        return "", f"failed:{completed.returncode}", None
    lines = completed.stdout.splitlines()
    words: list[str] = []
    confidences: list[float] = []
    for line in lines[1:]:
        columns = line.split("\t", 11)
        if len(columns) < 12 or not columns[11].strip():
            continue
        words.append(columns[11].strip())
        try:
            confidence = float(columns[10])
            if confidence >= 0:
                confidences.append(confidence)
        except ValueError:
            pass
    average = sum(confidences) / len(confidences) if confidences else None
    return " ".join(words), "ok", average


def _remote_ocr_image(image: Image.Image, config: RunConfig) -> tuple[str, str]:
    if max(image.size) > 1800:
        image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    if image.mode not in {"RGB", "L"}:
        image = image.convert("RGB")
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    payload = {
        "model": config.vision_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Transcribe all visible text in this image verbatim. Preserve names, "
                            "numbers, and the original language. Return JSON only."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}"},
                    },
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": 4096,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "image_ocr",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {"text": {"type": "string"}},
                    "required": ["text"],
                    "additionalProperties": False,
                },
            },
        },
    }
    try:
        response = requests.post(
            f"{config.vision_base_url.rstrip('/')}/chat/completions",
            json=payload,
            timeout=600,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r'\{.*"text"\s*:\s*".*".*\}', content, re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                except json.JSONDecodeError:
                    text = content
                else:
                    text = parsed.get("text", "")
            else:
                # OCR-focused servers commonly ignore response_format and return
                # the transcription directly. It is still searchable content.
                text = content
        else:
            text = parsed.get("text", "") if isinstance(parsed, dict) else ""
        return (str(text).strip(), "ok") if text else ("", "empty")
    except (KeyError, IndexError, TypeError, ValueError, requests.RequestException) as exc:
        return "", f"failed:{type(exc).__name__}"


def _remote_ocr(path: Path, config: RunConfig) -> tuple[str, str]:
    if not config.vision_ocr:
        return "", "disabled"
    if not config.vision_model or not config.vision_base_url:
        return "", "unavailable"
    with Image.open(path) as source:
        source.load()
        if source.height > source.width * 2:
            tile_height = source.width
            images = [
                source.crop((0, top, source.width, min(top + tile_height, source.height)))
                for top in range(0, source.height, tile_height)
            ]
        else:
            images = [source.copy()]
    texts: list[str] = []
    for image in images:
        text, status = _remote_ocr_image(image, config)
        if status != "ok":
            return "", status
        texts.append(text)
    return "\n".join(texts), "ok"


def extract_image(path: Path, config: RunConfig) -> ExtractionResult:
    with Image.open(path) as image:
        metadata = {
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
            "format": image.format,
            "frames": getattr(image, "n_frames", 1),
            "perceptual_hash": _average_hash(image),
        }
    ocr_text, ocr_status, ocr_confidence = (
        _local_ocr(path) if config.local_ocr else ("", "disabled", None)
    )
    ocr_engine = "tesseract"
    if not ocr_text and config.vision_ocr:
        ocr_text, ocr_status = _remote_ocr(path, config)
        ocr_engine = config.vision_model
    metadata["ocr_status"] = ocr_status
    metadata["ocr_confidence"] = ocr_confidence
    metadata["ocr_engine"] = ocr_engine if ocr_text else ""
    units = [IndexUnit("image", "image_metadata", path.name, metadata)]
    if ocr_text:
        units.append(IndexUnit("image:ocr", "ocr", ocr_text, {"engine": ocr_engine}))
    return ExtractionResult(metadata=metadata, units=units)


def extract_audio(path: Path) -> ExtractionResult:
    ffprobe = shutil.which("ffprobe")
    metadata: dict[str, object] = {"transcribed": False}
    if ffprobe:
        completed = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration,format_name,bit_rate",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
        if completed.returncode == 0:
            try:
                metadata.update(json.loads(completed.stdout).get("format", {}))
            except json.JSONDecodeError:
                metadata["probe_error"] = "invalid ffprobe JSON"
        else:
            metadata["probe_error"] = completed.stderr[-500:]
    else:
        metadata["probe_status"] = "ffprobe unavailable"
    return ExtractionResult(
        status="metadata_only",
        metadata=metadata,
        units=[IndexUnit("audio", "audio_metadata", path.name, metadata)],
    )


def media_cache_key(path: Path, model: str, prompt_version: str) -> str:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashlib.sha256(f"{digest}\0{model}\0{prompt_version}".encode()).hexdigest()
