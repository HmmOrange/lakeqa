from __future__ import annotations

from typing import Any

from ..indexing.audio import AudioClient
from ..model_client import ModelClient, audio_part
from ..models import FileRecord
from ..text import compact_answer, is_abstention


def solve_audio(question: str, audio: list[FileRecord], config: dict[str, Any]) -> str | None:
    if not audio:
        return None
    answer = _answer_from_audio(question, audio, config)
    if answer:
        return answer
    return _answer_from_transcripts(question, audio, config)


def _answer_from_audio(question: str, audio: list[FileRecord], config: dict[str, Any]) -> str | None:
    client = ModelClient(config, "audio")
    if not client.available:
        return None
    records = audio[: int(config.get("solvers", {}).get("max_audio_files", 8))]
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Answer the question using only the attached audio files. "
                "Return only the answer. If the audio is insufficient, answer exactly: Not enough data to answer.\n\n"
                f"Question: {question}"
            ),
        }
    ]
    for record in records:
        content.append({"type": "text", "text": f"File: {record.path}"})
        content.append(audio_part(record.abs_path))
    reply = client.chat([{"role": "user", "content": content}], timeout=180)
    return compact_answer(reply) if not is_abstention(reply) else None


def _answer_from_transcripts(question: str, audio: list[FileRecord], config: dict[str, Any]) -> str | None:
    client = AudioClient(config)
    if not client.available:
        return None
    transcripts: list[str] = []
    for record in audio[: int(config.get("solvers", {}).get("max_audio_files", 8))]:
        text = client.transcribe(record.abs_path)
        if text:
            transcripts.append(f"SOURCE: {record.path}\n{text}")
    if not transcripts:
        return None
    text_client = ModelClient(config, "text")
    if not text_client.available:
        return compact_answer("\n\n".join(transcripts))
    reply = text_client.chat(
        [
            {
                "role": "system",
                "content": (
                    "Answer the question using only the audio transcripts. Return only the answer. "
                    "If the transcripts are insufficient, answer exactly: Not enough data to answer."
                ),
            },
            {
                "role": "user",
                "content": f"Question:\n{question}\n\nAudio transcripts:\n" + "\n\n".join(transcripts),
            },
        ],
        timeout=90,
    )
    return compact_answer(reply) if not is_abstention(reply) else None
