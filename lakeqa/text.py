from __future__ import annotations

import re
import unicodedata


def repair_mojibake(value: str) -> str:
    try:
        repaired = value.encode("latin1").decode("utf-8")
    except UnicodeError:
        return value
    # Prefer the repaired form only when it clearly reduced replacement-looking noise.
    bad = value.count("Ã") + value.count("Â") + value.count("�")
    good_bad = repaired.count("Ã") + repaired.count("Â") + repaired.count("�")
    return repaired if good_bad < bad else value


def normalize_text(value: str) -> str:
    value = repair_mojibake(value)
    value = unicodedata.normalize("NFKC", value).casefold()
    return re.sub(r"\s+", " ", value).strip()


def tokens(value: str) -> list[str]:
    value = normalize_text(value)
    return re.findall(r"[^\W_]+", value, flags=re.UNICODE)


def compact_answer(value: str) -> str:
    value = repair_mojibake(str(value)).strip()
    value = re.sub(r"\s+", " ", value)
    return value if value else "Not enough data to answer."


def is_abstention(value: str | None) -> bool:
    if not value or not value.strip():
        return True
    text = normalize_text(value).replace("’", "'").replace("‘", "'").strip(" .!?:;\"'")
    if text == "not enough data to answer":
        return True
    patterns = (
        r"^(?:i (?:could not|couldn't|cannot|can't|was unable to) (?:find|determine|answer)).*",
        r"^(?:the )?(?:provided )?(?:data|context|document|file|image|audio|transcript) "
        r"(?:does not|doesn't|did not|didn't) (?:mention|provide|contain|include).*",
        r"^(?:no|insufficient) (?:relevant )?(?:data|information|evidence)(?: is| was)? (?:available|provided|found).*",
        r"^(?:unable|impossible) to (?:answer|determine).*",
    )
    return any(re.fullmatch(pattern, text) for pattern in patterns)
