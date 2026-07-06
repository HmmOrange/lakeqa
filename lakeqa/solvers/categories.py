from __future__ import annotations

from dataclasses import dataclass

from ..models import Evidence, FileRecord


@dataclass(frozen=True)
class EvidenceCategories:
    all: list[Evidence]
    tables: list[FileRecord]
    sql: list[FileRecord]
    images: list[FileRecord]
    audio: list[FileRecord]


def categorize_evidences(evidences: list[Evidence]) -> EvidenceCategories:
    records = list({ev.record.path: ev.record for ev in evidences}.values())
    return EvidenceCategories(
        all=evidences,
        tables=[record for record in records if record.modality == "table"],
        sql=[record for record in records if record.abs_path.suffix.lower() == ".sql"],
        images=[record for record in records if record.modality == "image"],
        audio=[record for record in records if record.modality == "audio"],
    )
