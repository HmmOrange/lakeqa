from __future__ import annotations

import json
import math
import re
from pathlib import PurePosixPath
from typing import Iterable

from ..contracts import Candidate
from ..indexing.catalog import Catalog
from ..indexing.text import repair_mojibake
from .groups import explicit_group


def _tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[^\W_]+", repair_mojibake(value).casefold(), re.UNICODE)
        if len(token) >= 2
    }


QUERY_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in", "is",
    "it", "of", "on", "or", "that", "the", "to", "what", "which", "with",
    "bao", "các", "có", "của", "dạng", "dưới", "gì", "kèm", "là", "lượng", "nào",
    "nhiều", "nhất", "số", "theo", "trả", "trong", "và", "về", "viết", "yêu", "cầu",
}


def _query_tokens(value: str) -> set[str]:
    return _tokens(value) - QUERY_STOPWORDS


def _chunks(value: str, size: int = 900, overlap: int = 180) -> list[str]:
    compact = re.sub(r"[ \t]+", " ", value).strip()
    chunks: list[str] = []
    for paragraph in re.split(r"\n\s*\n", compact):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) <= size:
            chunks.append(paragraph)
            continue
        start = 0
        while start < len(paragraph):
            end = min(start + size, len(paragraph))
            if end < len(paragraph):
                boundary = paragraph.rfind(". ", start, end)
                if boundary > start + size // 2:
                    end = boundary + 1
            chunks.append(paragraph[start:end].strip())
            if end == len(paragraph):
                break
            start = max(start + 1, end - overlap)
    return chunks


class Retriever:
    def __init__(self, catalog: Catalog):
        self.catalog = catalog

    def retrieve(
        self,
        question: str,
        top_k: int = 8,
        vector_hits: list[tuple[str, float]] | None = None,
    ) -> list[Candidate]:
        question_tokens = _tokens(question)
        scores: dict[str, float] = {}
        best_units: dict[str, dict] = {}
        folded = repair_mojibake(question).casefold().replace("\\", "/")

        for item in self.catalog.list_files():
            path = item["path"]
            path_folded = path.casefold()
            basename = PurePosixPath(path).name.casefold()
            path_tokens = _tokens(path.replace("/", " ").replace("-", " "))
            score = len(question_tokens & path_tokens) * 1.5
            if basename and basename in folded:
                score += 1000
            if path_folded in folded:
                score += 1200
            parent = str(PurePosixPath(path).parent).casefold()
            if parent not in {"", "."} and parent in folded:
                score += 8
            metadata_text = json.dumps(item["metadata"], ensure_ascii=False, default=str)
            score += len(question_tokens & _tokens(metadata_text)) * 0.35
            if score > 0:
                scores[path] = score

        fts_seen: set[str] = set()
        for hit in self.catalog.search_units(question, limit=max(50, top_k * 8)):
            rank = float(hit.get("rank", 0.0) or 0.0)
            lexical = 5.0 + max(0.0, min(8.0, -rank))
            path = hit["path"]
            if lexical > scores.get(path, 0.0):
                best_units[path] = hit
            if path not in fts_seen:
                scores[path] = scores.get(path, 0.0) + lexical
                fts_seen.add(path)

        group = explicit_group(question, self.catalog)
        if group:
            _, members = group
            for path in members:
                scores[path] = scores.get(path, 0.0) + 20

        for path, similarity in vector_hits or []:
            scores[path] = scores.get(path, 0.0) + max(0.0, similarity) * 25

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        candidates: list[Candidate] = []
        for path, score in ranked:
            file_record = self.catalog.get_file(path) or {}
            unit = best_units.get(path, {})
            candidates.append(
                Candidate(
                    path=path,
                    score=score,
                    locator=unit.get("locator", ""),
                    kind=unit.get("kind", file_record.get("modality", "file")),
                    content=unit.get("content", "")[:8000],
                    metadata=file_record,
                )
            )
        return candidates

    def collection_for(self, question: str) -> tuple[str, list[str]] | None:
        return explicit_group(question, self.catalog)

    def planner_catalog(self, max_files: int = 500) -> str:
        files = self.catalog.list_files()[:max_files]
        groups = self.catalog.groups()
        lines = ["FILES:"]
        for item in files:
            meta = item["metadata"]
            summary = ""
            if item["modality"] == "table":
                sheet_names = [sheet.get("name", "") for sheet in meta.get("sheets", [])]
                summary = (
                    f" sheets={sheet_names or meta.get('sheet_count', '')} "
                    f"columns={meta.get('columns', '')}"
                )
            elif item["modality"] == "document":
                summary = f" pages={meta.get('pages', '')} title={meta.get('title', '')}"
            lines.append(f"- {item['path']} [{item['modality']}/{item['status']}]{summary}")
        if groups:
            lines.append("GROUPS:")
            for key, members in groups.items():
                lines.append(f"- {key}: {len(members)} files")
        return "\n".join(lines)

    def context(self, candidates: Iterable[Candidate], max_chars: int) -> str:
        blocks: list[str] = []
        used = 0
        for candidate in candidates:
            units = self.catalog.get_units(candidate.path, limit=50)
            text = "\n".join(
                f"[{unit['locator']}] {unit['content']}" for unit in units if unit["content"]
            )
            block = f"SOURCE: {candidate.path}\n{text}"
            if used + len(block) > max_chars:
                block = block[: max(0, max_chars - used)]
            if block:
                blocks.append(block)
                used += len(block)
            if used >= max_chars:
                break
        return "\n\n".join(blocks)

    def focused_context(
        self,
        question: str,
        candidates: Iterable[Candidate],
        max_chars: int,
        per_file: int = 12,
    ) -> str:
        candidates = list(candidates)
        question_tokens = _query_tokens(question)
        snippets: list[tuple[str, str, str, set[str], float]] = []
        for candidate in candidates:
            units = self.catalog.get_units(candidate.path, limit=1000)
            content_units = [unit for unit in units if unit["kind"] != "retrieval_summary"]
            for unit in content_units or units:
                for snippet in _chunks(unit["content"]):
                    snippet_tokens = _tokens(snippet)
                    overlap = len(question_tokens & snippet_tokens)
                    if not overlap:
                        continue
                    snippets.append(
                        (candidate.path, unit["locator"], snippet, snippet_tokens, candidate.score)
                    )

        if not snippets:
            return self.context(candidates, max_chars)

        document_frequency = {
            token: sum(token in snippet_tokens for _, _, _, snippet_tokens, _ in snippets)
            for token in question_tokens
        }
        ranked: list[tuple[float, str, str, str]] = []
        for path, locator, snippet, snippet_tokens, candidate_score in snippets:
            matched = question_tokens & snippet_tokens
            relevance = sum(
                math.log((len(snippets) + 1) / (document_frequency[token] + 1)) + 1
                for token in matched
            )
            density = len(matched) / max(1, len(snippet_tokens))
            quality = 0.1 if any(len(token) > 50 for token in snippet_tokens) else 1.0
            ranked.append(
                ((relevance + density) * quality + candidate_score * 0.001, path, locator, snippet)
            )

        selected: list[tuple[float, str, str, str]] = []
        per_path: dict[str, int] = {}
        ranked.sort(key=lambda row: (-row[0], row[1], row[2]))
        minimum_score = ranked[0][0] * 0.25
        for item in ranked:
            if item[0] < minimum_score:
                break
            path = item[1]
            if per_path.get(path, 0) >= per_file:
                continue
            selected.append(item)
            per_path[path] = per_path.get(path, 0) + 1

        blocks: list[str] = []
        used = 0
        for _, path, locator, snippet in selected:
            block = f"SOURCE: {path}\n[{locator}] {snippet}"
            remaining = max_chars - used
            if remaining <= 0:
                break
            block = block[:remaining]
            blocks.append(block)
            used += len(block)
        return "\n\n".join(blocks)
