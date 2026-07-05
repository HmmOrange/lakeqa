from __future__ import annotations

from collections.abc import Callable

from .catalog import Catalog


def ensure_file_embeddings(
    catalog: Catalog,
    model: str,
    embed: Callable[[list[str]], tuple[list[list[float]], bool]],
    batch_size: int = 8,
) -> dict[str, int]:
    pending = catalog.embedding_documents(model)
    embedded = 0
    cache_hits = 0
    for index in range(0, len(pending), batch_size):
        batch = pending[index : index + batch_size]
        vectors, cached = embed([item["text"] for item in batch])
        catalog.save_embeddings(model, batch, vectors)
        embedded += len(batch)
        cache_hits += int(cached)
    return {"embedded_files": embedded, "embedding_cache_hits": cache_hits}
