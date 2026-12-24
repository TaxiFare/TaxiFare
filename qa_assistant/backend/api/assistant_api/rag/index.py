"""Search indexes: an in-memory one for tests and evaluation, and Meilisearch.

Both keep every version of a chunk and flag the old ones instead of deleting
them, so that a report that cited an old revision can still be explained.
Searches return only current, not deleted chunks.
"""

import json
import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Protocol

from meilisearch.errors import MeilisearchApiError

from backend.api.assistant_api.rag.models import Chunk, ChunkKind, Passage

# Only these fields are searched. The spec references of a story are not among them.
SEARCHABLE = ("heading", "text", "symbol", "ticket_id", "criterion_id")
FILTERABLE = ("kind", "source", "version", "ticket_id", "criterion_id", "current", "deleted")
FILTER_KEYS = frozenset(FILTERABLE) - {"current", "deleted"}


class IndexingError(Exception):
    pass


class SearchIndex(Protocol):
    def prepare(self) -> None: ...

    def upsert(self, chunks: Sequence[Chunk]) -> None: ...

    def retire(self, source: str, keep_version: str) -> int:
        """Flag the other versions of a source as not current."""
        ...

    def mark_deleted(self, source: str) -> int: ...

    def sources(self, kinds: Iterable[ChunkKind]) -> set[str]:
        """Sources that still have chunks that are not deleted."""
        ...

    def search(
        self,
        query: str,
        *,
        k: int,
        kinds: Sequence[ChunkKind] = (),
        filters: Mapping[str, str] | None = None,
    ) -> list[Passage]: ...

    def count(self) -> int: ...


def check_filters(filters: Mapping[str, str] | None) -> dict[str, str]:
    filters = dict(filters or {})
    unknown = set(filters) - FILTER_KEYS
    if unknown:
        raise ValueError(f"Unsupported filter: {', '.join(sorted(unknown))}")
    return filters


STOP_WORDS = frozenset(
    "a an the of to in on is are be and or for with by as at it its that this which".split()
)
MAX_QUERY_TERMS = 20


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def query_terms(query: str) -> list[str]:
    """Distinct search terms in order of appearance, without filler words."""
    seen: dict[str, None] = {}
    for token in tokens(query):
        if token not in STOP_WORDS:
            seen.setdefault(token)
    return list(seen)[:MAX_QUERY_TERMS]


def idf(total: int, containing: int) -> float:
    return math.log(1 + (total - containing + 0.5) / (containing + 0.5))


class MemoryIndex:
    """BM25 over the searchable fields. Deterministic; needs no service."""

    def __init__(self) -> None:
        self._chunks: dict[str, Chunk] = {}

    def prepare(self) -> None:
        return None

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            self._chunks[chunk.id] = chunk.model_copy()

    def _flag(self, source: str, keep_version: str | None, **changes) -> int:
        changed = 0
        for key, chunk in self._chunks.items():
            if chunk.source != source:
                continue
            if keep_version is not None and chunk.version == keep_version:
                continue
            if any(getattr(chunk, name) != value for name, value in changes.items()):
                self._chunks[key] = chunk.model_copy(update=changes)
                changed += 1
        return changed

    def retire(self, source: str, keep_version: str) -> int:
        return self._flag(source, keep_version, current=False)

    def mark_deleted(self, source: str) -> int:
        return self._flag(source, None, deleted=True)

    def sources(self, kinds: Iterable[ChunkKind]) -> set[str]:
        wanted = set(kinds)
        return {
            chunk.source
            for chunk in self._chunks.values()
            if chunk.kind in wanted and not chunk.deleted
        }

    def count(self) -> int:
        return len(self._chunks)

    def get(self, chunk_id: str) -> Chunk | None:
        return self._chunks.get(chunk_id)

    def current_spec_chunks(self) -> list[Chunk]:
        return [
            chunk for chunk in self._chunks.values()
            if chunk.kind == ChunkKind.SPEC and chunk.current and not chunk.deleted
        ]

    def search(
        self,
        query: str,
        *,
        k: int,
        kinds: Sequence[ChunkKind] = (),
        filters: Mapping[str, str] | None = None,
    ) -> list[Passage]:
        filters = check_filters(filters)
        candidates = [
            chunk
            for chunk in self._chunks.values()
            if chunk.current
            and not chunk.deleted
            and (not kinds or chunk.kind in kinds)
            and all(str(getattr(chunk, name)) == value for name, value in filters.items())
        ]
        terms = set(query_terms(query))
        if not candidates or not terms or k <= 0:
            return []
        documents = {
            chunk.key: Counter(
                token for name in SEARCHABLE for token in tokens(str(getattr(chunk, name) or ""))
            )
            for chunk in candidates
        }
        average = sum(sum(c.values()) for c in documents.values()) / len(documents) or 1
        scored = []
        for chunk in candidates:
            counts = documents[chunk.key]
            length = sum(counts.values())
            score = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if not frequency:
                    continue
                containing = sum(1 for other in documents.values() if term in other)
                weight = idf(len(documents), containing)
                score += weight * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length / average))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: (-item[0], item[1].key))
        return [Passage(chunk=chunk, score=round(score, 6)) for score, chunk in scored[:k]]


def quote(value: str) -> str:
    return json.dumps(value)


class MeilisearchIndex:
    """Lexical search in Meilisearch. Embeddings are not written or used yet."""

    BATCH = 100
    PAGE = 1000
    POOL = 100  # hits read per term

    def __init__(self, client, uid: str, timeout_ms: int = 60_000) -> None:
        self._client = client
        self._uid = uid
        self._timeout_ms = timeout_ms
        self._embedders: list[str] = []

    @property
    def _index(self):
        return self._client.index(self._uid)

    def _wait(self, task) -> None:
        result = self._client.wait_for_task(task.task_uid, timeout_in_ms=self._timeout_ms)
        if result.status != "succeeded":
            raise IndexingError(f"Index task {task.task_uid} {result.status}")

    def prepare(self) -> None:
        """Create the index if needed and apply the search settings (idempotent)."""
        try:
            self._client.get_index(self._uid)
        except Exception:
            self._wait(self._client.create_index(self._uid, {"primaryKey": "id"}))
        self._wait(
            self._index.update_settings(
                {
                    "searchableAttributes": list(SEARCHABLE),
                    "filterableAttributes": list(FILTERABLE),
                    # Exact words only, like the in-memory index: an identifier or a
                    # status code must not match a near miss.
                    "typoTolerance": {"enabled": False},
                    "prefixSearch": "disabled",
                }
            )
        )
        # An index created with embedders of source "userProvided" rejects documents
        # that carry no vector. Search here is lexical, so each document opts out
        # of every such embedder explicitly.
        configured = self._index.get_embedders()
        self._embedders = sorted(
            name
            for name, embedder in (dict(configured.embedders) if configured else {}).items()
            if getattr(embedder, "source", None) == "userProvided"
        )

    def upsert(self, chunks: Sequence[Chunk]) -> None:
        opt_out = {name: None for name in self._embedders}
        documents = [
            {**chunk.document(), **({"_vectors": opt_out} if opt_out else {})}
            for chunk in chunks
        ]
        for start in range(0, len(documents), self.BATCH):
            self._wait(self._index.add_documents(documents[start : start + self.BATCH]))

    def _ids(self, expression: str) -> list[str]:
        found: list[str] = []
        while True:
            page = self._index.get_documents(
                {"filter": expression, "fields": ["id"], "limit": self.PAGE, "offset": len(found)}
            )
            found += [item.id for item in page.results]
            if len(page.results) < self.PAGE:
                return found

    def _flag(self, ids: list[str], **changes) -> None:
        for start in range(0, len(ids), self.BATCH):
            self._wait(
                self._index.update_documents(
                    [{"id": item, **changes} for item in ids[start : start + self.BATCH]]
                )
            )

    def retire(self, source: str, keep_version: str) -> int:
        expression = (
            f"source = {quote(source)} AND version != {quote(keep_version)} AND current = true"
        )
        ids = self._ids(expression)
        self._flag(ids, current=False)
        return len(ids)

    def mark_deleted(self, source: str) -> int:
        ids = self._ids(f"source = {quote(source)} AND deleted = false")
        self._flag(ids, deleted=True)
        return len(ids)

    def sources(self, kinds: Iterable[ChunkKind]) -> set[str]:
        names = " OR ".join(f"kind = {quote(kind.value)}" for kind in kinds)
        found: set[str] = set()
        offset = 0
        while names:
            page = self._index.get_documents(
                {
                    "filter": f"({names}) AND deleted = false",
                    "fields": ["source"],
                    "limit": self.PAGE,
                    "offset": offset,
                }
            )
            found |= {item.source for item in page.results}
            if len(page.results) < self.PAGE:
                break
            offset += self.PAGE
        return found

    def count(self) -> int:
        return self._index.get_stats().number_of_documents

    def get(self, chunk_id: str) -> Chunk | None:
        try:
            document = self._index.get_document(chunk_id)
        except MeilisearchApiError as exc:
            if exc.code == "document_not_found":
                return None
            raise
        return Chunk.model_validate(dict(document))

    def current_spec_chunks(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        while True:
            page = self._index.get_documents({
                "filter": 'kind = "spec" AND current = true AND deleted = false',
                "limit": self.PAGE,
                "offset": len(chunks),
            })
            chunks.extend(Chunk.model_validate(dict(item)) for item in page.results)
            if len(page.results) < self.PAGE:
                return chunks

    def search(
        self,
        query: str,
        *,
        k: int,
        kinds: Sequence[ChunkKind] = (),
        filters: Mapping[str, str] | None = None,
    ) -> list[Passage]:
        """Match any term, weighting rare terms higher (one search per term).

        Meilisearch requires the words of a query to match, or drops them in a
        fixed order, so one word that is absent from the index would hide every
        result of a sentence-length criterion. Searching each term on its own
        and adding the weights of the terms a chunk contains avoids that.
        """
        filters = check_filters(filters)
        terms = query_terms(query)
        if not terms or k <= 0:
            return []
        conditions = ["current = true", "deleted = false"]
        if kinds:
            conditions.append(
                "(" + " OR ".join(f"kind = {quote(item.value)}" for item in kinds) + ")"
            )
        conditions += [f"{name} = {quote(value)}" for name, value in filters.items()]
        expression = " AND ".join(conditions)
        base = {"indexUid": self._uid, "filter": expression, "matchingStrategy": "all"}
        responses = self._client.multi_search(
            [{**base, "q": "", "limit": 0}]
            + [{**base, "q": term, "limit": self.POOL} for term in terms]
        )["results"]
        total = responses[0]["estimatedTotalHits"]
        scores: dict[str, float] = {}
        chunks: dict[str, Chunk] = {}
        for response in responses[1:]:
            hits = response["hits"]
            if not hits:
                continue
            weight = idf(total, response["estimatedTotalHits"])
            for hit in hits:
                key = hit["key"]
                scores[key] = scores.get(key, 0.0) + weight
                if key not in chunks:
                    chunks[key] = Chunk.model_validate({n: v for n, v in hit.items() if n != "id"})
        ranked = sorted(scores, key=lambda key: (-scores[key], key))[:k]
        return [Passage(chunk=chunks[key], score=round(scores[key], 6)) for key in ranked]
