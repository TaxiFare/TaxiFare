"""Chunks, passages and the retriever contract shared by ingestion and evaluation."""

import hashlib
from collections.abc import Iterable, Mapping
from enum import StrEnum
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, Field


class ChunkKind(StrEnum):
    SPEC = "spec"  # one numbered section of the functional specification
    STORY = "story"  # one ticket with its acceptance criteria
    CRITERION = "criterion"  # one acceptance criterion, verbatim
    TEST = "test"  # one test function of the system under test
    FIXTURE = "fixture"  # one pytest fixture
    HELPER = "helper"  # other functions and classes of the test files


class Chunk(BaseModel):
    """One retrievable unit with the metadata a citation needs."""

    key: str
    kind: ChunkKind
    source: str
    # Revision number for stored documents, short content hash for files.
    version: str
    revision: int | None = None
    content_hash: str
    sha: str | None = None
    heading: str = ""
    section: str | None = None
    symbol: str | None = None
    line: int | None = None
    end_line: int | None = None
    text: str
    ticket_id: str | None = None
    criterion_id: str | None = None
    module: str | None = None
    priority: str | None = None
    # Stored for display only. It is not searchable: a retrieval evaluation that
    # could rank on the references named by a story would measure nothing.
    spec_sections: list[str] = Field(default_factory=list)
    fixtures: list[str] = Field(default_factory=list)
    current: bool = True
    deleted: bool = False

    @property
    def id(self) -> str:
        # Meilisearch ids allow only letters, digits, "-" and "_".
        return f"{self.kind.value}-{hashlib.sha256(self.key.encode()).hexdigest()[:24]}"

    def document(self) -> dict:
        return {**self.model_dump(mode="json"), "id": self.id}


class Passage(BaseModel):
    chunk: Chunk
    score: float | None = None


class Retriever(Protocol):
    def search(
        self,
        query: str,
        *,
        k: int = 5,
        kind: ChunkKind | Iterable[ChunkKind] | None = None,
        filters: Mapping[str, str] | None = None,
    ) -> list[Passage]: ...


@runtime_checkable
class LexicalFallbackRetriever(Protocol):
    def search_lexical(
        self,
        query: str,
        *,
        k: int = 5,
        kind: ChunkKind | Iterable[ChunkKind] | None = None,
        filters: Mapping[str, str] | None = None,
    ) -> list[Passage]: ...


def as_kinds(kind: ChunkKind | Iterable[ChunkKind] | None) -> tuple[ChunkKind, ...]:
    if kind is None:
        return ()
    return (kind,) if isinstance(kind, ChunkKind) else tuple(kind)
