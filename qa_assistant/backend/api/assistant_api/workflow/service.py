"""The review workflow: ticket retrieval and optional model-assisted assessment."""

import logging
import uuid
from collections.abc import Callable
from pathlib import Path

from backend.adapters.catalog.tickets import CatalogueError, CatalogueTicketSource
from backend.api.assistant_api.core.sources import SourceError, SourceReader
from backend.api.assistant_api.domain.models import (
    CoverageStatus,
    CriterionResult,
    InspectedScope,
    Report,
    RetrievedPassage,
    Review,
    ReviewStatus,
    SpecCitation,
    Ticket,
    TicketAssessment,
)
from backend.api.assistant_api.rag.hybrid import TEIError
from backend.api.assistant_api.rag.models import (
    ChunkKind,
    LexicalFallbackRetriever,
    Passage,
    Retriever,
)
from backend.api.assistant_api.store.documents import (
    DocumentError,
    DocumentStore,
    utc_now,
)
from backend.api.assistant_api.store.reviews import ReviewStore
from backend.api.assistant_api.workflow.ambiguity import clarification_question
from backend.api.assistant_api.workflow.assessment import Assessor, apply_assessment
from backend.api.assistant_api.workflow.inventory import collect_tests
from backend.api.assistant_api.workflow.spec import split_sections

logger = logging.getLogger("qa_assistant.workflow")

SPEC_SOURCE = "docs/FUNCTIONAL_SPEC.md"
EXCERPT_CHARS = 800
RETRIEVAL_NOTE = (
    "Retrieved passages are found using the criterion wording. They are "
    "candidates to inspect, not evidence that a criterion is covered."
)


class Blocked(Exception):
    pass


class ReviewService:
    def __init__(
        self,
        *,
        tickets: CatalogueTicketSource,
        reviews: ReviewStore,
        documents: DocumentStore,
        reader: SourceReader,
        sut_path: Path,
        sut_revision: str | None = None,
        clock: Callable[[], str] = utc_now,
        new_id: Callable[[], str] = lambda: uuid.uuid4().hex,
        on_finished: Callable[[ReviewStatus], None] = lambda status: None,
        retriever: Retriever | None = None,
        assessor: Assessor | None = None,
    ):
        self._retriever = retriever
        self._assessor = assessor
        self._tickets = tickets
        self._reviews = reviews
        self._documents = documents
        self._reader = reader
        self._sut_path = sut_path
        self._sut_revision = sut_revision
        self._clock = clock
        self._new_id = new_id
        self._on_finished = on_finished

    def request_review(
        self,
        ticket_id: str,
        requested_by: str,
        issue_number: int | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[Review, bool]:
        """Run early processing once per idempotency key.
        A review interrupted before reaching a resting state is resumed when the
        same request is sent again.
        """
        review, created = self._reviews.create(
            self._new_id(),
            ticket_id,
            issue_number,
            requested_by,
            idempotency_key,
            self._clock(),
        )
        if review.status not in (ReviewStatus.REQUESTED, ReviewStatus.ANALYZING):
            return review, created
        if review.status == ReviewStatus.REQUESTED:
            self._reviews.transition(
                review.id,
                ReviewStatus.REQUESTED,
                ReviewStatus.ANALYZING,
                "Early processing started",
                self._clock(),
            )

        try:
            status, reason, report = self._process(ticket_id, issue_number)
        except Blocked as exc:
            status, reason = ReviewStatus.BLOCKED, str(exc)
            report = self._blocked_report(ticket_id, issue_number, reason)
        except Exception:
            logger.exception("review_failed review_id=%s", review.id)
            status = ReviewStatus.BLOCKED
            reason = "Early processing failed; see the service log."
            report = self._blocked_report(ticket_id, issue_number, reason)

        if self._reviews.transition(
            review.id, ReviewStatus.ANALYZING, status, reason, self._clock(), report
        ):
            self._on_finished(status)
        return self._reviews.get(review.id), created

    def _process(
        self, ticket_id: str, issue_number: int | None
    ) -> tuple[ReviewStatus, str, Report]:
        try:
            ticket = self._tickets.get(ticket_id)
        except CatalogueError as exc:
            raise Blocked(f"The ticket catalogue cannot be read: {exc}") from exc
        if ticket is None:
            raise Blocked(
                f"Ticket {ticket_id} is not in the ticket catalogue. Check the identifier, "
                "or add the ticket with its acceptance criteria, then request a new review. "
                "No tests are proposed."
            )

        citations, notes, spec_hash = self._cite_specification(ticket)
        try:
            test_files, test_notes = collect_tests(self._reader, self._sut_path)
        except SourceError as exc:
            raise Blocked(f"The existing tests cannot be read: {exc}") from exc
        notes += test_notes
        if self._sut_revision is None:
            notes.append(
                "The commit of the inspected checkout is not configured; "
                "files are identified by their content hash only."
            )

        criteria = [
            self._criterion_result(item.id, item.text)
            for item in ticket.acceptance_criteria
        ]
        criteria = self._retrieve(ticket, criteria, notes)
        assessment = None
        if self._assessor is not None:
            assessment = self._assess(ticket, criteria, spec_hash, notes)
        questions = sum(1 for item in criteria if item.question)
        findings = len(assessment.findings) if assessment else 0
        count = sum(len(file.tests) for file in test_files)
        if questions or findings:
            status = ReviewStatus.AWAITING_CLARIFICATION
            summary = (
                f"{questions} criteria flagged by rules; {findings} model findings. "
                "Review the clarification questions before designing tests."
            )
        else:
            status = ReviewStatus.AWAITING_ASSESSMENT
            if assessment:
                summary = "Ticket review is a model-generated draft and requires human review."
            else:
                summary = (
                    f"{len(criteria)} criteria retrieved and {count} existing tests listed. "
                    "Coverage has not been assessed yet."
                )
        report = Report(
            mode="live" if assessment else "simulated",
            ticket_id=ticket.id,
            issue_number=issue_number,
            title=ticket.title,
            summary=summary,
            criteria=criteria,
            ticket_assessment=assessment,
            citations=citations,
            scope=InspectedScope(
                sut_revision=self._sut_revision, test_files=test_files
            ),
            notes=notes,
        )
        return status, summary, report

    def _assess(
        self,
        ticket: Ticket,
        criteria: list[CriterionResult],
        spec_hash: str,
        notes: list[str],
    ) -> TicketAssessment:
        assert self._assessor is not None
        spec: list[RetrievedPassage] = []
        seen: set[tuple[str | None, int | None]] = set()
        stale = False
        for item in criteria:
            for passage in item.retrieved_spec:
                if passage.source != SPEC_SOURCE or passage.content_hash != spec_hash:
                    stale = True
                    continue
                key = (passage.section, passage.line)
                if key not in seen:
                    seen.add(key)
                    spec.append(passage)
        if stale:
            notes.append("Stale specification passages were excluded; re-run ingestion.")
        if not spec and ticket.spec_sections:
            notes.append("No current specification passages were retrieved; comparison is incomplete.")
        try:
            assessment = apply_assessment(self._assessor.assess(ticket, spec), ticket, spec)
        except Exception as first_exc:
            logger.warning(
                "review_assessment_failed attempt=1 error_type=%s",
                type(first_exc).__name__,
            )
            notes.append("The first model assessment attempt failed; a retry was performed.")
            try:
                assessment = apply_assessment(
                    self._assessor.assess(ticket, spec, bypass_cache=True),
                    ticket,
                    spec,
                )
            except Exception as retry_exc:
                logger.warning(
                    "review_assessment_failed attempt=2 error_type=%s",
                    type(retry_exc).__name__,
                )
                raise Blocked("Model assessment failed; see the service log.") from retry_exc
        notes.append(
            "Model ticket review is a draft based on limited context, not proof of correctness; "
            "human review is required."
        )
        return assessment

    def _retrieve(
        self, ticket: Ticket, criteria: list[CriterionResult], notes: list[str]
    ) -> list[CriterionResult]:
        """Attach candidate passages. A retrieval failure never blocks the review."""
        skip_spec = not ticket.spec_sections
        if skip_spec:
            notes.append(
                "The ticket names no specification sections; specification retrieval "
                "was skipped to avoid passing unanchored passages to assessment."
            )
        if self._retriever is None:
            return criteria
        try:
            enriched = self._retrieve_candidates(criteria, skip_spec=skip_spec)
        except TEIError as exc:
            logger.warning(
                "hybrid_retrieval_failed_falling_back error_type=%s",
                type(exc).__name__,
            )
            try:
                enriched = self._retrieve_candidates(
                    criteria, skip_spec=skip_spec, lexical_only=True
                )
            except Exception as fallback_exc:
                logger.warning(
                    "lexical_retrieval_fallback_failed error_type=%s",
                    type(fallback_exc).__name__,
                )
                notes.append(
                    "Hybrid retrieval failed and lexical fallback is unavailable; "
                    "no passages were attached."
                )
                return criteria
            notes.append("Hybrid retrieval failed; lexical-only results were used.")
            notes.append(RETRIEVAL_NOTE)
            return enriched
        except Exception as exc:
            logger.warning("retrieval_failed error_type=%s", type(exc).__name__)
            notes.append("Retrieval is unavailable; no passages were attached.")
            return criteria
        notes.append(RETRIEVAL_NOTE)
        return enriched

    def _retrieve_candidates(
        self,
        criteria: list[CriterionResult],
        *,
        skip_spec: bool = False,
        lexical_only: bool = False,
    ) -> list[CriterionResult]:
        enriched = []
        for item in criteria:
            retrieved_spec = (
                []
                if skip_spec
                else self._search(
                    item.text, ChunkKind.SPEC, k=5, lexical_only=lexical_only
                )[:3]
            )
            enriched.append(
                item.model_copy(
                    update={
                        "retrieved_spec": retrieved_spec,
                        "candidate_tests": self._search(item.text, ChunkKind.TEST),
                    }
                )
            )
        return enriched

    def _search(
        self, query: str, kind: ChunkKind, k: int = 3, *, lexical_only: bool = False
    ) -> list[RetrievedPassage]:
        assert self._retriever is not None
        if lexical_only:
            if not isinstance(self._retriever, LexicalFallbackRetriever):
                raise RuntimeError("The configured retriever has no lexical fallback.")
            passages = self._retriever.search_lexical(query, k=k, kind=kind)
        else:
            passages = self._retriever.search(query, k=k, kind=kind)
        return [
            self._passage(passage)
            for passage in passages
        ]

    @staticmethod
    def _passage(passage: Passage) -> RetrievedPassage:
        chunk = passage.chunk
        return RetrievedPassage(
            kind=chunk.kind.value,
            chunk_id=chunk.id,
            source=chunk.source,
            version=chunk.version,
            content_hash=chunk.content_hash,
            sha=chunk.sha,
            section=chunk.section,
            symbol=chunk.symbol,
            line=chunk.line,
            end_line=chunk.end_line,
            heading=chunk.heading,
            excerpt=chunk.text[:EXCERPT_CHARS],
            truncated=len(chunk.text) > EXCERPT_CHARS,
            score=passage.score,
        )

    def _cite_specification(
        self, ticket: Ticket
    ) -> tuple[list[SpecCitation], list[str], str]:
        try:
            text = self._reader.read_text(self._sut_path / SPEC_SOURCE)
            document, revision = self._documents.sync(
                source=SPEC_SOURCE,
                title="TaxiFare functional specification",
                content=text,
            )
        except (SourceError, DocumentError) as exc:
            raise Blocked(f"The specification is not available: {exc}") from exc

        if not ticket.spec_sections:
            return [], ["The ticket names no specification section."], revision.content_hash
        sections = split_sections(revision.content)
        citations, notes = [], []
        for number in ticket.spec_sections:
            section = sections.get(number)
            if section is None:
                notes.append(f"Specification section {number} was not found.")
                continue
            citations.append(
                SpecCitation(
                    document_id=document.id,
                    revision=revision.number,
                    content_hash=revision.content_hash,
                    section=number,
                    heading=section.heading,
                    line=section.line,
                    reason=f"Named by ticket {ticket.id} in the ticket catalogue.",
                    text=section.text,
                )
            )
        return citations, notes, revision.content_hash

    @staticmethod
    def _criterion_result(criterion_id: str, text: str) -> CriterionResult:
        question = clarification_question(text)
        if question:
            return CriterionResult(
                criterion_id=criterion_id,
                text=text,
                status=CoverageStatus.UNCERTAIN,
                rationale="No expected result can be derived from this wording.",
                next_action="Answer the question; no value will be assumed.",
                question=question,
            )
        return CriterionResult(
            criterion_id=criterion_id,
            text=text,
            status=CoverageStatus.UNCERTAIN,
            rationale="Existing tests are listed but their assertions are not analysed yet.",
            next_action="Compare the test assertions with the cited specification.",
        )

    @staticmethod
    def _blocked_report(
        ticket_id: str, issue_number: int | None, reason: str
    ) -> Report:
        return Report(ticket_id=ticket_id, issue_number=issue_number, summary=reason)
