"""Domain models for catalogue tickets and their reviews."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, StrictBool, field_validator, model_validator


class AcceptanceCriterion(BaseModel):
    id: str
    text: str


class Ticket(BaseModel):
    id: str
    title: str
    story: str
    module: str
    priority: str
    status: str
    acceptance_criteria: list[AcceptanceCriterion]
    spec_sections: list[str] = Field(default_factory=list)


class ReviewStatus(StrEnum):
    REQUESTED = "requested"
    ANALYZING = "analyzing"
    AWAITING_ASSESSMENT = "awaiting_assessment"
    AWAITING_CLARIFICATION = "awaiting_clarification"
    AWAITING_CASE_APPROVAL = "awaiting_case_approval"
    IMPLEMENTING = "implementing"
    RUNNING_TESTS = "running_tests"
    AWAITING_CODE_REVIEW = "awaiting_code_review"
    COMPLETED = "completed"
    REJECTED = "rejected"
    BLOCKED = "blocked"


S = ReviewStatus
ALLOWED_TRANSITIONS: dict[ReviewStatus, frozenset[ReviewStatus]] = {
    S.REQUESTED: frozenset({S.ANALYZING, S.BLOCKED}),
    S.ANALYZING: frozenset(
        {
            S.AWAITING_ASSESSMENT,
            S.AWAITING_CLARIFICATION,
            S.AWAITING_CASE_APPROVAL,
            S.COMPLETED,
            S.BLOCKED,
        }
    ),
    S.AWAITING_ASSESSMENT: frozenset(
        {
            S.AWAITING_CASE_APPROVAL,
            S.AWAITING_CLARIFICATION,
            S.COMPLETED,
            S.BLOCKED,
        }
    ),
    S.AWAITING_CLARIFICATION: frozenset(
        {S.AWAITING_CASE_APPROVAL, S.BLOCKED}
    ),
    S.AWAITING_CASE_APPROVAL: frozenset({S.IMPLEMENTING, S.REJECTED}),
    S.IMPLEMENTING: frozenset({S.AWAITING_CLARIFICATION, S.RUNNING_TESTS}),
    S.RUNNING_TESTS: frozenset({S.AWAITING_CODE_REVIEW}),
    S.AWAITING_CODE_REVIEW: frozenset({S.COMPLETED}),
    S.BLOCKED: frozenset({S.ANALYZING}),
    S.COMPLETED: frozenset(),
    S.REJECTED: frozenset(),
}


class InvalidTransition(Exception):
    pass


def check_transition(current: ReviewStatus, new: ReviewStatus) -> None:
    if new not in ALLOWED_TRANSITIONS[current]:
        raise InvalidTransition(f"{current} -> {new} is not allowed")


class CoverageStatus(StrEnum):
    FULLY_COVERED = "fully_covered"
    PARTIALLY_COVERED = "partially_covered"
    MISSING = "missing"
    UNCERTAIN = "uncertain"


class RetrievedPassage(BaseModel):
    """A retrieved passage. A candidate to inspect, not evidence."""

    kind: str
    chunk_id: str | None = None
    source: str
    version: str
    content_hash: str
    sha: str | None = None
    section: str | None = None
    symbol: str | None = None
    line: int | None = None
    end_line: int | None = None
    heading: str = ""
    excerpt: str
    truncated: bool = False
    score: float | None = None


class CriterionResult(BaseModel):
    criterion_id: str
    text: str
    status: CoverageStatus
    rationale: str
    next_action: str
    question: str | None = None
    retrieved_spec: list[RetrievedPassage] = Field(default_factory=list)
    candidate_tests: list[RetrievedPassage] = Field(default_factory=list)


class TicketFinding(BaseModel):
    category: str
    criterion_id: str | None = None
    explanation: str
    question: str
    spec_indices: list[int] | None = None
    spec_evidence: list[RetrievedPassage] = Field(default_factory=list)


class FindingEvidence(BaseModel):
    spec_index: int
    passage: RetrievedPassage


class TicketAssessment(BaseModel):
    summary: str
    findings: list[TicketFinding] = Field(default_factory=list)


class SpecCitation(BaseModel):
    document_id: str
    revision: int
    content_hash: str
    section: str
    heading: str
    line: int
    reason: str
    text: str


class ExistingTest(BaseModel):
    name: str
    line: int


class ExistingTestFile(BaseModel):
    path: str
    content_hash: str
    tests: list[ExistingTest]


class InspectedScope(BaseModel):
    sut_revision: str | None = None
    test_files: list[ExistingTestFile] = Field(default_factory=list)


class Report(BaseModel):
    version: int = 1
    mode: Literal["simulated", "live"] = "simulated"
    ticket_id: str
    issue_number: int | None = None
    title: str | None = None
    summary: str
    criteria: list[CriterionResult] = Field(default_factory=list)
    ticket_assessment: TicketAssessment | None = None
    citations: list[SpecCitation] = Field(default_factory=list)
    scope: InspectedScope = Field(default_factory=InspectedScope)
    notes: list[str] = Field(default_factory=list)

    @field_validator("mode", mode="before")
    @classmethod
    def normalize_legacy_mode(cls, value: object) -> object:
        return "live" if value == "llm" else value


class ReviewEvent(BaseModel):
    from_status: ReviewStatus | None
    to_status: ReviewStatus
    reason: str
    at: str


class Review(BaseModel):
    id: str
    ticket_id: str
    issue_number: int | None
    status: ReviewStatus
    requested_by: str
    created_at: str
    updated_at: str
    report: Report | None = None
    events: list[ReviewEvent] = Field(default_factory=list)


class CitationTarget(BaseModel):
    target_type: Literal["citation", "evidence"]
    citation_index: int = Field(ge=0, strict=True)
    finding_index: int | None = Field(default=None, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_finding_index(self):
        if (self.target_type == "evidence") != (self.finding_index is not None):
            raise ValueError("finding_index is required only for evidence.")
        return self


class CitationFeedbackRequest(CitationTarget):
    helpful: StrictBool
    expected: SpecCitation | TicketFinding

    @model_validator(mode="after")
    def validate_expected(self):
        if self.target_type == "citation" and not isinstance(self.expected, SpecCitation):
            raise ValueError("A citation target requires the displayed citation.")
        if self.target_type == "evidence" and not isinstance(self.expected, TicketFinding):
            raise ValueError("An evidence target requires the displayed finding.")
        return self


class CitationFeedbackSummary(CitationTarget):
    helpful_count: int
    not_helpful_count: int
    my_vote: bool | None
