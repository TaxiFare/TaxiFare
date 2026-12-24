"""Model-assisted review of ticket requirements before test design."""

from typing import Protocol

from backend.api.assistant_api.core.schemas import Assessment
from backend.api.assistant_api.domain.models import (
    RetrievedPassage,
    Ticket,
    TicketAssessment,
    TicketFinding,
)


class Assessor(Protocol):
    def assess(
        self,
        ticket: Ticket,
        spec: list[RetrievedPassage],
        *,
        bypass_cache: bool = False,
    ) -> Assessment: ...


def apply_assessment(
    assessment: Assessment, ticket: Ticket, spec: list[RetrievedPassage]
) -> TicketAssessment:
    criterion_ids = {criterion.id for criterion in ticket.acceptance_criteria}
    findings = []
    for finding in assessment.findings:
        if finding.criterion_id is not None and finding.criterion_id not in criterion_ids:
            raise ValueError("Model returned an unknown criterion")
        indices = list(dict.fromkeys(finding.spec_indices))
        if any(i < 0 or i >= len(spec) for i in indices):
            raise ValueError("Model returned invalid specification references")
        if finding.category == "contradiction" and not indices:
            raise ValueError("Model returned a contradiction without specification evidence")
        findings.append(TicketFinding(
            category=finding.category,
            criterion_id=finding.criterion_id,
            explanation=finding.explanation,
            question=finding.question,
            spec_indices=indices,
            spec_evidence=[spec[i] for i in indices],
        ))
    return TicketAssessment(summary=assessment.summary, findings=findings)
