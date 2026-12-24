from backend.api.assistant_api.core.schemas import Assessment, Finding
from backend.api.assistant_api.domain.models import AcceptanceCriterion, RetrievedPassage, Ticket
from backend.api.assistant_api.evaluation.review import compare


def test_comparison_reports_invalid_citations_and_keeps_both_outputs():
    ticket = Ticket(
        id="TX-1", title="Example", story="Story", module="test", priority="low",
        status="open", acceptance_criteria=[AcceptanceCriterion(id="AC-1-1", text="Fast")],
    )
    retrieved = [RetrievedPassage(
        kind="spec", source="spec", version="1", content_hash="h",
        section="1", excerpt="Short", truncated=True,
    )]
    whole = [RetrievedPassage(
        kind="spec", source="spec", version="1", content_hash="h", excerpt="Longer context",
    )]

    class Assessor:
        def assess(self, ticket, spec, *, bypass_cache=False):
            return Assessment(
                summary="Review",
                findings=[Finding(
                    category="ambiguity", criterion_id="AC-1-1", explanation="Unclear",
                    question="How fast?", spec_indices=[1 if spec[0].truncated else 0],
                )],
            )

    results = compare(ticket, retrieved, whole, Assessor())

    assert results["retrieved"]["validation_error"] == "Model returned invalid specification references"
    assert results["retrieved"]["truncated"] == [True]
    assert results["retrieved"]["context_chars"] == 5
    assert results["whole_spec"]["validation_error"] is None
    assert results["whole_spec"]["assessment"]["findings"][0]["question"] == "How fast?"
    assert results["whole_spec"]["context_chars"] == len("Longer context")
