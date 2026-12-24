import json

import httpx
import pytest
from langchain_openai import ChatOpenAI

from backend.api.assistant_api.agents.ticket_review_agent import LLMAssessor
from backend.api.assistant_api.core.config import Settings
from backend.api.assistant_api.core.schemas import Assessment, Finding
from backend.api.assistant_api.domain.models import (
    CoverageStatus,
    RetrievedPassage,
    ReviewStatus,
    Ticket,
)
from backend.api.assistant_api.rag.models import Chunk, ChunkKind, Passage
from backend.api.assistant_api.store.documents import HeldOutDocument, content_hash
from backend.api.assistant_api.workflow.factory import build_services
from backend.api.assistant_api.workflow.service import SPEC_SOURCE
from test_rag_ingest import Setup


class FakeAssessor:
    def __init__(self, findings=(), error=None):
        self.calls = []
        self.cache_bypass = []
        self.findings = list(findings)
        self.error = error

    def assess(self, ticket, spec, *, bypass_cache=False):
        self.calls.append((ticket, spec))
        self.cache_bypass.append(bypass_cache)
        if self.error:
            raise self.error
        return Assessment(summary="Review required.", findings=self.findings)


def finding(**overrides):
    values = {
        "category": "contradiction",
        "criterion_id": "AC-1-1",
        "explanation": "The requirement contradicts the specification.",
        "question": "Which limit should apply?",
        "spec_indices": [0],
    }
    return Finding(**(values | overrides))


@pytest.fixture
def setup(tmp_path):
    prepared = Setup(tmp_path)
    assert not prepared.ingestor.run().errors
    return prepared


def run_review(setup, assessor, ticket="TX-1"):
    services = build_services(setup.settings, retriever=setup.retriever, assessor=assessor)
    return services.reviews.request_review(ticket, "alice")[0]


def test_findings_are_cited_and_trigger_clarification(setup):
    assessor = FakeAssessor([finding()])
    review = run_review(setup, assessor)
    assert review.status == ReviewStatus.AWAITING_CLARIFICATION
    assert review.report.mode == "live"
    assert len(assessor.calls) == 1
    ticket, spec = assessor.calls[0]
    assert ticket.title == "Limits" and len(ticket.acceptance_criteria) == 2
    assert spec and all(p.kind == "spec" for p in spec)
    assert all(p.section == "1.1" for p in spec)
    result = review.report.ticket_assessment.findings[0]
    assert result.question == "Which limit should apply?"
    assert result.spec_evidence[0].content_hash == review.report.citations[0].content_hash
    assert all(c.status == CoverageStatus.UNCERTAIN for c in review.report.criteria)


def test_invalid_first_assessment_is_retried(setup):
    class RetryAssessor:
        def __init__(self):
            self.calls = 0
            self.cache_bypass = []

        def assess(self, ticket, spec, *, bypass_cache=False):
            self.calls += 1
            self.cache_bypass.append(bypass_cache)
            if self.calls == 1:
                return Assessment(
                    summary="Invalid first response.",
                    findings=[finding(spec_indices=[99])],
                )
            return Assessment(summary="Valid retry.", findings=[finding()])

    assessor = RetryAssessor()
    review = run_review(setup, assessor)

    assert review.status == ReviewStatus.AWAITING_CLARIFICATION
    assert assessor.calls == 2
    assert assessor.cache_bypass == [False, True]
    assert review.report.ticket_assessment.summary == "Valid retry."
    assert any("retry was performed" in note for note in review.report.notes)


def test_llm_assessor_selects_uncached_retry_agent(monkeypatch):
    from backend.api.assistant_api.agents import ticket_review_agent

    calls = []

    class FakeAgent:
        def __init__(self, model):
            self.model = model

        def invoke(self, _):
            calls.append(self.model)
            return {"structured_response": Assessment(summary=self.model, findings=[])}

    monkeypatch.setattr(
        ticket_review_agent,
        "create_agent",
        lambda *, model, **kwargs: FakeAgent(model),
    )
    assessor = ticket_review_agent.LLMAssessor("primary", retry_model="fresh")
    ticket = Ticket(
        id="TX-1",
        title="Example",
        story="Story",
        module="test",
        priority="low",
        status="open",
        acceptance_criteria=[],
    )

    assert assessor.assess(ticket, []).summary == "primary"
    assert assessor.assess(ticket, [], bypass_cache=True).summary == "fresh"
    assert calls == ["primary", "fresh"]


def test_duplicate_spec_references_are_deduplicated(setup):
    assessor = FakeAssessor([finding(spec_indices=[0, 0])])
    review = run_review(setup, assessor)
    assert review.status == ReviewStatus.AWAITING_CLARIFICATION
    evidence = review.report.ticket_assessment.findings[0].spec_evidence
    assert len(evidence) == 1
    assert evidence[0] == assessor.calls[0][1][0]


def test_ticket_without_spec_still_reviewed_for_ambiguity(setup):
    assessor = FakeAssessor([finding(
        category="ambiguity", criterion_id="AC-2-1", spec_indices=[]
    )])
    digest = content_hash((setup.settings.sut_path / SPEC_SOURCE).read_text(encoding="utf-8"))

    class UnrelatedRetriever:
        def search(self, query, *, k=5, kind=None, filters=None):
            if kind != ChunkKind.SPEC:
                return []
            return [Passage(chunk=Chunk(
                key="unrelated", kind=ChunkKind.SPEC, source=SPEC_SOURCE,
                version="1", content_hash=digest, section="1.1",
                line=1, text="An unrelated specification passage.",
            ))]

    services = build_services(
        setup.settings, retriever=UnrelatedRetriever(), assessor=assessor
    )
    review = services.reviews.request_review("TX-2", "alice")[0]

    assert review.status == ReviewStatus.AWAITING_CLARIFICATION
    assert len(assessor.calls) == 1
    assert assessor.calls[0][1] == []
    assert all(not item.retrieved_spec for item in review.report.criteria)
    assert any("unanchored passages" in note for note in review.report.notes)
    assert review.report.ticket_assessment.findings[0].spec_evidence == []
    assert review.report.criteria[0].question


def test_unnamed_sections_reach_model_and_can_be_cited(setup):
    digest = content_hash((setup.settings.sut_path / SPEC_SOURCE).read_text(encoding="utf-8"))

    class RankedRetriever:
        def search(self, query, *, k=5, kind=None, filters=None):
            if kind != ChunkKind.SPEC:
                return []
            assert k == 5
            return [
                Passage(chunk=Chunk(
                    key=section, kind=ChunkKind.SPEC, source=SPEC_SOURCE,
                    version="1", content_hash=digest, section=section,
                    line=index + 1, text=f"Section {section}",
                ))
                for index, section in enumerate(["2", "1.1", "3", "4", "5"])
            ]

    assessor = FakeAssessor([finding(criterion_id="AC-1-1")])
    services = build_services(setup.settings, retriever=RankedRetriever(), assessor=assessor)
    review, _ = services.reviews.request_review("TX-1", "alice")

    assert review.status == ReviewStatus.AWAITING_CLARIFICATION
    assert all(
        [passage.section for passage in criterion.retrieved_spec] == ["2", "1.1", "3"]
        for criterion in review.report.criteria
    )
    assert [passage.section for passage in assessor.calls[0][1]] == ["2", "1.1", "3"]
    assert review.report.ticket_assessment.findings[0].spec_evidence[0].section == "2"
    assert review.report.citations


def test_no_findings_does_not_claim_ticket_is_complete(setup):
    review = run_review(setup, FakeAssessor())
    assert review.status == ReviewStatus.AWAITING_ASSESSMENT
    assert review.report.ticket_assessment.findings == []
    assert any("not proof" in note for note in review.report.notes)


def test_stale_spec_not_sent_and_limitation_reported(setup):
    setup.write("docs/FUNCTIONAL_SPEC.md", "# Spec\n\n## 1. Changed\n\nNew text.\n")
    assessor = FakeAssessor()
    review = run_review(setup, assessor)
    assert assessor.calls[0][1] == []
    assert any("Stale" in note for note in review.report.notes)
    assert any("comparison is incomplete" in note for note in review.report.notes)


def test_review_with_no_retrieved_spec_still_assesses_ticket(setup):
    class EmptyRetriever:
        def search(self, query, *, k=5, kind=None, filters=None):
            return []

    assessor = FakeAssessor([finding(
        category="missing_information", criterion_id=None, spec_indices=[]
    )])
    services = build_services(setup.settings, retriever=EmptyRetriever(), assessor=assessor)
    review = services.reviews.request_review("TX-1", "alice")[0]
    assert review.status == ReviewStatus.AWAITING_CLARIFICATION
    assert assessor.calls[0][1] == []
    assert any("comparison is incomplete" in note for note in review.report.notes)


@pytest.mark.parametrize("assessor", [
    FakeAssessor([finding(spec_indices=[99])]),
    FakeAssessor([finding(spec_indices=[0, 0, -1])]),
    FakeAssessor([finding(spec_indices=[])]),
    FakeAssessor([finding(criterion_id="AC-999")]),
    FakeAssessor(error=RuntimeError("secret detail")),
])
def test_invalid_or_failed_model_assessment_blocks_review(setup, assessor):
    review = run_review(setup, assessor)
    assert review.status == ReviewStatus.BLOCKED
    assert "Model assessment failed" in review.report.summary
    assert "secret detail" not in review.model_dump_json()


def test_unknown_ticket_does_not_call_model(setup):
    assessor = FakeAssessor()
    assert run_review(setup, assessor, "TX-999").status == ReviewStatus.BLOCKED
    assert not assessor.calls


def test_llm_review_requires_retrieval_and_proxy():
    with pytest.raises(ValueError, match="LLM_REVIEW_ENABLED"):
        Settings(llm_review_enabled=True)


def test_held_out_data_is_refused_before_model_call(setup, monkeypatch):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Model must not be called")

    model = ChatOpenAI(model="fake", api_key="test")
    assessor = LLMAssessor(model)
    monkeypatch.setattr(assessor._agent, "invoke", fail_if_called)
    ticket = build_services(setup.settings).tickets.get("TX-1")
    ticket.story = "REF-123"
    with pytest.raises(HeldOutDocument):
        assessor.assess(ticket, [])


def test_structured_request_contains_ticket_and_spec_but_no_test_code(setup):
    seen = []

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 1, "model": "fake",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps({
                    "summary": "Needs review.",
                    "findings": [{
                        "category": "missing_information", "criterion_id": "AC-1-1",
                        "explanation": "A condition is missing.", "question": "Which condition?",
                        "spec_indices": [],
                    }],
                })},
            }],
        })

    ticket = build_services(setup.settings).tickets.get("TX-1")
    passage = RetrievedPassage(
        kind="spec", source="spec", version="1", content_hash="hash",
        section="1.1", excerpt="Example.",
    )
    client = httpx.Client(transport=httpx.MockTransport(handle))
    model = ChatOpenAI(
        model="fake", base_url="http://local.invalid/v1", api_key="test", http_client=client
    )
    result = LLMAssessor(model).assess(ticket, [passage])
    assert result.findings[0].question == "Which condition?"
    assert seen[0]["response_format"]["type"] == "json_schema"
    assert [message["role"] for message in seen[0]["messages"]] == ["system", "user"]
    assert "Review the ticket contents carefully" in seen[0]["messages"][0]["content"]
    data = json.loads(seen[0]["messages"][1]["content"])
    assert data["ticket"]["story"] == ticket.story
    assert len(data["ticket"]["acceptance_criteria"]) == 2
    assert data["spec"][0]["section"] == "1.1"
    assert "test_five_items" not in json.dumps(data)


def test_agent_calls_keep_ticket_context_isolated(setup):
    seen = []

    def handle(request):
        body = json.loads(request.content)
        seen.append(json.loads(body["messages"][1]["content"])["ticket"]["id"])
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 1, "model": "fake",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": json.dumps({
                    "summary": "Review required.", "findings": [],
                })},
            }],
        })

    tickets = build_services(setup.settings).tickets
    client = httpx.Client(transport=httpx.MockTransport(handle))
    model = ChatOpenAI(
        model="fake", base_url="http://local.invalid/v1", api_key="test", http_client=client
    )
    assessor = LLMAssessor(model)
    assessor.assess(tickets.get("TX-1"), [])
    assessor.assess(tickets.get("TX-2"), [])
    assert seen == ["TX-1", "TX-2"]
