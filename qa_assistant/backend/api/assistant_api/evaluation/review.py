"""Compare a ticket review using actual retrieved context and the whole spec."""

import argparse
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_openai import ChatOpenAI

from backend.api.assistant_api.agents.ticket_review_agent import LLMAssessor
from backend.api.assistant_api.core.config import Settings
from backend.api.assistant_api.core.schemas import Assessment
from backend.api.assistant_api.domain.models import RetrievedPassage, ReviewStatus, Ticket
from backend.api.assistant_api.store.documents import content_hash
from backend.api.assistant_api.workflow.assessment import Assessor, apply_assessment
from backend.api.assistant_api.workflow.factory import build_reader, build_services
from backend.api.assistant_api.workflow.service import SPEC_SOURCE


class ContextCapture:
    def __init__(self) -> None:
        self.spec: list[RetrievedPassage] | None = None

    def assess(
        self,
        ticket: Ticket,
        spec: list[RetrievedPassage],
        *,
        bypass_cache: bool = False,
    ) -> Assessment:
        self.spec = spec
        return Assessment(summary="Context captured for evaluation.", findings=[])


def compare(
    ticket: Ticket,
    retrieved: list[RetrievedPassage],
    whole_spec: list[RetrievedPassage],
    assessor: Assessor,
) -> dict:
    results = {}
    for mode, passages in (("retrieved", retrieved), ("whole_spec", whole_spec)):
        start = time.monotonic()
        with get_usage_metadata_callback() as usage:
            assessment = assessor.assess(ticket, passages)
        elapsed = time.monotonic() - start
        try:
            apply_assessment(assessment, ticket, passages)
        except ValueError as exc:
            validation_error = str(exc)
        else:
            validation_error = None
        results[mode] = {
            "sections": [p.section for p in passages],
            "truncated": [p.truncated for p in passages],
            "context_chars": sum(len(p.excerpt) for p in passages),
            "elapsed_seconds": round(elapsed, 2),
            "usage": usage.usage_metadata,
            "validation_error": validation_error,
            "assessment": assessment.model_dump(),
        }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticket", default="TX-101")
    parser.add_argument("--model", default="qwen3-14b-mlx")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    if not settings.rag_enabled:
        parser.error("RAG_ENABLED=true and a configured live Meilisearch index are required")
    capture = ContextCapture()
    with TemporaryDirectory(prefix="qa-review-evaluation-") as directory:
        isolated = settings.model_copy(update={"database_path": Path(directory) / "workflow.sqlite3"})
        services = build_services(isolated, assessor=capture)
        ticket = services.tickets.get(args.ticket)
        if ticket is None:
            parser.error(f"ticket not found: {args.ticket}")
        review, _ = services.reviews.request_review(args.ticket, "evaluation")
        if review.status == ReviewStatus.BLOCKED or capture.spec is None:
            raise RuntimeError(f"Unable to capture review context: {review.report.summary}")
        if any("Retrieval is unavailable" in note for note in review.report.notes):
            raise RuntimeError("Retrieval is unavailable; cannot compare contexts")

        text = build_reader(settings).read_text(settings.sut_path / SPEC_SOURCE)
        whole = [RetrievedPassage(
            kind="spec",
            source=SPEC_SOURCE,
            version="full-spec",
            content_hash=content_hash(text),
            excerpt=text,
        )]
        model = ChatOpenAI(
            model=args.model, base_url=args.base_url, api_key="not-needed",
            temperature=0, timeout=args.timeout, max_retries=0,
        )
        results = compare(ticket, capture.spec, whole, LLMAssessor(model))
        print(json.dumps({
            "ticket": ticket.id,
            "model": args.model,
            "note": "Exploratory results require human assessment; whole spec is one passage.",
            "workflow_notes": review.report.notes,
            "results": results,
        }, ensure_ascii=True, indent=2))
        return int(any(result["validation_error"] for result in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
