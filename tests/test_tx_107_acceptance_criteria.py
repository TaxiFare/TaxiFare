# aigen: tests generated from approved test cases
# source PR: https://github.com/TaxiFare/TaxiFare/pull/22 at faa68f5e74a6

import pytest
import services.pipeline.flow as flow
import requests


# aigen
# ticket: TX-107 criterion: AC-107-1 case: TC-01 report: 837a9b5b2917
def test_ingest_invalid_month(monkeypatch):
    # Ensure that a ValueError is raised before any download is attempted
    called = False
    def fake_get(*args, **kwargs):
        nonlocal called
        called = True
        raise RuntimeError("Should not be called")
    monkeypatch.setattr(requests, "get", fake_get)
    with pytest.raises(ValueError, match="Invalid month or row limit"):
        flow.ingest(2024, 13, 100)
    assert not called, "requests.get should not be called for invalid month"


def test_ingest_invalid_limit(monkeypatch):
    # Ensure that a ValueError is raised before any download is attempted
    called = False
    def fake_get(*args, **kwargs):
        nonlocal called
        called = True
        raise RuntimeError("Should not be called")
    monkeypatch.setattr(requests, "get", fake_get)
    with pytest.raises(ValueError, match="Invalid month or row limit"):
        flow.ingest(2024, 5, 50)
    assert not called, "requests.get should not be called for invalid limit"
