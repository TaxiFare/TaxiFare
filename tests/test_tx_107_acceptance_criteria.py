# aigen: tests generated from ticket acceptance criteria
# source PR: https://github.com/TaxiFare/TaxiFare/pull/22 at faa68f5e74a6
# ticket: TX-107 report: 837a9b5b2917

import pytest
from services.pipeline.flow import ingest


# aigen: criterion AC-107-1
def test_ingest_invalid_month_raises():
    """Ingest should fail when month is outside 1-12 before any download occurs."""
    with pytest.raises(Exception):
        ingest(year=2023, month=0, limit=200)


def test_ingest_limit_below_100_raises():
    """Ingest should fail when limit is below 100 before any download occurs."""
    with pytest.raises(Exception):
        ingest(year=2023, month=5, limit=50)
