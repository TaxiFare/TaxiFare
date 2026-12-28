import pandas as pd
import pytest
from sqlalchemy import create_engine

from services.pipeline import flow


class FakeResponse:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        return iter([b"parquet"])


class FakeBatch:
    def to_pandas(self):
        return pd.DataFrame({"placeholder": [1]})


class FakeParquetFile:
    def __init__(self, path):
        self.path = path

    def iter_batches(self, batch_size):
        yield FakeBatch()


@pytest.mark.parametrize(("month", "limit"), [(13, 100), (1, 99)])
def test_invalid_ingest_arguments_fail_before_download(monkeypatch, month, limit):
    def unexpected_download(*args, **kwargs):
        pytest.fail("invalid ingest arguments must fail before download")

    monkeypatch.setattr(flow.requests, "get", unexpected_download)

    with pytest.raises(ValueError, match="Invalid month or row limit"):
        flow.ingest.fn(2024, month, limit)


def test_repeated_ingest_does_not_duplicate_valid_or_quarantined_rows(monkeypatch, tmp_path):
    database_url = f"sqlite:///{tmp_path / 'ingestion.sqlite'}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setattr(flow.requests, "get", lambda *args, **kwargs: FakeResponse())
    monkeypatch.setattr(flow.pq, "ParquetFile", FakeParquetFile)

    valid = pd.DataFrame({feature: [1] * 100 for feature in flow.FEATURES})
    valid["total_fare"] = [10.0] * 100
    quarantined = valid.iloc[:1].copy()
    quarantined["reason"] = "fare_amount: invalid"
    monkeypatch.setattr(
        flow,
        "prepare_with_quarantine",
        lambda raw: (valid.copy(), quarantined.copy()),
    )

    flow.ingest.fn(2024, 1, 100)
    flow.ingest.fn(2024, 1, 100)

    engine = create_engine(database_url)
    try:
        stored_valid = pd.read_sql_table("training_trips", engine)
        stored_quarantined = pd.read_sql_table("quarantine_trips", engine)
    finally:
        engine.dispose()

    assert len(stored_valid) == 100
    assert len(stored_quarantined) == 1
    assert stored_quarantined["reason"].tolist() == ["fare_amount: invalid"]
    assert stored_valid["source"].nunique() == 1
