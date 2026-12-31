# aigen: tests generated from approved test cases
# source PR: https://github.com/TaxiFare/TaxiFare/pull/22 at faa68f5e74a6

import pytest
from services.pipeline.flow import ingest
import pandas as pd
import numpy as np
import sqlite3
import requests
import services.pipeline.flow as flow


# aigen
# ticket: TX-107 criterion: AC-107-1 case: TC-01 report: 837a9b5b2917
def test_ingest_invalid_month(monkeypatch):
    # Ensure that no download is attempted when month is invalid
    called = False
    def fake_get(*args, **kwargs):
        nonlocal called
        called = True
        raise RuntimeError("requests.get should not be called")
    monkeypatch.setattr('requests.get', fake_get)
    with pytest.raises(ValueError, match='Invalid month or row limit'):
        ingest(2024, 13, 100)
    assert not called, "Download was attempted for invalid month"


# aigen
# ticket: TX-107 criterion: AC-107-1 case: TC-02 report: 837a9b5b2917
def test_ingest_invalid_limit(monkeypatch):
    # Ensure that no download is attempted when limit is below 100
    called = False
    def fake_get(*args, **kwargs):
        nonlocal called
        called = True
        raise RuntimeError("requests.get should not be called")
    monkeypatch.setattr('requests.get', fake_get)
    with pytest.raises(ValueError, match='Invalid month or row limit'):
        ingest(2024, 5, 50)
    assert not called, "Download was attempted for invalid limit"


# aigen
# ticket: TX-107 criterion: AC-107-3 case: TC-04 report: 837a9b5b2917
def test_quarantined_rows_stored_with_reason(monkeypatch, tmp_path):
    # Prepare a small parquet file with one valid and one invalid row
    df = pd.DataFrame({
        "VendorID": [1, 1],
        "RatecodeID": [1, 1],
        "PULocationID": [10, 10],
        "DOLocationID": [20, 20],
        "passenger_count": [1, 1],
        "tpep_pickup_datetime": [pd.Timestamp("2024-01-01 08:00:00"), pd.Timestamp("2024-01-01 09:00:00")],
        "fare_amount": [5.0, -1.0],  # negative fare will be invalid
    })
    parquet_path = tmp_path / "test.parquet"
    df.to_parquet(parquet_path)

    # Monkeypatch requests.get to return the parquet file content
    def fake_get(url, *args, **kwargs):
        return type("Response", (), {"content": parquet_path.read_bytes(), "status_code": 200, "raise_for_status": lambda self: None})()
    monkeypatch.setattr(requests, "get", fake_get)

    # Use an in-memory SQLite database
    db_path = tmp_path / "test.db"
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_path}")

    # Run ingestion for month 1 with limit 2
    flow.ingest(year=2024, month=1, limit=2)

    # Connect to the database and fetch quarantined rows
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT reason FROM quarantine_trips")
    rows = cur.fetchall()
    conn.close()

    # There should be one quarantined row with a reason containing the column name and check
    assert len(rows) == 1
    reason = rows[0][0]
    assert "total_fare" in reason or "fare_amount" in reason
    assert "> 0" in reason or "strictly between 0 and 5000" in reason
