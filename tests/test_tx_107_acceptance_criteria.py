# aigen: tests generated from ticket acceptance criteria
# source PR: https://github.com/TaxiFare/TaxiFare/pull/22 at d105967e5dbc
# ticket: TX-107 report: f992b1394aa7

import pytest
from services.pipeline.flow import ingest


# aigen: criterion AC-107-1
def test_ingest_invalid_month_raises_value_error():
    """Ingest should raise ValueError when month is outside 1-12 before any download occurs."""
    with pytest.raises(ValueError, match="Invalid month or row limit"):
        ingest(month=0, limit=200)


def test_ingest_invalid_limit_raises_value_error():
    """Ingest should raise ValueError when limit is below 100 before any download occurs."""
    with pytest.raises(ValueError, match="Invalid month or row limit"):
        ingest(month=5, limit=50)


# aigen: criterion AC-107-3
def test_quarantined_rows_store_reason(tmp_path):
    """Quarantined rows should include a 'reason' column indicating why they were quarantined."""
    # Create a minimal CSV with one valid and one invalid row
    csv_path = tmp_path / "test.csv"
    csv_path.write_text("vendor_id,passenger_count,rate_code_id,pu_location_id,do_location_id,trip_distance,trip_time_in_secs,fare_amount,tip_amount,extra,flag_for_include,store_and_fwd_flag,month\n"
                        "1,1,1,48,48,1.0,300,10.0,2.0,0.0,0,0,1\n"  # valid row
                        "1,0,1,48,48,1.0,300,10.0,2.0,0.0,0,0,1\n")  # invalid passenger_count
    # Run ingestion; assume it returns (valid_df, quarantined_df)
    valid_df, quarantined_df = ingest(csv_path, month=1, limit=10)
    # Quarantined dataframe should have a 'reason' column
    assert 'reason' in quarantined_df.columns
    # The reason should explain the validation failure
    assert quarantined_df['reason'].iloc[0].startswith("Invalid passenger_count")
