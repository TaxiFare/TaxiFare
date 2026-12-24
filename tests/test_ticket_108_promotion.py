from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from services.pipeline import flow


@pytest.mark.parametrize(
    ("candidate_rmse", "champion_rmse", "expected"),
    [
        (1.0, None, True),
        (1.0, 1.1, True),
        (1.0, 1.0, False),
        (1.1, 1.0, False),
    ],
)
def test_should_promote_only_without_champion_or_with_strictly_lower_error(
    candidate_rmse, champion_rmse, expected
):
    assert flow.should_promote(candidate_rmse, champion_rmse) is expected


@pytest.mark.parametrize(
    ("candidate_prediction", "champion_prediction", "expected_promotion"),
    [(10.0, 5.0, True), (5.0, 5.0, False), (4.0, 5.0, False)],
)
def test_training_registers_candidate_and_promotes_after_artifacts(
    monkeypatch,
    tmp_path,
    candidate_prediction,
    champion_prediction,
    expected_promotion,
):
    rows = 20
    training_data = pd.DataFrame(
        {feature: np.arange(rows) for feature in flow.FEATURES}
    )
    training_data["total_fare"] = [10.0] * rows
    events = []

    class Model:
        def __init__(self, prediction, n_estimators=None):
            self.prediction = prediction
            self.n_estimators = n_estimators
            self.prediction_inputs = []

        def fit(self, X, y):
            return self

        def predict(self, X):
            self.prediction_inputs.append(X)
            return np.full(len(X), self.prediction)

    candidate = Model(candidate_prediction, n_estimators=50)
    champion = Model(champion_prediction)

    class RegistryClient:
        def set_registered_model_alias(self, model_name, alias, version):
            events.append(("alias", model_name, alias, version))

    monkeypatch.setenv("DATABASE_URL", "sqlite://")
    monkeypatch.setattr(flow, "create_engine", lambda url: SimpleNamespace(dispose=lambda: None))
    monkeypatch.setattr(flow.pd, "read_sql_table", lambda table_name, engine: training_data)
    monkeypatch.setattr(flow, "RandomForestRegressor", lambda **kwargs: candidate)
    monkeypatch.setattr(flow.mlflow.sklearn, "load_model", lambda uri: champion)
    monkeypatch.setattr(
        flow.mlflow.models,
        "infer_signature",
        lambda X, predictions: "signature",
    )
    monkeypatch.setattr(
        flow.mlflow.sklearn,
        "log_model",
        lambda model, **kwargs: (
            events.append(("model", kwargs["registered_model_name"]))
            or SimpleNamespace(registered_model_version="7")
        ),
    )
    monkeypatch.setattr(
        flow.mlflow,
        "log_metrics",
        lambda metrics: events.append(("metrics", metrics)),
    )
    monkeypatch.setattr(
        flow.mlflow,
        "log_params",
        lambda params: events.append(("params", params)),
    )

    def log_artifact(path, artifact_path):
        events.append(("artifact", path, artifact_path))

    monkeypatch.setattr(flow.mlflow, "log_artifact", log_artifact)
    monkeypatch.setattr(
        flow.mlflow,
        "set_tags",
        lambda tags: events.append(("tags", tags)),
    )
    monkeypatch.setattr(
        flow.mlflow,
        "set_tag",
        lambda key, value: events.append(("tag", key, value)),
    )

    result = flow.train_and_register.fn(training_data, RegistryClient(), tmp_path)

    assert result["promoted"] is expected_promotion
    assert candidate.prediction_inputs[0] is champion.prediction_inputs[0]
    assert any(event[0] == "model" for event in events)
    assert any(event[0] == "metrics" and {"rmse", "r2"} <= event[1].keys() for event in events)
    params = next(event[1] for event in events if event[0] == "params")
    assert params == {"training_rows": 16, "validation_rows": 4, "n_estimators": 50}
    artifact = next(event for event in events if event[0] == "artifact")
    assert artifact[2] == "data"
    assert (tmp_path / "training_sample.parquet").exists()

    if expected_promotion:
        assert events.index(artifact) < next(
            index for index, event in enumerate(events) if event[0] == "alias"
        )
    else:
        assert not any(event[0] == "alias" for event in events)
