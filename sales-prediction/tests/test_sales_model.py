from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.eda import REQUIRED_COLUMNS, load_and_validate_data, summarize_data
from src.train import compute_regression_metrics, train_and_evaluate


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def test_data_loading_and_required_columns() -> None:
    csv_path = _project_root() / "advertising.csv"
    df = load_and_validate_data(csv_path)

    assert list(df.columns) == list(REQUIRED_COLUMNS)
    assert len(df) > 0
    assert not df["Sales"].isna().any()
    assert np.isfinite(df["Sales"].to_numpy(dtype=float)).all()

    summary = summarize_data(df)
    assert summary["duplicate_rows"] >= 0
    assert isinstance(summary["describe"], pd.DataFrame)


def test_missing_column_raises_value_error(tmp_path: Path) -> None:
    bad_csv = tmp_path / "invalid.csv"
    pd.DataFrame(
        {"TV": [10.0, 20.0], "Radio": [5.0, 8.0], "Sales": [12.0, 15.0]}
    ).to_csv(bad_csv, index=False)

    with pytest.raises(ValueError, match="Missing required columns"):
        load_and_validate_data(bad_csv)


def test_model_training_predictions_and_metrics(tmp_path: Path) -> None:
    csv_path = _project_root() / "advertising.csv"
    results_df, models, residual_path, _ = train_and_evaluate(
        data_path=csv_path,
        output_dir=tmp_path / "outputs",
        test_size=0.2,
        random_state=42,
    )

    assert not results_df.empty
    for metric in ("MAE", "RMSE", "R2"):
        assert metric in results_df.columns
        vals = results_df[metric].to_numpy(dtype=float)
        assert np.isfinite(vals).all()

    sample_X = pd.DataFrame(
        {"TV": [100.0, 200.0], "Radio": [20.0, 35.0], "Newspaper": [15.0, 25.0]}
    )
    for model in models.values():
        preds = np.asarray(model.predict(sample_X), dtype=float)
        assert preds.shape == (2,)
        assert np.isfinite(preds).all()

    assert residual_path.exists()

    metrics_check = compute_regression_metrics(
        np.array([10.0, 20.0]), np.array([10.0, 20.0])
    )
    assert metrics_check["MAE"] == pytest.approx(0.0)
    assert metrics_check["RMSE"] == pytest.approx(0.0)
    assert metrics_check["R2"] == pytest.approx(1.0)
