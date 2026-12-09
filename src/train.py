from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from src.eda import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    load_and_validate_data,
    resolve_default_data_path,
)


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Compute MAE, RMSE, and R² score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def build_models(random_state: int = 42) -> dict[str, RegressorMixin]:
    """Create baseline and comparison regression models."""
    return {
        "LinearRegression": LinearRegression(),
        "Poly2_LinearRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("regressor", LinearRegression()),
            ]
        ),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=200,
            random_state=random_state,
            n_jobs=-1,
        ),
    }


def save_residual_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    output_path: str | Path,
) -> Path:
    """Save residuals vs. predicted Sales plot for the best-performing model."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(y_pred, residuals, alpha=0.75)
    ax.axhline(0.0, color="red", linestyle="--", linewidth=1.2)
    ax.set_title(f"Residuals vs. Predicted Sales ({model_name})")
    ax.set_xlabel("Predicted Sales")
    ax.set_ylabel("Residual (Actual - Predicted)")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    return out_file


def build_interpretation_summary(
    X_train: pd.DataFrame,
    models: dict[str, RegressorMixin],
    y_test: np.ndarray,
    best_pred: np.ndarray,
    best_model_name: str,
) -> str:
    """Generate concise interpretation of channel impact, units/collinearity, and residuals."""
    lin_model = models["LinearRegression"]
    rf_model = models["RandomForestRegressor"]

    coef_series = pd.Series(lin_model.coef_, index=FEATURE_COLUMNS).sort_values(
        key=abs, ascending=False
    )
    imp_series = pd.Series(
        rf_model.feature_importances_, index=FEATURE_COLUMNS
    ).sort_values(ascending=False)

    residuals = y_test - best_pred
    corr_pred_resid = (
        float(np.corrcoef(best_pred, residuals)[0, 1]) if len(residuals) > 1 else 0.0
    )

    lines = [
        "=== Channel Impact & Model Interpretation ===",
        f"LinearRegression coefficients (raw units): {coef_series.round(4).to_dict()}",
        f"RandomForest feature importances:          {imp_series.round(4).to_dict()}",
        (
            "Why scale, units & collinearity matter: Raw regression slopes depend on spend units "
            "and budget ranges (e.g., TV spend ranges much wider than Radio or Newspaper), while "
            "correlated ad channels can shift shared variance between linear coefficients."
        ),
        (
            f"Residual check ({best_model_name}): mean={float(np.mean(residuals)):.4f}, "
            f"std={float(np.std(residuals)):.4f}, corr(pred, resid)={corr_pred_resid:.4f}. "
            "Inspect outputs/residuals.png for non-random patterns, curvature, or heteroscedasticity "
            "across higher spend/sales levels (such as diminishing returns or saturation)."
        ),
    ]
    return "\n".join(lines)


def train_and_evaluate(
    data_path: str | Path,
    output_dir: str | Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, RegressorMixin], Path, str]:
    """Train models on a fixed train/test split, evaluate metrics, and save residual plot."""
    df = load_and_validate_data(data_path)
    X = df[list(FEATURE_COLUMNS)]
    y = df[TARGET_COLUMN].to_numpy(dtype=float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    models = build_models(random_state=random_state)
    rows: list[dict[str, object]] = []
    predictions: dict[str, np.ndarray] = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = np.asarray(model.predict(X_test), dtype=float)
        predictions[name] = y_pred
        metrics = compute_regression_metrics(y_test, y_pred)
        rows.append({"Model": name, **metrics})

    results_df = (
        pd.DataFrame(rows).sort_values(by="RMSE", ascending=True).reset_index(drop=True)
    )
    best_model_name = str(results_df.loc[0, "Model"])
    residual_path = save_residual_plot(
        y_true=y_test,
        y_pred=predictions[best_model_name],
        model_name=best_model_name,
        output_path=Path(output_dir) / "residuals.png",
    )
    interpretation = build_interpretation_summary(
        X_train=X_train,
        models=models,
        y_test=y_test,
        best_pred=predictions[best_model_name],
        best_model_name=best_model_name,
    )
    return results_df, models, residual_path, interpretation


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate sales prediction models."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default=str(resolve_default_data_path()),
        help="Path to advertising CSV file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "outputs"),
        help="Directory to save model diagnostics.",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Test split fraction."
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    results_df, _, residual_path, interpretation = train_and_evaluate(
        data_path=args.data_path,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    print("=== Model Evaluation Summary (Test Set) ===")
    print(results_df.to_string(index=False))
    print(f"\nSaved best-model residual plot to: {residual_path}\n")
    print(interpretation)


if __name__ == "__main__":
    main()
