from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

REQUIRED_COLUMNS: tuple[str, ...] = ("TV", "Radio", "Newspaper", "Sales")
FEATURE_COLUMNS: tuple[str, ...] = ("TV", "Radio", "Newspaper")
TARGET_COLUMN: str = "Sales"

CANONICAL_COLUMN_MAP: dict[str, str] = {col.lower(): col for col in REQUIRED_COLUMNS}


def resolve_default_data_path() -> Path:
    """Resolve advertising.csv whether executed from repo root or sales-prediction/."""
    candidates = [
        Path("sales-prediction/advertising.csv"),
        Path("advertising.csv"),
        Path(__file__).resolve().parent.parent / "advertising.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_and_validate_data(csv_path: str | Path) -> pd.DataFrame:
    """Load sales CSV, normalize column casing, validate required columns, and coerce numeric types."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    df = df.rename(
        columns={
            col: CANONICAL_COLUMN_MAP.get(col.strip().lower(), col.strip())
            for col in df.columns
        }
    )

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    subset = df[list(REQUIRED_COLUMNS)].copy()
    for col in REQUIRED_COLUMNS:
        subset[col] = pd.to_numeric(subset[col], errors="coerce")

    if (
        subset[TARGET_COLUMN].isna().any()
        or not subset[TARGET_COLUMN]
        .map(lambda v: pd.notna(v) and float("-inf") < float(v) < float("inf"))
        .all()
    ):
        raise ValueError("Target column 'Sales' contains missing or non-finite values.")

    return subset


def summarize_data(df: pd.DataFrame) -> dict[str, object]:
    """Return missing counts, duplicate count, and descriptive statistics."""
    return {
        "shape": df.shape,
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def generate_eda_plots(df: pd.DataFrame, output_dir: str | Path) -> list[Path]:
    """Generate and save non-interactive EDA plots to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    saved_files: list[Path] = []

    sns.set_theme(style="whitegrid")

    # 1. Pairplot of all features and target
    pairplot_grid = sns.pairplot(
        df[list(REQUIRED_COLUMNS)], diag_kind="hist", corner=False
    )
    pairplot_file = out_path / "pairplot.png"
    pairplot_grid.savefig(pairplot_file, dpi=150, bbox_inches="tight")
    plt.close(pairplot_grid.figure)
    saved_files.append(pairplot_file)

    # 2. Individual scatter plots: Sales vs. each ad channel
    for channel in FEATURE_COLUMNS:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(data=df, x=channel, y=TARGET_COLUMN, ax=ax, alpha=0.75)
        ax.set_title(f"{TARGET_COLUMN} vs. {channel}")
        ax.set_xlabel(f"{channel} Spend")
        ax.set_ylabel(TARGET_COLUMN)
        fig.tight_layout()
        scatter_file = out_path / f"scatter_{channel.lower()}.png"
        fig.savefig(scatter_file, dpi=150)
        plt.close(fig)
        saved_files.append(scatter_file)

    # 3. Annotated correlation matrix heatmap
    fig, ax = plt.subplots(figsize=(7, 5.5))
    corr_matrix = df[list(REQUIRED_COLUMNS)].corr(numeric_only=True)
    sns.heatmap(
        corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax
    )
    ax.set_title("Correlation Matrix (Ad Channels & Sales)")
    fig.tight_layout()
    heatmap_file = out_path / "correlation_heatmap.png"
    fig.savefig(heatmap_file, dpi=150)
    plt.close(fig)
    saved_files.append(heatmap_file)

    return saved_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA and save visual diagnostics.")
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
        help="Directory to save generated EDA plots.",
    )
    args = parser.parse_args()

    df = load_and_validate_data(args.data_path)
    summary = summarize_data(df)

    print(f"Dataset shape: {summary['shape']}")
    print(f"Missing values: {summary['missing_values']}")
    print(f"Duplicate rows: {summary['duplicate_rows']}")
    print("\nSummary statistics (.describe()):")
    print(summary["describe"].round(3).to_string())

    saved = generate_eda_plots(df, args.output_dir)
    print("\nSaved EDA plots:")
    for path in saved:
        print(f" - {path}")


if __name__ == "__main__":
    main()
