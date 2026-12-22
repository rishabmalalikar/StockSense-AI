"""Run the point-in-time walk-forward comparison and save its reports."""

from pathlib import Path

import pandas as pd

from ml.backtest.pit_walk_forward import run_pit_walk_forward_evaluation
from ml.config import PROJECT_ROOT
from ml.models.train import FEATURE_PREFIXES


def build_model_diagnostics(models, predictions, selections, periods):
    """Summarize standardized model weights and historical portfolio choices."""
    feature_columns = [
        column for column in predictions.columns
        if column.startswith(FEATURE_PREFIXES)
    ]
    coefficient_rows = []
    for (fold, horizon), pipeline in models.items():
        weights = pipeline.named_steps["classifier"].coef_[0]
        coefficient_rows.extend({
            "fold": fold,
            "horizon": horizon,
            "feature": feature,
            "standardized_logit_coefficient": float(weight),
        } for feature, weight in zip(feature_columns, weights, strict=True))
    coefficients = pd.DataFrame(coefficient_rows)
    if coefficients.empty:
        coefficient_summary = pd.DataFrame(columns=[
            "horizon", "feature", "mean_coefficient", "mean_absolute_coefficient",
            "positive_fold_pct", "folds",
        ])
    else:
        coefficient_summary = coefficients.groupby(
            ["horizon", "feature"], as_index=False
        ).agg(
            mean_coefficient=("standardized_logit_coefficient", "mean"),
            mean_absolute_coefficient=("standardized_logit_coefficient", lambda values: values.abs().mean()),
            positive_fold_pct=("standardized_logit_coefficient", lambda values: values.gt(0).mean() * 100),
            folds=("fold", "nunique"),
        )
    stock_summary = selections.groupby(
        ["horizon", "strategy", "symbol"], as_index=False
    ).agg(
        selection_count=("rank", "size"),
        mean_rank=("rank", "mean"),
        mean_forward_excess_pct_points=("forward_excess_return", lambda values: values.mean() * 100),
        positive_forward_excess_pct=("forward_excess_return", lambda values: values.gt(0).mean() * 100),
    ).sort_values(["horizon", "strategy", "selection_count", "symbol"], ascending=[True, True, False, True])

    period_sets = {
        (int(row.fold), int(row.horizon), row.date, row.strategy): set(row.symbols)
        for row in periods.itertuples()
    }
    overlap_rows = []
    for row in periods[["fold", "horizon", "date", "target_date"]].drop_duplicates().itertuples(index=False):
        model_set = period_sets.get((int(row.fold), int(row.horizon), row.date, "logistic_model"), set())
        momentum_set = period_sets.get((int(row.fold), int(row.horizon), row.date, "momentum_baseline"), set())
        union = model_set | momentum_set
        overlap_rows.append({
            "fold": row.fold,
            "horizon": row.horizon,
            "date": row.date,
            "target_date": row.target_date,
            "shared_stocks": len(model_set & momentum_set),
            "jaccard_overlap_pct": len(model_set & momentum_set) / len(union) * 100 if union else 0.0,
        })
    return coefficients, coefficient_summary, stock_summary, pd.DataFrame(overlap_rows)


def main() -> None:
    models, predictions, folds, summary, selections, periods = run_pit_walk_forward_evaluation()
    coefficients, coefficient_summary, stock_summary, overlap = build_model_diagnostics(
        models, predictions, selections, periods
    )
    output_dir = PROJECT_ROOT / "reports" / "pit_walk_forward"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output_dir / "predictions.parquet", index=False)
    folds.to_csv(output_dir / "folds.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    selections.to_parquet(output_dir / "selections.parquet", index=False)
    periods.to_csv(output_dir / "periods.csv", index=False)
    coefficients.to_csv(output_dir / "feature_coefficients.csv", index=False)
    coefficient_summary.to_csv(output_dir / "feature_coefficient_summary.csv", index=False)
    stock_summary.to_csv(output_dir / "selected_stock_summary.csv", index=False)
    overlap.to_csv(output_dir / "strategy_overlap.csv", index=False)
    print("Point-in-time walk-forward summary")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nFold training and test rows")
    print(folds.to_string(index=False))
    print("\nLargest mean absolute standardized coefficients by horizon")
    print(
        coefficient_summary.sort_values(
            ["horizon", "mean_absolute_coefficient"], ascending=[True, False]
        ).groupby("horizon", sort=True).head(5).to_string(index=False, float_format=lambda value: f"{value:.3f}")
    )
    print(f"\nSaved {len(models)} fold models and reports under {output_dir}.")


if __name__ == "__main__":
    main()
