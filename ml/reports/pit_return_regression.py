"""Run and save the PIT walk-forward return-regression experiment."""

import numpy as np
import pandas as pd

from ml.backtest.pit_return_regression import run_pit_return_regression
from ml.config import PROJECT_ROOT
from ml.models.train import FEATURE_PREFIXES


def build_residual_diagnostics(models, predictions):
    """Describe out-of-sample bias, error by score bucket, and feature patterns."""
    residuals = predictions.copy()
    residuals["residual"] = residuals["forward_stock_return"] - residuals["predicted_stock_return"]
    residuals["absolute_error"] = residuals["residual"].abs()

    fold_rows = []
    for (horizon, fold), group in residuals.groupby(["horizon", "fold"], sort=True):
        fold_rows.append({
            "horizon": int(horizon), "fold": int(fold), "rows_overlapping": len(group),
            "mean_actual_return_pct": group["forward_stock_return"].mean() * 100,
            "mean_predicted_return_pct": group["predicted_stock_return"].mean() * 100,
            "bias_actual_minus_predicted_pct_points": group["residual"].mean() * 100,
            "mae_pct_points": group["absolute_error"].mean() * 100,
            "rmse_pct_points": np.sqrt(group["residual"].pow(2).mean()) * 100,
        })
    fold_diagnostics = pd.DataFrame(fold_rows)

    bucket_rows = []
    for horizon, group in residuals.groupby("horizon", sort=True):
        bucket_count = min(5, len(group))
        score_bucket = pd.qcut(
            group["predicted_stock_return"].rank(method="first"),
            q=bucket_count,
            labels=False,
        ) + 1
        bucketed = group.assign(prediction_bucket=score_bucket.to_numpy())
        for bucket, items in bucketed.groupby("prediction_bucket", sort=True):
            bucket_rows.append({
                "horizon": int(horizon), "prediction_bucket_low_to_high": int(bucket),
                "rows_overlapping": len(items),
                "mean_predicted_return_pct": items["predicted_stock_return"].mean() * 100,
                "mean_actual_return_pct": items["forward_stock_return"].mean() * 100,
                "mean_error_actual_minus_predicted_pct_points": items["residual"].mean() * 100,
                "mae_pct_points": items["absolute_error"].mean() * 100,
            })
    bucket_diagnostics = pd.DataFrame(bucket_rows)

    feature_columns = [column for column in residuals.columns if column.startswith(FEATURE_PREFIXES)]
    correlation_rows = []
    coefficient_rows = []
    for (fold, horizon), model in models.items():
        fold_data = residuals.loc[
            residuals["fold"].eq(fold) & residuals["horizon"].eq(horizon)
        ]
        weights = model.named_steps["regressor"].coef_
        for feature, coefficient in zip(feature_columns, weights, strict=True):
            feature_values = fold_data[feature]
            correlation = (
                float(fold_data["residual"].corr(feature_values, method="spearman"))
                if feature_values.nunique() > 1 and fold_data["residual"].nunique() > 1
                else np.nan
            )
            correlation_rows.append({
                "horizon": horizon, "fold": fold, "feature": feature,
                "spearman_feature_residual_corr": correlation,
            })
            coefficient_rows.append({
                "horizon": horizon, "fold": fold, "feature": feature,
                "standardized_coefficient": float(coefficient),
            })
    correlations = pd.DataFrame(correlation_rows)
    coefficients = pd.DataFrame(coefficient_rows)
    if coefficients.empty:
        coefficient_summary = pd.DataFrame()
    else:
        coefficient_summary = coefficients.groupby(
            ["horizon", "feature"], as_index=False
        ).agg(
            mean_coefficient=("standardized_coefficient", "mean"),
            mean_absolute_coefficient=("standardized_coefficient", lambda values: values.abs().mean()),
            positive_fold_pct=("standardized_coefficient", lambda values: values.gt(0).mean() * 100),
            folds=("fold", "nunique"),
        )
    return residuals, fold_diagnostics, bucket_diagnostics, correlations, coefficient_summary


def main() -> None:
    models, predictions, folds, summary, periods = run_pit_return_regression()
    residuals, fold_diagnostics, bucket_diagnostics, correlations, coefficient_summary = build_residual_diagnostics(
        models, predictions
    )
    output_dir = PROJECT_ROOT / "reports" / "pit_return_regression"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output_dir / "predictions.parquet", index=False)
    folds.to_csv(output_dir / "folds.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    periods.to_csv(output_dir / "periods.csv", index=False)
    residuals.to_parquet(output_dir / "residuals.parquet", index=False)
    fold_diagnostics.to_csv(output_dir / "residual_by_fold.csv", index=False)
    bucket_diagnostics.to_csv(output_dir / "residual_by_prediction_bucket.csv", index=False)
    correlations.to_csv(output_dir / "feature_residual_correlations.csv", index=False)
    coefficient_summary.to_csv(output_dir / "coefficient_summary.csv", index=False)
    print("PIT return-regression candidate comparison")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nFold details")
    print(folds.to_string(index=False))
    print("\nResidual bias by horizon and fold (positive means under-prediction)")
    print(fold_diagnostics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nPrediction buckets, low score to high score")
    print(bucket_diagnostics.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nSaved {len(models)} fold models and reports under {output_dir}.")


if __name__ == "__main__":
    main()
