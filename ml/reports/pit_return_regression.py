"""Run and save the PIT walk-forward return-regression experiment."""

from ml.backtest.pit_return_regression import run_pit_return_regression
from ml.config import PROJECT_ROOT


def main() -> None:
    models, predictions, folds, summary, periods = run_pit_return_regression()
    output_dir = PROJECT_ROOT / "reports" / "pit_return_regression"
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(output_dir / "predictions.parquet", index=False)
    folds.to_csv(output_dir / "folds.csv", index=False)
    summary.to_csv(output_dir / "summary.csv", index=False)
    periods.to_csv(output_dir / "periods.csv", index=False)
    print("PIT return-regression summary")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\nFold details")
    print(folds.to_string(index=False))
    print(f"\nSaved {len(models)} fold models and reports under {output_dir}.")


if __name__ == "__main__":
    main()
