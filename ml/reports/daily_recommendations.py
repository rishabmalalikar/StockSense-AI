"""Generate current point-in-time top-N stock rankings for configured horizons."""

from __future__ import annotations

import argparse

from ml.config import PROJECT_ROOT
from ml.recommendations import generate_daily_recommendations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of-date", help="Score a specific completed market session (YYYY-MM-DD).")
    parser.add_argument("--top-n", type=int, default=10, help="Number of stocks to rank per horizon.")
    args = parser.parse_args()

    recommendations, training = generate_daily_recommendations(
        as_of_date=args.as_of_date,
        top_n=args.top_n,
    )
    output_dir = PROJECT_ROOT / "reports" / "daily_recommendations"
    output_dir.mkdir(parents=True, exist_ok=True)
    recommendations.to_csv(output_dir / "top_stocks.csv", index=False)
    training.to_csv(output_dir / "training_summary.csv", index=False)

    as_of = recommendations["as_of_date"].iloc[0].date()
    print(f"Scored using data through {as_of} (after that session's close)")
    print("Model scores are ranking scores, not calibrated probabilities or guaranteed returns.\n")
    for horizon, group in recommendations.groupby("horizon", sort=True):
        train = training.loc[training["horizon"].eq(horizon)].iloc[0]
        print(f"Top {len(group)} for {horizon} sessions")
        print(group[["model_rank", "symbol", "company_name", "model_score", "momentum_rank", "momentum_excess"]]
              .to_string(index=False, float_format=lambda value: f"{value:.4f}"))
        print(
            f"Training: {int(train.training_rows):,} PIT stock-date rows; "
            f"labels through {train.last_matured_target_date.date()}\n"
        )
    print(f"Saved CSV files under {output_dir}.")


if __name__ == "__main__":
    main()
