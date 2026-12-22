"""Report usable complete-universe point-in-time supervised samples."""

from ml.config import load_settings
from ml.pit import build_point_in_time_supervised_dataset


def main() -> None:
    settings = load_settings()
    dataset = build_point_in_time_supervised_dataset()
    print("Complete point-in-time supervised dataset")
    for horizon in settings.horizons:
        rows = dataset.loc[dataset["horizon"].eq(horizon)]
        dates = sorted(rows["date"].unique())
        print(
            f"  {horizon} sessions: {len(dates):,} complete dates, "
            f"{len(rows):,} stock-date rows"
            + (f", {dates[0]} through {dates[-1]}" if dates else ", no usable dates")
        )
    print("Every retained date/horizon has one valid label for all 50 active constituents.")


if __name__ == "__main__":
    main()
