"""FastAPI application that serves the local Stock Advisor dashboard."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import psycopg
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from ml.recommendations import generate_daily_recommendations

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = PROJECT_ROOT / "web"
logger = logging.getLogger(__name__)

app = FastAPI(title="Stock Advisor", description="Educational point-in-time NIFTY 50 ranking dashboard.", version="0.1.0")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(WEB_ROOT / "index.html")


@app.get("/assets/{filename}", include_in_schema=False)
def web_asset(filename: str) -> FileResponse:
    if filename not in {"styles.css", "validation.css", "app.js"}:
        raise HTTPException(status_code=404, detail="Asset not found")
    return FileResponse(WEB_ROOT / filename)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/recommendations")
def recommendations() -> dict[str, object]:
    """Recompute rankings from the latest completed market session."""
    try:
        ranked, training = generate_daily_recommendations(top_n=10)
    except (RuntimeError, ValueError, psycopg.Error) as error:
        logger.exception("Could not create the latest PIT rankings")
        raise HTTPException(
            status_code=503,
            detail="Rankings are unavailable. Check PostgreSQL, loaded market data, and membership data.",
        ) from error

    as_of_date = pd.Timestamp(ranked["as_of_date"].iloc[0]).date().isoformat()
    horizon_payload: dict[str, object] = {}
    for horizon, group in ranked.groupby("horizon", sort=True):
        train = training.loc[training["horizon"].eq(horizon)].iloc[0]
        horizon_payload[str(int(horizon))] = {
            "training": {
                "rows": int(train["training_rows"]),
                "start_date": pd.Timestamp(train["training_start"]).date().isoformat(),
                "last_matured_label_date": pd.Timestamp(train["last_matured_target_date"]).date().isoformat(),
                "outperformed_pct": float(train["training_outperformed_pct"]),
            },
            "stocks": [
                {
                    "rank": int(row.model_rank),
                    "symbol": str(row.symbol),
                    "company_name": str(row.company_name),
                    "sector": str(row.sector),
                    "model_score": float(row.model_score),
                    "momentum_rank": int(row.momentum_rank),
                    "momentum_excess_pct": float(row.momentum_excess * 100),
                }
                for row in group.itertuples(index=False)
            ],
        }
    return {
        "as_of_date": as_of_date,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "NIFTY 50",
        "horizons": horizon_payload,
    }
