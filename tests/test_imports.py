"""Smoke test that every planned ML module can be imported."""

import importlib


def test_project_modules_import() -> None:
    modules = [
        "ml.config", "ml.data.ingest", "ml.data.validate", "ml.features.indicators",
        "ml.features.build", "ml.labels", "ml.models.train", "ml.models.evaluate",
        "ml.backtest.engine", "ml.reports.eda", "ml.export", "ml.cli",
    ]
    for module in modules:
        importlib.import_module(module)
