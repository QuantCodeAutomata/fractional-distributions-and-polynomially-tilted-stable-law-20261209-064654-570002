"""Shared pytest configuration: the market_data marker and a cached, reduced real-data slice."""
from __future__ import annotations

import os

import pandas as pd
import pytest
from dotenv import load_dotenv

load_dotenv()


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: test that loads market data through data/data_loader.py")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY"):
        return
    skip = pytest.mark.skip(reason="DATALOADER_API_KEY / MASSIVE_API_KEY not set")
    for item in items:
        if "market_data" in item.keywords:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def gld_returns(request: pytest.FixtureRequest) -> pd.Series:
    """GLD daily simple returns over a two-year slice, loaded once through data/data_loader.py and cached."""
    from data import data_loader

    path = request.config.cache.mkdir("market_slice") / "gld_2022_2023.csv"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)["ret"]
    ret, _ = data_loader.load_returns("GLD", "2022-01-03", "2023-12-29")
    ret.rename("ret").to_frame().to_csv(path)
    return ret
