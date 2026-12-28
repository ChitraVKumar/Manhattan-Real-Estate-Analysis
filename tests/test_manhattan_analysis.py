import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import manhattan_analysis as ma


@pytest.fixture(scope="module")
def raw():
    return ma.load_raw()


@pytest.fixture(scope="module")
def cleaned(raw):
    return ma.clean(raw)


@pytest.fixture(scope="module")
def homes(cleaned):
    return ma.select_homes(cleaned)[0]


def test_raw_file_is_the_published_one(raw):
    assert raw.shape == (27395, 21)
    assert raw["SALE DATE"].min() == pd.Timestamp("2012-08-01")
    assert raw["SALE DATE"].max() == pd.Timestamp("2013-08-23")


@pytest.mark.parametrize("unit, floor", [
    ("12C", 12), ("2FF", 2), ("102", 1), ("1204", 12), ("M1901", 19),
    ("PH", np.nan), ("", np.nan), (None, np.nan),
])
def test_parse_floor(unit, floor):
    result = ma.parse_floor(unit)
    assert result == floor or (np.isnan(result) and np.isnan(floor))


def test_zeros_become_missing_not_values(raw, cleaned):
    assert (raw["SALE PRICE"] == 0).any() and (raw["YEAR BUILT"] == 0).any()
    assert not (cleaned["sale_price"] == 0).any()
    assert cleaned["sale_price"].isna().any()
    assert cleaned["year_built"].min() >= 1800
    assert cleaned["age_at_sale"].dropna().between(0, 220).all()


def test_homes_are_single_market_sales(homes):
    assert homes["sale_price"].min() >= ma.MIN_MARKET_PRICE
    assert homes["home_type"].notna().all()
    assert not homes.duplicated(["block", "sale_date", "sale_price"]).any()


def test_price_is_not_a_model_input(homes):
    X = ma.features(homes)
    assert not [c for c in X.columns if "price" in c]
    assert set(ma.NUMERIC + ma.CATEGORY) <= set(X.columns)
