import pandas as pd

from src.data.inventory import _split_codes, headline_numbers, tidy_inventory


def test_split_codes_handles_multi_country_and_missing():
    assert _split_codes("USA, CAN") == ["USA", "CAN"]
    assert _split_codes(None) == []
    assert _split_codes(float("nan")) == []


def test_tidy_inventory_maps_continent():
    raw = pd.DataFrame({"id": [1, 2], "cc": ["IND", "BRA, ARG"], "dfo_country": ["India", "Argentina"],
                        "dfo_main_cause": [" Heavy Rain", "Tropical Storm Ida"],
                        "time_start": ["2005-07-01", "2010-01-05"]})
    df = tidy_inventory(raw)
    assert df["primary_iso3"].tolist() == ["IND", "ARG"]
    assert df["continent"].tolist() == ["Asia", "South America"]
    assert df["cause_group"].tolist() == ["heavy/torrential rain", "tropical cyclone"]
    assert df["year"].tolist() == [2005, 2010]
    assert headline_numbers(df)["unique_countries_any"] == 3
