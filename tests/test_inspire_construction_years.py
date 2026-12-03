"""INSPIRE dateOfConstruction → year_of_construction / year_of_effective_construction."""
import pandas as pd

from hypercadaster_ES import mergers


def _years(beginning, end):
    df = pd.DataFrame({"year_of_construction": beginning,
                       "year_of_effective_construction": end})
    out = mergers.inspire_construction_years(df)
    return (out["year_of_construction"].tolist(),
            out["year_of_effective_construction"].tolist())


def test_end_is_kept_as_the_effective_year():
    built, effective = _years(["1902-01-01T00:00:00", "1990-01-01T00:00:00"],
                              ["1953-01-01T00:00:00", "1990-01-01T00:00:00"])
    assert built == [1902, 1990]
    assert effective == [1953, 1990]


def test_malformed_beginning_falls_back_to_the_effective_year():
    built, effective = _years(["900-01-01T00:00:00"], ["1900-01-01T00:00:00"])
    assert built == [1900]
    assert effective == [1900]


def test_missing_or_earlier_end_takes_the_construction_year():
    built, effective = _years(["1960-01-01T00:00:00", "1980-01-01T00:00:00"],
                              [None, "1970-01-01T00:00:00"])
    assert built == [1960, 1980]
    assert effective == [1960, 1980]


def test_buildings_without_dates_stay_empty():
    built, effective = _years(["--01-01T00:00:00"], ["--01-01T00:00:00"])
    assert built == [pd.NA]
    assert effective == [pd.NA]


def test_without_an_end_column_only_the_construction_year_is_parsed():
    df = mergers.inspire_construction_years(
        pd.DataFrame({"year_of_construction": ["1975-01-01T00:00:00"]}))
    assert df["year_of_construction"].tolist() == [1975]
    assert "year_of_effective_construction" not in df.columns
