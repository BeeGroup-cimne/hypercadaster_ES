"""The envelope archetype follows the building's effective (last reform) year."""
import math

import numpy as np
import pandas as pd

from hypercadaster_ES import energy


def test_effective_year_wins_over_the_construction_year():
    row = pd.Series({"year_of_construction": 1960,
                     "year_of_effective_construction": 2010})
    assert energy._archetype_year(row) == 2010
    assert energy.building_archetype(energy._archetype_year(row),
                                     "Residential")["period"] == "2007_2013"


def test_falls_back_to_the_construction_year():
    for eff in (pd.NA, None, math.nan):
        row = {"year_of_construction": np.int64(1975),
               "year_of_effective_construction": eff}
        assert energy._archetype_year(row) == 1975
    # frames merged before the column existed
    assert energy._archetype_year({"year_of_construction": 1995}) == 1995


def test_no_year_keeps_the_unknown_default_period():
    assert energy._archetype_year({}) is None
    assert energy.building_archetype(None, "Residential")["period"] == "1980_2006"
