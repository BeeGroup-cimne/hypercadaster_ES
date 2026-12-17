"""One legend per indicator: the maps of an indicator share their classes on
the cells, the buildings, the weather stations and the satellite bands."""
import numpy as np
import pandas as pd

from hypercadaster_ES import aggregation as agg


def _layer(values, n_buildings=None):
    df = pd.DataFrame({"heatwave_days_2025": values})
    if n_buildings is not None:
        df["n_buildings"] = n_buildings
    return df


def test_one_indicator_one_legend_on_every_layer():
    rng = np.random.default_rng(0)
    grid = _layer(rng.uniform(10, 30, 500), n_buildings=1)
    h3 = _layer(rng.uniform(12, 28, 300), n_buildings=1)
    stations = _layer(rng.uniform(5, 40, 20))
    buildings = pd.DataFrame({"we__heatwave_days_2025": rng.uniform(8, 35, 2000),
                              "n_dwellings": rng.integers(0, 50, 2000).astype(float)})
    cell_maps = [{"column": "heatwave_days_{year}", "title": "Heatwave days {year}"},
                 {"column": "dwellings", "title": "Dwellings"}]
    b_maps = [{"column": "we__heatwave_days_{year}", "title": "Heatwave days {year}"},
              {"column": "n_dwellings", "title": "Dwellings"}]
    aliases = agg.building_aliases([
        {"column": "we__heatwave_days_{year}", "agg": "mean", "name": "heatwave_days_{year}"},
        {"column": "n_dwellings", "agg": "sum", "name": "dwellings"}])
    assert aliases == {"we__heatwave_days_{year}": "heatwave_days_{year}"}   # sums are not
    grid["dwellings"] = rng.integers(0, 500, len(grid)).astype(float)
    cols = {"heatwave_days_2025": "interpolate", "dwellings": "zero"}
    legends = agg.shared_legends([(grid, cell_maps, cols, None), (h3, cell_maps, cols, None),
                                  (buildings, b_maps, {}, aliases), (stations, cell_maps, {}, None)])
    assert set(legends) == {"heatwave_days_{year}"}         # dwellings: on the grid only
    br = legends["heatwave_days_{year}"]["breaks"]
    allv = np.r_[grid["heatwave_days_2025"], h3["heatwave_days_2025"],
                 buildings["we__heatwave_days_2025"], stations["heatwave_days_2025"]]
    assert br[0] <= allv.min() + 1e-9 and br[-1] >= allv.max() - 1e-9   # every layer's range
    assert br[0] < grid["heatwave_days_2025"].min() and br[-1] > grid["heatwave_days_2025"].max()
    specs = {name: agg._map_specs(layer, name, maps, "x.gpkg", c, {}, legends, al)
             for name, layer, maps, c, al in (("grid", grid, cell_maps, cols, None),
                                              ("h3", h3, cell_maps, cols, None),
                                              ("buildings", buildings, b_maps, {}, aliases),
                                              ("stations", stations, cell_maps, {}, None))}
    hw = {k: [s for s in v if s["name"] == "Heatwave days 2025"][0]["params"]["breaks"]
          for k, v in specs.items()}
    assert all(b == br for b in hw.values())
    # The building amount keeps its own classes.
    own = [s for s in specs["buildings"] if s["name"] == "Dwellings"][0]["params"]["breaks"]
    grid_own = [s for s in specs["grid"] if s["name"] == "Dwellings"][0]["params"]["breaks"]
    assert own != grid_own


def test_satellite_band_shares_its_cell_means_legend():
    rng = np.random.default_rng(1)
    grid = pd.DataFrame({"lst_mean": rng.uniform(30, 45, 400), "n_buildings": 1})
    pixels = rng.uniform(25, 55, 5000)
    legends = agg.shared_legends([(grid, [{"column": "lst_mean"}], {}, None),
                                  (None, {"lst_mean": pixels}, None, None)])
    br = legends["lst_mean"]["breaks"]
    assert br[0] <= pixels.min() + 1e-9 and br[-1] >= pixels.max() - 1e-9
    (spec,) = agg._map_specs(grid, "grid", [{"column": "lst_mean"}], "x.gpkg", {}, {}, legends)
    assert spec["params"]["breaks"] == br


def test_a_map_can_name_its_legend():
    a = pd.DataFrame({"x": np.linspace(0, 1, 50)})
    b = pd.DataFrame({"y": np.linspace(0, 3, 50)})
    legends = agg.shared_legends([(a, [{"column": "x", "legend": "k"}], {}, None),
                                  (b, [{"column": "y", "legend": "k"}], {}, None)])
    assert legends["k"]["breaks"][-1] == 3.0


def test_observed_values_share_the_model_legend():
    cells = pd.DataFrame({"wind_mean_2025": np.linspace(1.2, 3.8, 200), "n_buildings": 1})
    st = pd.DataFrame({"obs_wind_mean_2025": np.linspace(0.7, 7.3, 30),
                       "err_wind_mean_2025": np.linspace(-5, 5, 30)})
    legends = agg.shared_legends(
        [(cells, [{"column": "wind_mean_{year}"}], {}, None),
         (st, [{"column": "obs_wind_mean_{year}"}, {"column": "err_wind_mean_{year}"}], {}, None)])
    br = legends["wind_mean_{year}"]["breaks"]
    assert br[0] <= 0.7 + 1e-9 and br[-1] >= 7.3 - 1e-9
    assert "err_wind_mean_{year}" not in legends            # the error keeps its own
