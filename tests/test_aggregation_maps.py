"""The maps of the aggregation config: the buildings and the weather stations
draw the cells' Heat stress and Climate maps, the same list in the same order
with the same titles, and the buildings the cells' Pedestrian heat stress
ones (offline)."""
import pytest

from hypercadaster_ES import aggregation as agg
from hypercadaster_ES import outdoor_comfort as oc

ALIGNED = ("Heat stress", "Climate")


def _group(maps, group):
    return [m for m in maps if m.get("group") == group]


def _cell_name(cfg):
    """Building column -> the cell output averaged from it."""
    return {str(e["column"]): str(e["name"]) for e in cfg["buildings"]["columns"]
            if isinstance(e, dict) and e.get("name") and e.get("agg", "mean") == "mean"}


def test_buildings_and_stations_draw_the_cells_lists():
    cfg = agg.load_config()
    cells, names = cfg["qgis"]["maps"], _cell_name(cfg)
    for group in ALIGNED:
        want = [(m["column"], m["title"]) for m in _group(cells, group)]
        assert want, group
        buildings = [(names.get(m["column"], m["column"]), m["title"])
                     for m in _group(cfg["building_layer"]["maps"], group)]
        stations = [(m["column"], m["title"]) for m in _group(cfg["weather_stations"]["maps"], group)]
        assert buildings == want, group
        assert stations == want, group


def test_building_layer_carries_the_columns_its_maps_draw():
    cfg = agg.load_config()
    cols = set(map(str, cfg["building_layer"]["columns"]))
    for m in cfg["building_layer"]["maps"]:
        assert m["column"] in cols, m["column"]


def test_pedestrian_heat_stress_on_cells_and_buildings():
    cfg = agg.load_config()
    cells = _group(cfg["qgis"]["maps"], "Pedestrian heat stress")
    buildings = _group(cfg["building_layer"]["maps"], "Pedestrian heat stress")
    assert len(cells) == len(buildings) > 0
    for c, b in zip(cells, buildings):
        band = c["column"][len(oc.CELL_BAND_PREFIX):-len("_mean")]
        assert band in oc.BANDS
        assert b["column"] == f"oc__{band}_{{year}}" and b["legend"] == c["column"]
        assert b["title"] == c["title"].replace("summer", "summer {year}")
    assert "mean" in cfg["outdoor_comfort"]["statistics"]


def test_every_output_is_documented():
    """docs/aggregation-indicators.md names every output the config can write."""
    import os
    from hypercadaster_ES import remote_sensing, validation
    path = os.path.join(os.path.dirname(__file__), "..", "docs", "aggregation-indicators.md")
    if not os.path.exists(path):
        pytest.skip("the docs are not next to these tests (an installed package)")
    doc = open(path, encoding="utf-8").read()
    cfg = agg.load_config()
    names = [str(e["name"]) for e in cfg["buildings"]["columns"] if isinstance(e, dict)]
    names += [str(c) for c in cfg["building_layer"]["columns"]
              if not str(c).startswith(("we__", "oc__"))]       # documented by group
    import re
    for m in cfg["weather_stations"]["maps"]:
        hit = re.match(r"^(obs|err|model)_(.+)_\{year\}$", str(m["column"]))
        if hit:            # documented as obs_{k}_{year} with k in the indicators table
            assert hit.group(2) in validation.STATION_STEMS
            assert f"`{hit.group(1)}_{{k}}_{{year}}`" in doc
        else:
            names.append(str(m["column"]))
    names += [f"`{k}`" for k in validation.STATION_STEMS]
    names += [f"{s}" for s in ("n_pixels", "green_share", "cell_area_ha", "n_buildings")]
    names += [f"`{b}`" for b in oc.BANDS] + list(remote_sensing.RS_BANDS)
    missing = [n for n in names if n.strip("`") not in doc]
    assert not missing, missing
