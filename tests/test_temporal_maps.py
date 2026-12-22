"""Several years in the aggregation output: one output column per year, one
QGIS map per indicator drawn for the year of the temporal controller, and the
maps in subgroups by type (offline, synthetic frame)."""
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from hypercadaster_ES import aggregation as agg

YEARS = (2023, 2024, 2025)


def _frame(building_gdf):
    frame = building_gdf.copy()
    n = len(frame)
    for k, y in enumerate(YEARS):
        frame[f"we__heatwave_days_{y}"] = np.linspace(10, 20, n) + 10 * k
        frame[f"we__hi_max_hazardous_days_{y}"] = np.linspace(0, 3, n) + k
        frame[f"so__pct_foreign_nationality_{y}"] = 10.0 + k
    for y in (2021, 2022, 2023):                   # published with a lag
        frame[f"so__net_income_per_household_{y}"] = np.linspace(30000, 40000, n) + 500 * (y - 2021)
    frame["we__hdd_2025"] = np.linspace(900, 1000, n)
    frame["ctagg__people_per_dwelling"] = 2.0
    return frame


def test_every_year_is_aggregated(building_gdf, tmp_path, monkeypatch):
    monkeypatch.setattr(agg, "find_qgis_python", lambda *_: None)
    out = agg.aggregate_and_export(_frame(building_gdf), str(tmp_path / "o"), "t", verbose=False)
    g = out["layers"]["grid_100m"]
    for y in YEARS:
        assert {f"heatwave_days_{y}", f"hi_max_hazardous_days_{y}",
                f"foreign_residents_est_{y}"} <= set(g.columns)
    # The derived column per year: residents x that year's share (10, 12 %).
    assert g["foreign_residents_est_2025"].sum() == pytest.approx(
        1.2 * g["foreign_residents_est_2023"].sum())


def test_one_map_steps_through_the_years():
    layer = pd.DataFrame({f"heatwave_days_{y}": [1.0 + 10 * k, 5.0 + 10 * k, 9.0 + 10 * k]
                          for k, y in enumerate(YEARS)})
    layer["hdd_2025"] = [900.0, 950.0, 1000.0]
    maps = [{"column": "heatwave_days_{year}", "title": "Heatwave days {year}", "group": "Heat stress"},
            {"column": "hdd_{year}", "title": "HDD {year}", "group": "Climate"}]
    hw, hdd = agg._map_specs(layer, "grid_100m", maps, "x.gpkg", {})
    assert hw["years"] == list(YEARS) and hw["name"] == "Heatwave days [2023–2025]"
    assert hw["group"] == "Heat stress"
    # Classes over every year: the first year's low and the last one's high.
    assert hw["params"]["breaks"][0] <= 1.0 and hw["params"]["breaks"][-1] >= 29.0
    e = hw["params"]["expression"]
    assert "@map_start_time" in e and all(f'"heatwave_days_{y}"' in e for y in YEARS)
    # A single year: a plain map of it.
    assert hdd["years"] is None and hdd["name"] == "HDD 2025"
    assert hdd["params"]["expression"] == '"hdd_2025"'
    # temporal: false -> the latest year only.
    hw1, _ = agg._map_specs(layer, "grid_100m", maps, "x.gpkg", {}, {"temporal": False})
    assert hw1["years"] is None and hw1["params"]["expression"] == '"heatwave_days_2025"'


def test_animation_spans_the_years_every_map_has():
    # Income 2021-2023 (kept after 2023), climate and foreign residents 2023-2025.
    r = agg.temporal_range([[2021, 2022, 2023], None, [2023, 2024, 2025], [2022, 2023, 2024], []])
    assert r == {"start": 2023, "end": 2025}
    assert agg.temporal_range([None, []]) is None


def test_animation_window_from_the_merge_years():
    import datetime as dt
    today = dt.date(2026, 12, 22)                  # last complete year: 2025
    assert agg.temporal_window(10, 10, today=today) == {"start": 2016, "end": 2025}
    assert agg.temporal_window(3, 10, today=today) == {"start": 2016, "end": 2025}
    assert agg.temporal_window(5, None, today=today) == {"start": 2021, "end": 2025}
    assert agg.temporal_window([2019, 2020], 3, today=today) == {"start": 2019, "end": 2025}
    assert agg.temporal_window(None, 0, today=today) is None


def test_year_columns_without_data_are_left_out():
    layer = pd.DataFrame({"heatwave_days_2024": [np.nan, np.nan], "heatwave_days_2025": [1.0, 2.0]})
    (spec,) = agg._map_specs(layer, "g", [{"column": "heatwave_days_{year}"}], "x.gpkg", {})
    assert spec["years"] is None and spec["params"]["expression"] == '"heatwave_days_2025"'


@pytest.mark.skipif(agg.find_qgis_python() is None, reason="needs PyQGIS")
def test_qgis_project_is_temporal_and_grouped(building_gdf, tmp_path):
    frame = _frame(building_gdf)
    frame.attrs["temporal_range"] = {"start": 2016, "end": 2025}   # merge's 10 years
    out = agg.aggregate_and_export(frame, str(tmp_path / "q"), "t", verbose=False)
    check = f"""
from qgis.core import (Qgis, QgsApplication, QgsExpression, QgsExpressionContext,
                       QgsExpressionContextScope, QgsInterval, QgsProject,
                       QgsTemporalNavigationObject)
from qgis.PyQt.QtCore import QDate, QDateTime, QTime
a = QgsApplication([], False); a.initQgis()
p = QgsProject.instance(); p.read({out['qgis']!r})
grid = p.layerTreeRoot().findGroup('grid_100m')
subs = [c.name() for c in grid.children()]
print('SUBS', '|'.join(subs))
heat = grid.findGroup('Heat stress')
lyr = [n.layer() for n in heat.findLayers() if n.layer().name().startswith('Heatwave days')][0]
tp = lyr.temporalProperties()
print('TEMPORAL', tp.isActive(), tp.mode() == Qgis.VectorTemporalMode.RedrawLayerOnly)
r = p.timeSettings().temporalRange()
print('RANGE', r.begin().date().toString('yyyy-MM-dd'), r.end().date().toString('yyyy-MM-dd'),
      p.timeSettings().timeStepUnit() == Qgis.TemporalUnit.Years, p.timeSettings().timeStep())
nav = QgsTemporalNavigationObject()
nav.setTemporalExtents(r)
nav.setFrameDuration(QgsInterval(1, Qgis.TemporalUnit.Years))
k = nav.totalFrameCount()
print('FRAMES', k, nav.dateTimeRangeForFrameNumber(0).begin().date().year(),
      nav.dateTimeRangeForFrameNumber(k - 1).begin().date().year())
expr = lyr.renderer().classAttribute()
f = next(lyr.getFeatures("n_buildings > 0"))
vals = []
for y in (None, 2023, 2024, 2025, 2030):
    ctx = QgsExpressionContext()
    sc = QgsExpressionContextScope()
    sc.setVariable('map_start_time', None if y is None else QDateTime(QDate(y, 1, 1), QTime(0, 0)))
    ctx.appendScope(sc); ctx.setFeature(f)
    vals.append(QgsExpression(expr).evaluate(ctx))
print('VALUES', *[round(v, 3) for v in vals])
print('F', *[round(f[f'heatwave_days_{{y}}'], 3) for y in (2023, 2024, 2025)])
"""
    r = subprocess.run([agg.find_qgis_python(), "-c", check], capture_output=True, text=True,
                       env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    lines = {ln.split()[0]: ln.split(maxsplit=1)[1] for ln in r.stdout.splitlines()
             if ln.split() and ln.split()[0] in {"SUBS", "TEMPORAL", "RANGE", "FRAMES", "VALUES", "F"}}
    subs = lines["SUBS"].split("|")
    assert subs[0] == "Heat stress" and "Population and income" in subs
    assert lines["TEMPORAL"] == "True True"
    # 1 January of the first year to 1 January of the last: a step per year.
    assert lines["RANGE"] == "2016-01-01 2025-01-01 True 1.0"
    assert lines["FRAMES"] == "10 2016 2025"
    v = [float(x) for x in lines["VALUES"].split()]
    f = [float(x) for x in lines["F"].split()]
    # Off: the latest year; each year its own column; past the end: the last.
    assert v == [f[2], f[0], f[1], f[2], f[2]]
