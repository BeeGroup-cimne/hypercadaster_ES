"""Station validation helpers (offline: the AEMET and XEMA APIs are mocked)."""
import numpy as np
import pandas as pd
import pytest

from hypercadaster_ES import validation as val


def test_parsers():
    assert val._dms("412342N") == pytest.approx(41 + 23 / 60 + 42 / 3600)
    assert val._dms("0021015W") == pytest.approx(-(2 + 10 / 60 + 15 / 3600))
    assert val._num("12,3") == 12.3 and val._num("Ip") == 0.0 and np.isnan(val._num("Varias"))


def test_api_key_missing(monkeypatch):
    monkeypatch.delenv("AEMET_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="AEMET_API_KEY"):
        val.aemet_api_key()


def test_daily_download_windows_and_cache(monkeypatch, tmp_path):
    calls = []

    def fake_get(path, key, **kw):
        calls.append(path)
        start = pd.Timestamp(path.split("fechaini/")[1][:10])
        end = pd.Timestamp(path.split("fechafin/")[1][:10])
        return [{"indicativo": "0201D", "fecha": f"{d:%Y-%m-%d}", "tmax": "30,5", "tmin": "21,0",
                 "tmed": "25,8", "prec": "Ip"} for d in pd.date_range(start, end)]
    monkeypatch.setattr(val, "_aemet_get", fake_get)
    df = val.aemet_daily(str(tmp_path), 2025, key="k")
    assert len(df) == 365 and len(calls) == 25                    # 15-day windows
    assert df["tmax"].iloc[0] == 30.5 and df["prec"].iloc[0] == 0.0
    val.aemet_daily(str(tmp_path), 2025, key="k")
    assert len(calls) == 25                                        # cached
    ind = val.station_indicators(df)
    assert ind.loc[0, "tropical_nights_air"] == 365 and ind.loc[0, "hot_days"] == 365
    assert ind.loc[0, "frost_days"] == 0 and ind.loc[0, "txx"] == 30.5
    assert val.station_indicators(df.iloc[:100]).empty             # not a whole year


def test_validation_summary():
    rng = np.random.default_rng(0)
    obs = rng.normal(15, 2, 50)
    t = pd.DataFrame({"obs_tx_mean": obs})
    for i, v in enumerate(val.VARIANTS):
        t[f"{v}_tx_mean"] = obs - 1.0 + rng.normal(0, 1.0 / (i + 1), 50)
    s = val.validation_summary(t).set_index("variant")
    assert s.loc["era5_land", "bias"] == pytest.approx(-1.0, abs=0.3)
    assert s.loc["elevation_sea_city", "crmse"] < s.loc["era5_land", "crmse"]
    assert s.loc["elevation_sea_city", "r"] > s.loc["era5_land", "r"]


def test_xema_daily_monthly_queries_and_cache(monkeypatch, tmp_path):
    calls = []

    def fake_get(resource, params, **kw):
        calls.append(params["$where"])
        month = pd.Timestamp(params["$where"].split("between '")[1][:10])
        rows = []
        for d in pd.date_range(month, month + pd.offsets.MonthEnd(0)):
            n = 30 if d.day == 1 else 48                            # day 1: too few readings
            rows.append({"codi_estacio": "X4", "codi_variable": "40", "dia": f"{d:%Y-%m-%d}T00:00:00.000",
                         "vmax": "31.5", "vmin": "18.0", "n": str(n)})
            rows.append({"codi_estacio": "X4", "codi_variable": "42", "dia": f"{d:%Y-%m-%d}T00:00:00.000",
                         "vmax": "25.0", "vmin": "20.5", "n": str(n)})
        return rows
    monkeypatch.setattr(val, "_xema_get", fake_get)
    df = val.xema_daily(str(tmp_path), 2025)
    assert len(calls) == 12 and len(df) == 365 - 12
    assert (df["tmax"] == 31.5).all() and (df["tmin"] == 20.5).all()  # max of Tx, min of Tn
    val.xema_daily(str(tmp_path), 2025)
    assert len(calls) == 12                                        # cached


def test_xema_stations(monkeypatch, tmp_path):
    monkeypatch.setattr(val, "_xema_get", lambda resource, params, **kw: [
        {"codi_estacio": "X4", "nom_estacio": "Barcelona - el Raval", "nom_provincia": "Barcelona",
         "altitud": "33", "latitud": "41.3839", "longitud": "2.16775"}])
    st = val.xema_stations(str(tmp_path))
    assert st.loc[0, "provincia"] == "BARCELONA" and st.loc[0, "altitud"] == 33
    assert st.crs.to_epsg() == 4326 and st.geometry.x[0] == pytest.approx(2.16775)
    with pytest.raises(ValueError, match="xema"):
        val.station_daily(str(tmp_path), "meteocat", 2025)


def _two_networks(monkeypatch):
    import geopandas as gpd

    def stations(lon, lat, codes):
        df = pd.DataFrame({"indicativo": codes, "nombre": codes, "provincia": "BARCELONA",
                           "altitud": 10.0, "lat": lat, "lon": lon})
        return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(lon, lat), crs="EPSG:4326")
    # Six XEMA stations; AEMET's first one shares the park of XEMA's first (~200 m).
    xema = stations([2.10, 2.20, 2.30, 2.40, 2.50, 2.60], [41.4] * 6, list("ABCDEF"))
    aemet = stations([2.1024, 2.15, 2.25], [41.4, 41.5, 41.5], ["0201D", "0076", "0200E"])
    monkeypatch.setattr(val, "xema_stations", lambda *a, **k: xema)
    monkeypatch.setattr(val, "aemet_stations", lambda *a, **k: aemet)
    days = pd.date_range("2025-01-01", "2025-12-31")

    def daily(wd, source, year, key=None):
        st = xema if source == "xema" else aemet
        return pd.concat([pd.DataFrame({"indicativo": c, "fecha": days, "tmax": 25.0, "tmin": 15.0})
                          for c in st["indicativo"]], ignore_index=True)
    monkeypatch.setattr(val, "station_daily", daily)


def test_station_inventory_of_both_networks(monkeypatch):
    _two_networks(monkeypatch)
    st = val.station_inventory("wd", ["xema", "aemet"])
    assert len(st) == 9 and st.groupby("source").size().to_dict() == {"aemet": 3, "xema": 6}
    assert val.station_inventory("wd", "xema")["source"].eq("xema").all()


def test_validate_weather_with_both_networks(monkeypatch):
    from hypercadaster_ES import station_correction as sc
    from hypercadaster_ES import weather
    _two_networks(monkeypatch)
    monkeypatch.setattr(sc, "load_observations", lambda wd, years, source, key=None:
                        sc.StationObservations(
                            val.station_inventory(wd, source).assign(
                                station=lambda d: d["source"] + ":" + d["indicativo"]),
                            pd.DataFrame(columns=["station", "fecha", "tmax", "tmin"])))
    stems = {**weather.WEATHER_INDICATORS, **weather.STATION_INDICATORS}

    def fake_join(gdf, era5_dir, years, indicators, stations=None, **kw):
        # Every indicator = distance (m) from each target to the nearest station used.
        xy = gdf.geometry.centroid
        if stations is None:
            dist = np.full(len(gdf), np.inf)
        else:
            s = stations.stations.to_crs(25831).geometry
            dist = sc._distances(np.c_[xy.x, xy.y], np.c_[s.x, s.y]).min(axis=1)
        return pd.DataFrame({f"{weather.WEATHER_PREFIX}{stems[k]}_{years[0]}": dist
                             for k in indicators})
    monkeypatch.setattr(weather, "join_weather", fake_join)

    st = val.station_inventory("wd", ["xema", "aemet"])
    table = val.validate_weather("wd", 2025, st, source=["xema", "aemet"], verbose=False,
                                 cv_folds=9)
    assert len(table) == 9 and set(table["source"]) == {"xema", "aemet"}
    assert table["obs_tx_mean"].eq(25.0).all()
    # In-sample, each station is among those used; cross-validated, neither it
    # nor the other network's station in its park is.
    assert np.allclose(table["stations_tx_mean"], 0.0, atol=1.0)
    assert (table["stations_cv_tx_mean"] > 1000.0).all()
    with pytest.raises(ValueError, match="source"):
        val.validate_weather("wd", 2025, st.drop(columns="source"), source=["xema", "aemet"])
