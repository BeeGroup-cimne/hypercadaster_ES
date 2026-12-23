"""Main functions module for hypercadaster_ES.

This module provides the primary entry points for downloading and merging
Spanish cadastral data with external geographic datasets.

Main functions:
    - download(): Downloads cadastral and related geographic data
    - merge(): Merges all downloaded data into a unified GeoDataFrame
    - merge_bounding_box(): download() + merge() of every municipality of a box,
      in batches, with the satellite and climate layers joined once
"""

import os
import sys
import geopandas as gpd
from zipfile import ZipFile, BadZipFile

from hypercadaster_ES import mergers
from hypercadaster_ES import utils
from hypercadaster_ES import downloaders
from hypercadaster_ES import social
from hypercadaster_ES import remote_sensing


def _as_code_list(value, width):
    """Normalise a code selector to a list of zero-padded string codes.

    Accepts a single value or a list, of ints or strings. Every purely numeric
    code is left-zero-padded to ``width`` (province codes are 2-digit, INE and
    cadaster codes 5-digit), so ``25``/``"25"`` → ``"25"``, ``8``/``"8"`` →
    ``"08"`` and ``8019``/``"8019"`` → ``"08019"`` — the leading-zero string form
    the matching logic expects. Non-numeric codes and codes already at/over
    ``width`` are kept verbatim (``zfill`` never truncates). Returns ``None``
    unchanged.
    """
    if value is None:
        return None
    if not isinstance(value, list):
        value = [value]
    return [str(v).zfill(width) if str(v).isdigit() else str(v) for v in value]


def download(wd, province_codes=None, ine_codes=None, cadaster_codes=None,
             neighborhood_layer=True, postal_code_layer=True, census_layer=True,
             elevation_layer=True, open_data_layers=True, force=False,
             building_parts_inference=False):
    """Download every requested data layer for a geographic area into ``wd``.

    The area is selected with any combination of ``province_codes`` (2-digit),
    ``ine_codes`` (5-digit INE municipality) or ``cadaster_codes`` (cadastral
    municipality); the three are resolved to a de-duplicated set of cadastral
    codes. At least one selector must be provided. Each argument accepts a single
    string or a list.

    Parameters
    ----------
    wd : str
        Working directory. The directory tree is created if missing.
    province_codes, ine_codes, cadaster_codes : str | list[str], optional
        Area selectors (see above).
    neighborhood_layer, open_data_layers : bool, default True
        Barcelona-only layers (neighborhood/district boundaries and the
        commercial/street open-data resources); ignored for other municipalities.
    postal_code_layer : bool, default True
        Download Spanish postal-code boundaries (also required by the DEM layer).
    census_layer : bool, default True
        Download INE census-tract boundaries.
    elevation_layer : bool, default True
        Download the Digital Elevation Model raster covering the area.
    force : bool, default False
        Remove ``wd`` before downloading to force a clean re-download.
    building_parts_inference : bool, default False
        When True, also download neighbouring municipalities (200 m buffer) so
        edge buildings have complete context for later inference in ``merge()``.

    Returns
    -------
    None
        Files are written under ``wd``; nothing is returned.
    """
    if force:
        try:
            os.removedirs(wd)
        except FileNotFoundError:
            pass
    utils.create_dirs(data_dir=wd)

    # Convert inputs to a list of zero-padded string codes (accepts ints too)
    province_codes = _as_code_list(province_codes, 2)
    ine_codes = _as_code_list(ine_codes, 5)
    cadaster_codes = _as_code_list(cadaster_codes, 5)

    # Filter which geographical area to download
    all_cadaster_codes = []

    if province_codes is None and ine_codes is None and cadaster_codes is None:
        raise ValueError("At least one of the arguments must be provided: province codes (province_codes), "
                         "municipality INE codes (ine_codes), or cadaster codes (cadaster_codes)")

    # Add cadaster codes from province_codes
    if province_codes is not None:
        municipalities = utils.list_municipalities(province_codes=province_codes, echo=False)
        province_cadaster_codes = [item['name'].split("-")[0] for item in municipalities]
        all_cadaster_codes.extend(province_cadaster_codes)

    # Add cadaster codes from ine_codes
    if ine_codes is not None:
        ine_cadaster_codes = utils.ine_to_cadaster_codes(ine_codes)
        all_cadaster_codes.extend(ine_cadaster_codes)

    # Add directly provided cadaster codes
    if cadaster_codes is not None:
        all_cadaster_codes.extend(cadaster_codes)

    # Remove duplicates and set final cadaster_codes
    cadaster_codes = list(set(all_cadaster_codes))

    if not cadaster_codes:
        raise ValueError(
            "No municipalities resolved from the given selectors "
            f"(province_codes={province_codes}, ine_codes={ine_codes}). "
            "Province codes must be 2-digit (e.g. '25' or 25) and INE/cadaster "
            "codes 5-digit; check the values."
        )

    utils.log_header(f"Downloading data for "
                     f"{utils.plural(len(cadaster_codes), 'municipality', 'municipalities')}")

    # Generate derived codes
    ine_codes = utils.cadaster_to_ine_codes(cadaster_codes)
    province_codes = list(set([code[:2] for code in ine_codes]))

    # Census tracts (download early if needed for neighboring municipalities)
    if census_layer:
        downloaders.download_census_tracts(census_tracts_dir=utils.census_tracts_dir_(wd), year=2022)

    # If building parts inference is enabled, include neighboring municipalities
    if building_parts_inference:
        extended_cadaster_codes = utils.get_neighboring_cadaster_codes(
            cadaster_codes, 
            utils.census_tracts_dir_(wd),
            buffer_distance=200,  # 200m buffer to find neighbors
            include_original=True
        )
        
        # Download cadaster data for extended area
        downloaders.cadaster_downloader(cadaster_dir=utils.cadaster_dir_(wd), cadaster_codes=extended_cadaster_codes)

        # Update province codes for other downloads
        ine_codes = utils.cadaster_to_ine_codes(extended_cadaster_codes)
        province_codes = list(set([code[:2] for code in ine_codes]))
    else:
        # Download the cadaster datasets of that area
        downloaders.cadaster_downloader(cadaster_dir=utils.cadaster_dir_(wd), cadaster_codes=cadaster_codes)

    # CartoCiudad addresses (one GeoPackage per province), the address source that
    # replaces the deprecated INSPIRE Address feed and the Barcelona carrerer.
    downloaders.cartociudad_downloader(cartociudad_dir=utils.cartociudad_dir_(wd),
                                       province_codes=province_codes)

    # Districts and neighborhoods definition are only available for the city of Barcelona
    if '08019' in ine_codes or '08900' in cadaster_codes and neighborhood_layer:
        downloaders.download_file(dir=utils.districts_dir_(wd),
                                  url="https://opendata-ajuntament.barcelona.cat/data/dataset/808daafa-d9ce-48c0-"
                                      "925a-fa5afdb1ed41/resource/576bc645-9481-4bc4-b8bf-f5972c20df3f/download",
                                  file="districts.csv")
        downloaders.download_file(dir=utils.neighborhoods_dir_(wd),
                                  url="https://opendata-ajuntament.barcelona.cat/data/dataset/808daafa-d9ce-48c0-"
                                      "925a-fa5afdb1ed41/resource/b21fa550-56ea-4f4c-9adc-b8009381896e/download",
                                  file="neighbourhoods.csv")

    # Postal codes
    if postal_code_layer or elevation_layer:
        downloaders.download_postal_codes(postal_codes_dir=utils.postal_codes_dir_(wd), province_codes=province_codes)

    # Digital Elevation Model layer
    if elevation_layer:
        postal_codes_gdf = gpd.read_file(f"{utils.postal_codes_dir_(wd)}/postal_codes.geojson")
        postal_codes_gdf = gpd.GeoDataFrame(postal_codes_gdf, geometry='geometry', crs='EPSG:4326')
        bbox_postal_code = utils.get_bbox(gdf = postal_codes_gdf)
        downloaders.download_DEM_raster(raster_dir=utils.DEM_raster_dir_(wd), bbox=bbox_postal_code)

    # Census tracts and districts (if not already downloaded)
    if census_layer and not building_parts_inference:
        downloaders.download_census_tracts(census_tracts_dir=utils.census_tracts_dir_(wd), year=2022)

    # OpenDataBarcelona
    if '08019' in ine_codes or '08900' in cadaster_codes and open_data_layers:
        downloaders.download_file(dir=utils.open_data_dir_(wd),
                                  url="https://opendata-ajuntament.barcelona.cat/data/dataset/3dc277bf-ff89-4b49-8f"
                                      "29-48a1122bb813/resource/2e123ea9-1819-46cf-a545-be61151fa97d/download",
                                  file="barcelona_establishments.csv")
        downloaders.download_file(dir=utils.open_data_dir_(wd),
                                  url="https://opendata-ajuntament.barcelona.cat/data/dataset/fe177673-0f83-42e7-b3"
                                      "5a-ddea901be8bc/resource/99764d55-b1be-4281-b822-4277442cc721/download/22093"
                                      "0_censcomercialbcn_opendata_2022_v10_mod.csv",
                                  file="barcelona_ground_premises.csv")
        # DEPRECATED: the Barcelona carrerer (street/address register) download is
        # superseded by CartoCiudad (cartociudad_downloader above), which provides
        # nationwide address points. Kept commented for reference.
        # _od = utils.open_data_dir_(wd)
        # _carrerer_gpkg = f"{_od}/barcelona_carrerer.gpkg"
        # if not os.path.exists(_carrerer_gpkg):
        #     _carrerer_dl = f"{_od}/barcelona_carrerer.zip"
        #     downloaders.download_file(
        #         dir=_od,
        #         url="https://opendata-ajuntament.barcelona.cat/data/dataset/6b5cfa7b-1d8d-45f0-990a-"
        #             "d1844d43ffd1/resource/26c6be33-44f5-4596-8a29-7ac152546ca7/download",
        #         file="barcelona_carrerer.zip")
        #     if os.path.exists(_carrerer_dl):
        #         try:
        #             with ZipFile(_carrerer_dl, 'r') as zip:
        #                 zip.extractall(_od)
        #             os.rename(f"{_od}/Adreces_elementals.gpkg", _carrerer_gpkg)
        #         except BadZipFile:
        #             # Not a zip — the download is the GeoPackage itself.
        #             os.rename(_carrerer_dl, _carrerer_gpkg)
        #         finally:
        #             if os.path.exists(_carrerer_dl):
        #                 os.remove(_carrerer_dl)
        #     else:
        #         sys.stderr.write(
        #             "Warning: could not download barcelona_carrerer; "
        #             "open-data street register will be unavailable\n")


def _weather_stations(wd, gdf, which, years, bbox=None):
    """The station observations for ``merge``'s weather station correction
    (``None`` when off or unavailable)."""
    if which is False or which is None or gdf is None or len(gdf) == 0:
        return None
    from hypercadaster_ES import station_correction, weather
    if bbox is None:
        bbox = list(gpd.GeoSeries(gdf.geometry, crs=gdf.crs).to_crs(4326).total_bounds)
    source = "auto" if which is True else which
    return station_correction.load_observations(
        wd, weather._resolve_weather_years(years), bounds=bbox, source=source)


def _heatwave_kwargs(wd, gdf, station_which, rs_year, rs_months, bbox, elevation=True, sea=True):
    """:func:`weather.point_weather` arguments for the satellite layer's
    heatwave days (the weather layer's corrections, without the city), with
    the stations of the satellite summer's year."""
    year = remote_sensing.resolve_year(rs_year, rs_months)
    return dict(era5_dir=utils.weather_era5_dir_(wd),
                dem_dir=utils.DEM_raster_dir_(wd) if elevation else None,
                census_dir=utils.census_tracts_dir_(wd) if sea else None,
                stations=_weather_stations(wd, gdf, station_which, [year], bbox))


def _join_station_layer(wd, gdf, stations, bbox, join_kwargs):
    """``gdf.attrs["weather_stations"]``: the stations the climate layer was
    aligned to, modelled as buildings (:func:`validation.station_layer`)."""
    from hypercadaster_ES import validation
    if stations is None or not gdf.attrs.get("weather_stations_used"):
        return
    try:
        with utils.stage_timer("merge(): weather station layer"):
            layer = validation.station_layer(gdf, wd, stations, bbox=bbox, **join_kwargs)
    except Exception as e:  # noqa: BLE001 - the station layer is an extra
        utils.log_detail(f"weather: no station layer ({type(e).__name__}: {e})")
        return
    if layer is not None:
        gdf.attrs["weather_stations"] = validation.station_layer_to_attrs(layer)
        utils.log_detail(f"weather: {len(layer)} stations modelled for the station layer")

def merge(wd, province_codes=None, ine_codes=None, cadaster_codes=None,
          neighborhood_layer=True, postal_code_layer=True, census_layer=True, elevations_layer=True,
          open_data_layers=True, building_parts_inference=False, building_parts_plots=False,
          plot_zones_ratio=0.01, use_CAT_files=False, CAT_files_rel_dir="CAT_files",
          pois_layer=False, sociodemographic_layer=False,
          social_ES_layer=False, social_ES_years=5, social_ES_datasets=None,
          social_ES_ec_variables=social.EC_SELECTED_VARIABLES,
          census_tract_aggregations=True,
          weather_layer=False, weather_years=5, weather_indicators=None,
          weather_hdd_base=18.0, weather_cdd_base=21.0, weather_bbox=None,
          weather_elevation_correction=True, weather_sea_correction=True,
          weather_urban_correction=True, weather_station_correction="auto",
          weather_station_layer=True,
          remote_sensing_layer=False, remote_sensing_year=None,
          remote_sensing_months=(6, 8), remote_sensing_buffers=(100,),
          remote_sensing_lst_model=False, remote_sensing_lst_model_years=5,
          remote_sensing_lst_fusion=False, remote_sensing_bbox=None,
          outdoor_comfort_layer=False, outdoor_comfort_year=None, outdoor_comfort_months=(6, 8),
          outdoor_comfort_kwargs=None,
          floor_height=3.0, ground_floor_height=5.0, num_workers=-1,
          force_update=False, cleanup_shards=True, verbose="simple"):
    """Merge the downloaded cadastral and contextual layers into one GeoDataFrame.

    This is the primary entry point. It reads the data that :func:`download`
    placed under ``wd``, joins the cadastral buildings/addresses/parcels with the
    requested contextual layers (census, postal codes, neighborhoods, elevation,
    sociodemographics, POIs), optionally runs the geometric **building-parts
    inference**, persists everything to the central DuckDB
    (``{wd}/results/building_results.duckdb``) and returns the assembled frame.

    The layer/selector arguments should mirror the ones passed to
    :func:`download` — ``merge`` reads local files and does not download; a layer
    enabled here but not downloaded will fail or be skipped.

    Geographic selection (``province_codes`` / ``ine_codes`` / ``cadaster_codes``)
    works exactly as in :func:`download`: any combination is accepted, each takes
    a string or list, and at least one is required.

    Parameters
    ----------
    wd : str
        Working directory previously populated by :func:`download`. The results
        DuckDB is written under ``{wd}/results``.
    province_codes, ine_codes, cadaster_codes : str | list[str], optional
        Area selectors, resolved and de-duplicated to cadastral codes. At least
        one must be given.
    neighborhood_layer : bool, default True
        Join Barcelona neighborhood/district boundaries (``neighborhood_name``,
        ``district_name``). **Barcelona-only** — set ``False`` for any other
        municipality or the join raises (no neighbourhoods file).
    postal_code_layer : bool, default True
        Join the Spanish postal code (``postal_code``) each building falls in.
    census_layer : bool, default True
        Join INE census-tract identifiers (``census_tract_code``, ``district_code``).
        Required for ``sociodemographic_layer``.
    elevations_layer : bool, default True
        Sample the DEM to add ground ``elevation`` (m). Note the trailing "s":
        this is ``elevations_layer`` here, whereas :func:`download` uses
        ``elevation_layer``.
    open_data_layers : bool, default True
        Enrich addresses and add ground-floor commercial-premises indicators from
        Barcelona open data. **Barcelona-only**; set ``False`` elsewhere.
    building_parts_inference : bool, default False
        Run the geometric inference engine (floor footprints, adiabatic/party/
        main-façade walls, patios, orientation, street relationships, shadows),
        adding the ``br__*`` columns and populating ``br_results`` / ``sbr_results``.
        Computationally and memory intensive, and **limited to a single
        municipality** (raises if more than one is selected). Heavy BLOB columns
        (shadows/terrain/wall segments) are excluded from the returned frame —
        fetch them with :func:`hypercadaster_ES.utils.get_heavy_columns_for_building`.
    building_parts_plots : bool, default False
        Emit per-zone diagnostic plots during inference. Single municipality only.
    plot_zones_ratio : float, default 0.01
        Fraction (0–1) of cadastral zones to plot when ``building_parts_plots``
        is enabled (0.01 = 1 % of zones).
    use_CAT_files : bool, default False
        Use the official cadastral **CAT** files for detailed per-space use-type
        classification and areas. The CAT files must be present under
        ``{wd}/{CAT_files_rel_dir}`` (downloaded manually). Adds the
        ``building_area_*`` and space-breakdown columns.
    CAT_files_rel_dir : str, default "CAT_files"
        Directory (relative to ``wd``) holding the CAT files.
    pois_layer : bool, default False
        Attach OpenStreetMap POI indicators per building for the groups
        ``amenity``, ``emergency``, ``healthcare``, ``leisure``, ``office``,
        ``shop`` and ``tourism``. For each group (and subgroup) it adds, with
        ``{p}`` = ``poi__{group}[_{subgroup}]`` (``poi__`` namespace prefix,
        snake_case group/subgroup):

        - ``{p}_count`` — POIs located on the building footprint
        - ``{p}_ids``   — their OSM identifiers
        - ``{p}_100m`` / ``{p}_250m`` / ``{p}_500m`` / ``{p}_1000m`` / ``{p}_1500m``
          — POI counts within that radius of the building centroid

        Raw OSM query results are cached under the ``os_maps`` directory so
        re-runs skip the network.
    sociodemographic_layer : bool, default False
        Join INE 2021 census-tract sociodemographic indicators (mean age,
        share over 64 / under 16, average household size, total households) as
        ``br__population_*`` / ``br__*_household*`` columns. Requires
        ``census_layer=True`` (needs ``census_tract_code``); degrades gracefully to a
        no-op if the source is unavailable.
    social_ES_layer : bool, default False
        Join INE socioeconomic indicators from the ``social_ES`` package onto
        every building, each dataset at its finest geographic level (census
        tract → district → municipality → province, using the codes added by
        ``census_layer``). Adds ``so__{indicator}_{year}`` columns (``so__``
        namespace prefix, snake_case indicator, year as suffix)
        for the most recent ``social_ES_years`` years of the income atlas,
        population census, education/employment census, 2021 dwellings census,
        the empty & secondary dwellings series (2001/2011/2021), rental &
        housing price indices, and district electricity consumption. Every
        indicator comes from a single dataset — the curated maps do not overlap.
        Runs **before** the POI join. Requires ``census_layer=True``;
        ``social_ES`` (≥ 1.0.3) caches the whole-Spain source files under
        ``{wd}/INE`` on first use (a slow one-off download).
        See :mod:`hypercadaster_ES.social` for the curated indicator set.
    social_ES_years : int, default 5
        Number of most-recent years to keep per ``social_ES`` dataset.
    social_ES_datasets : sequence[str], optional
        Subset of the ``social_ES`` datasets to include; default is all of
        :data:`hypercadaster_ES.social.ALL_DATASETS` (``"atlas"``,
        ``"population"``, ``"education"``, ``"dwellings"``,
        ``"empty_dwellings"``, ``"rental"``, ``"price"``,
        ``"electricity"``), plus the per-building **Essential Characteristics**
        downscaling (``"essential_characteristics"`` →
        :data:`hypercadaster_ES.social.ESSENTIAL_CHARACTERISTICS`, adding
        ``ec__*`` proportion columns) which is additionally gated on
        ``use_CAT_files=True``. That dataset is included when
        ``social_ES_datasets`` is ``None`` (and ``use_CAT_files=True``) or when it
        explicitly lists ``"essential_characteristics"``; requesting it without
        ``use_CAT_files`` skips it with a warning.
    social_ES_ec_variables : sequence[str] or None, default
        :data:`hypercadaster_ES.social.EC_SELECTED_VARIABLES`
        Which **Essential Characteristics** survey variables to keep, named as
        ``social_ES`` names them (the part of an ``ec__{variable}~{class}`` column
        left of the ``~``). The default is the curated 27 that add something the
        ``so__`` census layer and the cadaster do not already carry; ``None`` keeps
        all ~70 of them (~256 columns).
    census_tract_aggregations : bool, default True
        Aggregate the frame by census tract and write the result onto every
        building as ``ctagg__*`` — the tract's building/dwelling counts, its
        summed residential floor area, and the occupancy densities
        (``ctagg__people_per_m2``, ``ctagg__people_per_dwelling``) the energy
        simulations need. Those densities are a property of the whole tract, so
        computing them here — while the whole frame is in hand — is what lets a
        single-building frame be simulated on its own later. Runs after the
        social layer (it reads ``so__population_{year}``) and degrades to a no-op
        without ``census_tract_code`` or the CAT ``br__building_spaces_*``
        columns. See :func:`hypercadaster_ES.mergers.join_census_tract_aggregations`.
    weather_layer : bool, default False
        Join annually-aggregated ERA5-Land climate indicators onto every
        building. Each building is snapped to the nearest 0.1° ERA5-Land cell
        with data (coastal buildings fall back to the closest inland cell), and
        the per-cell annual statistics are added as ``we__{indicator}_{year}``
        columns (``we__`` namespace prefix, snake_case indicator) for each
        requested year: ``hdd`` / ``cdd`` (heating/cooling
        degree days), ``precipitation`` (mm), ``ghi`` (kWh/m²),
        ``air_temperature_mean`` / ``_min`` / ``_max`` (°C),
        ``relative_humidity_mean`` (%) and ``wind_speed_mean`` (m/s). Uses
        :mod:`hypercadaster_ES.weather`; the ERA5-Land data is cached under
        ``{wd}/weather/era5land`` on first use (a one-off download requiring a
        configured ``~/.cdsapirc``). For a **single municipality** only the one
        ERA5-Land point nearest the municipality centroid is downloaded (the
        timeseries endpoint); for several municipalities the province-wide grid
        is used. Runs **before** the POI join.
    weather_years : int | sequence[int], default 5
        Number of most-recent **complete** calendar years to include (the last
        complete year is the previous one relative to today, since ERA5-Land
        trails real time), or an explicit list of years (e.g. ``[2021, 2022]``).
    weather_indicators : sequence[str], optional
        Subset of the weather indicator stems to keep (see
        :data:`hypercadaster_ES.weather.WEATHER_INDICATORS`); default is all.
    weather_hdd_base : float, default 18.0
        Base temperature (°C) for the heating-degree-day sum.
    weather_cdd_base : float, default 21.0
        Base temperature (°C) for the cooling-degree-day sum.
    weather_bbox : sequence[float], optional
        Predefined WGS84 bounding box ``[min_lon, min_lat, max_lon, max_lat]``
        (same order as :func:`hypercadaster_ES.utils.get_ine_codes_from_bounding_box`)
        over which to download the ERA5-Land weather grid, instead of deriving
        the extent from the buildings. When given, the weather layer always uses
        the grid (the single-municipality point download is skipped).
    weather_elevation_correction : bool, default True
        Bring each ERA5-Land grid point to the building's ground elevation
        before the bilinear interpolation (temperature -6.5 K/km, dew point
        -2 K/km, indicators recomputed; ``weather.join_weather``). Needs the
        buildings' ``elevation`` (``elevations_layer=True``) and the DEM tiles.
    weather_sea_correction : bool, default True
        Correct each ERA5-Land grid point for the building's distance to the
        sea: the coastline comes from the census tracts and ERA5-Land's sea
        cells, and the effect on air temperature and dew point (cooler summer
        afternoons, milder nights by the sea) is estimated from the grid itself,
        by month and local hour (``weather.estimate_gradients``).
    weather_urban_correction : bool, default True
        Add the urban heat island, which ERA5-Land (no towns) lacks: each
        building's night land surface temperature excess over the same place
        without buildings (``microclimate.night_lst_excess``, from the MODIS
        day/night fusion), scaled day by day with the weather factor of
        Theeuwes et al. (2017) and kept at a tenth by day; adds
        ``we__urban_heat_island_night_{year}`` and ``rs__lst_night_excess``.
        Needs ``remote_sensing_lst_fusion=True`` (the weather is then joined
        after the satellite layer).
    weather_station_correction : {"auto", "xema", "aemet"}, a list of them, or bool, default "auto"
        Align the climate to the weather stations of the area
        (``station_correction``): their daily max / min errors are kriged into
        a daily correction of every ERA5-Land grid point (which widens
        ERA5-Land's too flat day), and what each station still differs by is
        added to the buildings within ~1.5 km. ``"auto"``: the Servei
        Meteorològic de Catalunya's XEMA stations in Catalonia (no key) plus
        AEMET where ``AEMET_API_KEY`` is set, together where both apply;
        ``False``: off. Station data are cached under
        ``{wd}/weather/{xema|aemet}``.
    weather_station_layer : bool, default True
        With the station correction, also model the stations it used as
        buildings (:func:`validation.station_layer`: the climate indicators
        where each station stands, its observed indicators and its remaining
        offset), kept in ``gdf.attrs["weather_stations"]``; the aggregation
        export writes them as a point layer (``weather_stations``).
    remote_sensing_layer : bool, default False
        Join satellite surface indicators onto every building: the season's
        median NDVI (Sentinel-2 L2A, 10 m) and land surface temperature (Landsat
        8/9 Collection 2 Level-2, °C), fetched through ``greenshadow`` (optional
        dependency: ``pip install 'hypercadaster_ES[remote_sensing]'``) onto
        one co-registered 10 m raster per municipality, cached under
        ``{wd}/remote_sensing``. Adds ``rs__ndvi_{year}`` / ``rs__lst_{year}``
        (footprint mean) and, per buffer ``b``, ``rs__ndvi_{b}m_{year}``,
        ``rs__lst_{b}m_{year}`` and ``rs__green_share_{b}m_{year}`` (share of
        pixels with NDVI >= 0.3 within ``b`` m). The same raster aggregates to a
        grid, H3 or a street network with
        :mod:`hypercadaster_ES.remote_sensing`. Runs **before** the POI join;
        skipped with a warning when greenshadow is missing.
    remote_sensing_year : int, optional
        Season year; default the latest season whose scenes are all published.
    remote_sensing_months : (int, int), default (6, 8)
        First and last month of the season (June-August).
    remote_sensing_buffers : sequence[float], default (100,)
        Radii (m) around each building for the neighbourhood indicators.
    remote_sensing_lst_model : bool, default False
        Also fit the per-pixel land-surface-temperature model at the Landsat
        overpass (:mod:`hypercadaster_ES.lst_model`: every clear Landsat date of
        the training years against the ERA5-Land weather at its acquisition
        minute) and add ``rs__lst_model_{season,heatwave,hottest}_{year}``: the
        predicted ~12:40 (local summer time) LST averaged over the season, over
        its heatwave days and on its hottest day. Needs greenshadow >= 1.3.0 and
        CDS credentials; cached under ``{wd}/remote_sensing``.
    remote_sensing_lst_model_years : int | sequence[int], default 5
        Training years of the LST model (and of the MODIS fusion).
    remote_sensing_lst_fusion : bool, default False
        Also predict the LST in the afternoon (~15:45), the evening (~23:15) and
        the night (~04:50, local summer time) from MODIS day/night observations
        (:mod:`hypercadaster_ES.lst_fusion`: a 1 km ERA5-Land-driven model per
        pass, sharpened to 10 m with the overpass LST, NDVI and the cadastral
        built fraction) and add
        ``rs__lst_{afternoon,evening,night}_{season,heatwave,hottest}_{year}``.
        Implies ``remote_sensing_lst_model``; masked to the municipality. Needs
        greenshadow >= 1.4.0 (cached MODIS years).
    remote_sensing_bbox : sequence[float], optional
        WGS84 ``[min_lon, min_lat, max_lon, max_lat]``: one satellite raster (and
        LST model / fusion) over this box for all the municipalities of the call,
        instead of one per municipality. When a box is processed in several
        ``merge`` calls (batches), leave the layer off in them and run
        :func:`hypercadaster_ES.remote_sensing.join_remote_sensing` once on the
        gathered frame with ``bbox=``, as :func:`merge_bounding_box` does.
    outdoor_comfort_layer : bool | str, default False
        Pedestrian heat stress in front of every building
        (:mod:`hypercadaster_ES.outdoor_comfort`; Catalonia only, from the ICGC
        LiDAR): the mean radiant temperature, UTCI and heat-stress hours a
        pedestrian meets at 1.1 m over ``outdoor_comfort_months`` of
        ``outdoor_comfort_year``, as ``oc__{band}_{year}`` (the street space
        within 20 m nearer to the building than to any other). Only by
        municipality (``cadaster_codes``): :func:`merge_bounding_box` leaves
        it out. ``True``: computed for the Catalan municipalities (resumed
        where it stopped): the LiDAR terrain is greenshadow's own run of the
        municipality in greenshadow's working directory
        (``outdoor_comfort_kwargs``: ``greenshadow_wd``, default
        ``$HC_GREENSHADOW_WD``; ``greenshadow_python``, default
        ``$HC_GREENSHADOW_PYTHON``), reused when it is there, then the
        pedestrians' views, sun and comfort (~2 h for Barcelona; under
        ``{wd}/outdoor_comfort/{cadaster_code}``); ``"available"``: only joined
        where it was computed before. Outside Catalonia it is skipped (logged).
        The aggregation export of the municipality draws it on the cells and
        keeps its rasters (:func:`hypercadaster_ES.aggregation.export_merged`).
        Needs ``pip install 'hypercadaster_ES[outdoor_comfort]'``.
    outdoor_comfort_year : int, optional
        Year of the summer; default the last complete calendar year (the last
        of the weather layer's).
    outdoor_comfort_months : (int, int), default (6, 8)
        First and last month (June-August).
    outdoor_comfort_kwargs : dict, optional
        More arguments of
        :func:`hypercadaster_ES.outdoor_comfort.outdoor_comfort_for_area`
        (``workers``, ``point_step_m``, ``laz_dir``...).
    floor_height : float, default 3.0
        Assumed above-ground storey height (m) used by the inference geometry.
    ground_floor_height : float, default 5.0
        Assumed ground-floor height (m) used by the inference geometry.
    num_workers : int, default -1
        Parallel worker processes for the inference (``-1`` = all cores).
    force_update : bool, default False
        Recompute and overwrite cached DuckDB tables instead of reusing existing
        (already-processed zones are otherwise skipped on re-runs). Note this does
        **not** re-read/re-aggregate the CAT files: with ``use_CAT_files=True`` the
        parsed per-space table (``cat_building_spaces``) and the expensive
        per-building ``br__*`` aggregates (``cat_building_attributes``, the
        dominant cost of a CAT merge) are cached in the central DuckDB keyed by
        ``cadaster_code`` and reused on every run. Like the raw ``.CAT``→parquet
        cache, they are pure functions of the static CAT files. To force a CAT
        re-parse/re-aggregate (e.g. after replacing the CAT files), clear them
        with :func:`hypercadaster_ES.utils.clear_cat_cache`.
    cleanup_shards : bool, default True
        Delete the per-zone shard DuckDB files after ingesting them into the
        central database.
    verbose : str, default "simple"
        Logging verbosity. ``"simple"`` suppresses the per-stage
        ``[stage +… | RSS …]`` markers and per-municipality progress logs
        (``assign_building_zones``/``join_other_constructions``); ``"full"``
        shows them.

    Returns
    -------
    geopandas.GeoDataFrame
        The merged building-level data (CRS ``EPSG:25831`` for the mainland).
        Contents depend on the flags above: contextual columns for the enabled
        layers, ``br__*`` inference columns when ``building_parts_inference`` is
        set (minus the heavy BLOB columns). Addresses are always compacted to one
        row per parcel with list-valued address columns (e.g. ``street_name`` is a
        list of the parcel's addresses). The same data is also persisted to the
        ``buildings`` table of the central DuckDB. ``gdf.attrs["temporal_range"]``
        holds the years the climate and socioeconomic layers cover (``{"start",
        "end"}``, :func:`hypercadaster_ES.aggregation.temporal_window` of
        ``weather_years`` and ``social_ES_years``), which the aggregation's QGIS
        temporal controller steps through.

    Raises
    ------
    ValueError
        If no geographic selector is given, or if ``building_parts_inference`` /
        ``building_parts_plots`` is requested for more than one municipality.

    See Also
    --------
    download : Fetch the layers this function consumes.
    hypercadaster_ES.utils.get_heavy_columns_for_building :
        Retrieve the heavy shadow/terrain columns excluded from the output.

    Examples
    --------
    >>> import hypercadaster_ES as hc
    >>> hc.download("./data", cadaster_codes=["08900"])
    >>> gdf = hc.merge("./data", cadaster_codes=["08900"],
    ...                 building_parts_inference=True)
    """
    # Logging verbosity: "simple" (default) hides the per-stage [stage | RSS]
    # markers and per-municipality progress logs; "full" shows them.
    utils.set_verbose(verbose)

    # Convert inputs to a list of zero-padded string codes (accepts ints too)
    province_codes = _as_code_list(province_codes, 2)
    ine_codes = _as_code_list(ine_codes, 5)
    cadaster_codes = _as_code_list(cadaster_codes, 5)

    # Filter which geographical area to download
    all_cadaster_codes = []

    if province_codes is None and ine_codes is None and cadaster_codes is None:
        raise ValueError("At least one of the arguments must be provided: province codes (province_codes), "
                         "municipality INE codes (ine_codes), or cadaster codes (cadaster_codes)")

    # Add cadaster codes from province_codes
    if province_codes is not None:
        municipalities = utils.list_municipalities(province_codes=province_codes, echo=False)
        province_cadaster_codes = [item['name'].split("-")[0] for item in municipalities]
        all_cadaster_codes.extend(province_cadaster_codes)

    # Add cadaster codes from ine_codes
    if ine_codes is not None:
        ine_cadaster_codes = utils.ine_to_cadaster_codes(ine_codes)
        all_cadaster_codes.extend(ine_cadaster_codes)

    # Add directly provided cadaster codes
    if cadaster_codes is not None:
        all_cadaster_codes.extend(cadaster_codes)

    # Remove duplicates and set final cadaster_codes
    cadaster_codes = list(set(all_cadaster_codes))

    if not cadaster_codes:
        raise ValueError(
            "No municipalities resolved from the given selectors "
            f"(province_codes={province_codes}, ine_codes={ine_codes}). "
            "Province codes must be 2-digit (e.g. '25' or 25) and INE/cadaster "
            "codes 5-digit; check the values."
        )

    # Validate building analysis constraints
    if (building_parts_inference or building_parts_plots) and len(cadaster_codes) > 1:
        raise ValueError(
            f"Building parts inference and plots are computationally intensive and can only be enabled "
            f"for single municipality processing. Found {len(cadaster_codes)} municipalities: {cadaster_codes}. "
            f"Please process municipalities individually when using building_parts_inference=True or "
            f"building_parts_plots=True."
        )

    utils.log_header(f"Merging municipality {cadaster_codes[0]}" if len(cadaster_codes) == 1
                     else f"Merging {len(cadaster_codes)} municipalities")
    utils.stage_log("merge(): starting join_cadaster_data (addresses + building inference)")
    gdf = mergers.join_cadaster_data(
        cadaster_dir=utils.cadaster_dir_(wd),
        census_tracts_dir=utils.census_tracts_dir_(wd),
        DEM_raster_dir=utils.DEM_raster_dir_(wd),
        cadaster_codes=cadaster_codes,
        results_dir=utils.results_dir_(wd),
        open_street_dir=utils.open_street_dir_(wd),
        cartociudad_dir=utils.cartociudad_dir_(wd),
        building_parts_inference=building_parts_inference,
        use_CAT_files=use_CAT_files,
        building_parts_plots=building_parts_plots,
        plot_zones_ratio=plot_zones_ratio,
        open_data_layers=open_data_layers,
        open_data_layers_dir=utils.open_data_dir_(wd),
        CAT_files_dir=f"{wd}/{CAT_files_rel_dir}",
        floor_height=floor_height,
        ground_floor_height=ground_floor_height,
        num_workers=num_workers,
        force_update=force_update,
        cleanup_shards=cleanup_shards,
    )

    utils.stage_log(f"merge(): join_cadaster_data done -> {len(gdf)} rows")
    if census_layer:
        with utils.stage_timer("merge(): join_by_census_tracts"):
            gdf = mergers.join_by_census_tracts(
                gdf = gdf,
                census_tract_dir=utils.census_tracts_dir_(wd))
    if sociodemographic_layer:
        with utils.stage_timer("merge(): join_sociodemographics"):
            gdf = mergers.join_sociodemographics(gdf=gdf, wd=wd)
    if neighborhood_layer:
        with utils.stage_timer("merge(): join_by_neighbourhoods"):
            gdf = mergers.join_by_neighbourhoods(
                gdf = gdf,
                neighbourhoods_dir=utils.neighborhoods_dir_(wd))
    if postal_code_layer:
        with utils.stage_timer("merge(): join_by_postal_codes"):
            gdf = mergers.join_by_postal_codes(
                gdf = gdf,
                postal_codes_dir=utils.postal_codes_dir_(wd))
    if elevations_layer:
        with utils.stage_timer("merge(): join_DEM_raster"):
            gdf = mergers.join_DEM_raster(
                gdf = gdf,
                raster_dir = utils.DEM_raster_dir_(wd))
    if "index" in gdf.columns:
        gdf.drop("index", axis=1, inplace=True)

    # columns that have dicts, lists, or bytearrays (BLOB geometry data)
    with utils.stage_timer("merge(): detect unhashable columns + drop_duplicates"):
        cols_with_unhashable = [c for c in gdf.columns
                           if gdf[c].apply(lambda v: isinstance(v, (dict, list, bytearray))).any()]

        subset = [c for c in gdf.columns if c not in cols_with_unhashable + ['geometry']]
        gdf = gdf.drop_duplicates(subset=subset, keep='first')

    # Addresses are always compacted to one row per parcel (building_reference),
    # with the per-address columns collapsed into lists of possible addresses.
    if 'building_reference' in gdf.columns:
        building_counts = gdf['building_reference'].value_counts()
        buildings_with_multiple_addresses = building_counts[building_counts > 1]
        with utils.stage_timer(
            f"merge(): compact_addresses "
            f"({len(buildings_with_multiple_addresses)} multi-address buildings)"
        ):
            gdf = utils.compact_addresses(
                gdf,
                building_reference_col='building_reference'
            )

        # Match each building space's CAT postal address to the closest of the
        # parcel's compacted addresses (no-op when inference is disabled): keeps the
        # CAT value as br__building_spaces_postal_address_from_CAT_file, replaces
        # br__building_spaces_postal_address with the matched parcel address, and
        # sets br__building_spaces_postal_address_location to its point.
        gdf = utils.match_building_space_postal_addresses(gdf)

        # Public-facing names for the compacted postal-address columns.
        gdf = gdf.rename(columns={
            'street_full_labels': 'postal_addresses_with_extensions',
            'street_full_clean': 'postal_addresses_clean',
            'address_location': 'postal_addresses_location',
        })

    if social_ES_layer:
        with utils.stage_timer("merge(): join_social_ES"):
            gdf = social.join_social_ES(
                gdf=gdf,
                wd=wd,
                n_years=social_ES_years,
                datasets=social_ES_datasets,
                use_CAT_files=use_CAT_files,
                ec_variables=social_ES_ec_variables,
                verbose=(verbose == "full"),
            )

    # After the social layer (needs so__population_{year}) and before the heavy
    # POI/weather joins: aggregate the frame by census tract so every building
    # carries its tract's occupancy context and can later be simulated alone.
    if census_tract_aggregations:
        with utils.stage_timer("merge(): join_census_tract_aggregations"):
            gdf = mergers.join_census_tract_aggregations(
                gdf=gdf, verbose=(verbose == "full"))

    if remote_sensing_layer:
        with utils.stage_timer("merge(): join_remote_sensing"):
            gdf = remote_sensing.join_remote_sensing(
                gdf=gdf,
                rs_dir=utils.remote_sensing_dir_(wd),
                year=remote_sensing_year,
                months=remote_sensing_months,
                buffers=remote_sensing_buffers,
                update=force_update,
                lst_model=remote_sensing_lst_model,
                lst_model_years=remote_sensing_lst_model_years,
                lst_fusion=remote_sensing_lst_fusion,
                cadaster_dir=utils.cadaster_dir_(wd),
                bbox=remote_sensing_bbox,
                era5_dir=utils.weather_era5_dir_(wd),
                # The heatwave days of the LST products: the weather layer's.
                heatwave=(_heatwave_kwargs(wd, gdf, weather_station_correction,
                                           remote_sensing_year, remote_sensing_months,
                                           weather_bbox, weather_elevation_correction,
                                           weather_sea_correction)
                          if weather_layer and (remote_sensing_lst_model or remote_sensing_lst_fusion)
                          else None),
                verbose=(verbose == "full"),
            )

    # After the satellite layer: the urban heat island reads its night LST.
    if weather_layer:
        with utils.stage_timer("merge(): join_weather"):
            from hypercadaster_ES import weather
            stations = _weather_stations(wd, gdf, weather_station_correction, weather_years,
                                         weather_bbox)
            wkw = dict(
                years=weather_years,
                indicators=weather_indicators,
                hdd_base=weather_hdd_base,
                cdd_base=weather_cdd_base,
                update=force_update,
                dem_dir=(utils.DEM_raster_dir_(wd) if weather_elevation_correction else None),
                census_dir=(utils.census_tracts_dir_(wd) if weather_sea_correction else None),
                lst_rasters=(remote_sensing.lst_fusion_paths(
                    utils.remote_sensing_dir_(wd), cadaster_codes, remote_sensing_year,
                    remote_sensing_months, bbox=remote_sensing_bbox)
                    if (weather_urban_correction and remote_sensing_layer
                        and remote_sensing_lst_fusion) else None),
            )
            gdf = weather.join_weather(
                gdf=gdf,
                era5_dir=utils.weather_era5_dir_(wd),
                bbox=weather_bbox,
                # Single municipality: fetch only the nearest ERA5-Land point
                # (timeseries endpoint) instead of the whole province grid. Ignored
                # when weather_bbox is set (a box always uses the grid).
                use_point_location=(len(cadaster_codes) == 1),
                stations=stations,
                verbose=(verbose == "full"),
                **wkw,
            )
            if weather_station_layer:
                _join_station_layer(wd, gdf, stations, weather_bbox, wkw)

    if outdoor_comfort_layer:
        with utils.stage_timer("merge(): join_outdoor_comfort"):
            gdf = _outdoor_comfort(wd, gdf, cadaster_codes, outdoor_comfort_layer,
                                   outdoor_comfort_year, outdoor_comfort_months,
                                   outdoor_comfort_kwargs, verbose)

    if pois_layer:
        with utils.stage_timer("merge(): join_pois"):
            gdf = mergers.join_pois(
                gdf=gdf,
                open_street_dir=utils.open_street_dir_(wd),
                cadaster_dir=utils.cadaster_dir_(wd),
                cadaster_codes=cadaster_codes,
            )

    gdf.attrs["temporal_range"] = _temporal_range(weather_layer, weather_years,
                                                  social_ES_layer, social_ES_years)
    utils.stage_log(f"merge(): complete -> returning {len(gdf)} rows")
    return gdf


def _outdoor_comfort(wd, gdf, cadaster_codes, mode, year, months, kwargs, verbose):
    """The pedestrian heat-stress layer of :func:`merge` (``mode`` True: compute
    what is missing; ``"available"``: join what exists)."""
    import datetime as dt
    from hypercadaster_ES import outdoor_comfort
    year = int(year) if year is not None else dt.date.today().year - 1
    codes = [str(c) for c in cadaster_codes]
    other = [c for c in codes if c[:2] not in outdoor_comfort.CATALAN_PROVINCES]
    if other:
        utils.log_detail(f"outdoor_comfort: no ICGC LiDAR outside Catalonia, skipped for {other}")
    if mode is True:
        for code in codes:
            if code in other:
                continue
            # Resumes (or reuses) what is there: greenshadow's terrain, the tiles.
            utils.log_step(f"Pedestrian heat stress of {code} ({year}, months {months[0]}-{months[1]})")
            outdoor_comfort.outdoor_comfort_for_area(wd, code, year, months,
                                                     verbose=(verbose == "full"), **(kwargs or {}))
    return outdoor_comfort.join_available(gdf, wd, year, months, verbose=(verbose == "full"))


def _temporal_range(weather_layer, weather_years, social_ES_layer, social_ES_years):
    """The years a merge's climate and socioeconomic layers cover
    (:func:`hypercadaster_ES.aggregation.temporal_window`)."""
    from hypercadaster_ES import aggregation
    return aggregation.temporal_window(weather_years if weather_layer else None,
                                       social_ES_years if social_ES_layer else None)



def merge_bounding_box(wd, bbox, batch_size=10, alone=("08900",), force_update=False,
                       ine_codes=None, **merge_kwargs):
    """Download and merge every municipality touching a bounding box, with the
    satellite and climate layers joined **once** over the whole area.

    1. The municipalities touching ``bbox`` (WGS84 ``[min_lon, min_lat, max_lon,
       max_lat]``) are found (:func:`utils.get_ine_codes_from_bounding_box`) and
       the box is widened to their whole outline (:func:`utils.municipalities_bbox`).
    2. They are downloaded and merged in batches of ``batch_size`` (those in
       ``alone``, e.g. Barcelona ``"08900"``, on their own: the memory-hungry
       ones). Each batch is cached under ``{wd}/results/{name}/`` (``name`` =
       :func:`remote_sensing.bbox_name`), so an interrupted run resumes where it
       stopped; a change of ``merge_kwargs`` starts new batches.
    3. The satellite layer (``remote_sensing_*``) is joined once over the widened
       box: one NDVI / LST raster, one LST model and one MODIS fusion, continuous
       across municipal borders, cached as ``{name}_...tif``.
    4. The climate layer (``weather_*``) is joined once, after the satellite (its
       urban heat island reads the fusion's night LST), on one ERA5-Land grid.

    Parameters
    ----------
    wd : str
        Working directory (as :func:`merge`).
    bbox : sequence[float]
        ``[min_lon, min_lat, max_lon, max_lat]``.
    batch_size : int, default 10
        Municipalities per :func:`merge` call.
    alone : sequence[str], default ("08900",)
        Cadaster codes merged on their own.
    force_update : bool, default False
        Re-merge the cached batches and refresh the caches (as :func:`merge`).
    ine_codes : sequence[str], optional
        The municipalities to take (INE codes) instead of those touching
        ``bbox``, e.g. a group of :func:`utils.split_municipalities` for an
        area too large for one run; ``bbox`` then only names the caches and
        outputs.
    **merge_kwargs
        Any :func:`merge` argument (layers, years, corrections...). The
        Barcelona-only ``neighborhood_layer`` / ``open_data_layers`` default to
        ``False`` here.

    Returns
    -------
    geopandas.GeoDataFrame
        The buildings of every municipality, with every requested layer.
    """
    import hashlib
    import pandas as pd
    from hypercadaster_ES import weather

    kw = {"neighborhood_layer": False, "open_data_layers": False, **merge_kwargs}
    # The pedestrian heat stress is computed by municipality only (hc.merge).
    dropped = [k for k in list(kw) if k.startswith("outdoor_comfort")]
    for k in dropped:
        kw.pop(k)
    if dropped:
        utils.log_detail("merge_bounding_box: the pedestrian heat stress is computed by municipality "
                         "only (hc.merge(cadaster_codes=..., outdoor_comfort_layer=True)); left out")
    # The two layers joined once at the end, over the whole box.
    rs = {k: kw.pop(k) for k in list(kw) if k.startswith("remote_sensing_")}
    we = {k: kw.pop(k) for k in list(kw) if k.startswith("weather_")}
    kw.pop("remote_sensing_layer", None)
    kw.pop("weather_layer", None)

    name = remote_sensing.bbox_name(bbox)
    given = ine_codes is not None
    if given:
        ine_codes = [str(c) for c in ine_codes]
    else:
        ine_codes = utils.get_ine_codes_from_bounding_box(wd, bbox)
    cadaster_codes = utils.ine_to_cadaster_codes(ine_codes)
    full_bbox = utils.municipalities_bbox(wd, ine_codes)
    utils.log_step(f"{len(cadaster_codes)} municipalities "
                   + ("given" if given else f"touching {list(bbox)}")
                   + f"; their outline spans {full_bbox}")

    # Batches, cached per (municipalities, merge arguments).
    pairs = list(zip(cadaster_codes, ine_codes))
    batches = [[p] for p in pairs if p[0] in set(alone)]
    rest = [p for p in pairs if p[0] not in set(alone)]
    batches += [rest[i:i + batch_size] for i in range(0, len(rest), batch_size)]
    tag = hashlib.md5(repr(sorted(kw.items())).encode()).hexdigest()[:8]
    cache = os.path.join(utils.results_dir_(wd), name)
    os.makedirs(cache, exist_ok=True)
    frames = []
    for i, batch in enumerate(batches, start=1):
        codes = [c for c, _ in batch]
        path = os.path.join(cache, f"batch_{'_'.join(codes)}_{tag}.pkl")
        if os.path.exists(path) and not force_update:
            frames.append(pd.read_pickle(path, compression="gzip"))
            utils.log_step(f"Batch {i}/{len(batches)} {codes}: cached ({len(frames[-1])} rows)")
            continue
        utils.log_step(f"Batch {i}/{len(batches)} {codes}")
        download(wd=wd, cadaster_codes=codes, neighborhood_layer=kw["neighborhood_layer"],
                 open_data_layers=kw["open_data_layers"])
        gdf = merge(wd=wd, cadaster_codes=codes, ine_codes=[n for _, n in batch],
                    force_update=force_update, **kw)
        gdf.to_pickle(path, compression="gzip")
        frames.append(gdf)
    gdf = pd.concat(frames, ignore_index=True)
    del frames

    months = rs.get("remote_sensing_months", (6, 8))
    fusion = rs.get("remote_sensing_lst_fusion", False)
    if merge_kwargs.get("remote_sensing_layer", False):
        lst = rs.get("remote_sensing_lst_model", False) or fusion
        gdf = remote_sensing.join_remote_sensing(
            gdf, utils.remote_sensing_dir_(wd), year=rs.get("remote_sensing_year"),
            months=months, buffers=rs.get("remote_sensing_buffers", (100,)),
            lst_model=rs.get("remote_sensing_lst_model", False),
            lst_model_years=rs.get("remote_sensing_lst_model_years", 5), lst_fusion=fusion,
            bbox=full_bbox, name=name, era5_dir=utils.weather_era5_dir_(wd),
            cadaster_dir=utils.cadaster_dir_(wd), update=force_update,
            heatwave=(_heatwave_kwargs(
                wd, gdf, we.get("weather_station_correction", "auto"),
                rs.get("remote_sensing_year"), months, full_bbox,
                we.get("weather_elevation_correction", True), we.get("weather_sea_correction", True))
                if merge_kwargs.get("weather_layer", False) and lst else None))
    if merge_kwargs.get("weather_layer", False):
        urban = (we.get("weather_urban_correction", True) and fusion
                 and merge_kwargs.get("remote_sensing_layer", False))
        stations = _weather_stations(wd, gdf, we.get("weather_station_correction", "auto"),
                                     we.get("weather_years", 5), full_bbox)
        wkw = dict(
            years=we.get("weather_years", 5), indicators=we.get("weather_indicators"),
            hdd_base=we.get("weather_hdd_base", 18.0), cdd_base=we.get("weather_cdd_base", 21.0),
            update=force_update,
            dem_dir=(utils.DEM_raster_dir_(wd) if we.get("weather_elevation_correction", True)
                     else None),
            census_dir=(utils.census_tracts_dir_(wd) if we.get("weather_sea_correction", True)
                        else None),
            lst_rasters=(remote_sensing.lst_fusion_paths(
                utils.remote_sensing_dir_(wd), year=rs.get("remote_sensing_year"),
                months=months, name=name) if urban else None))
        gdf = weather.join_weather(gdf, utils.weather_era5_dir_(wd), bbox=full_bbox,
                                   stations=stations, **wkw)
        if we.get("weather_station_layer", True):
            _join_station_layer(wd, gdf, stations, full_bbox, wkw)
    gdf.attrs["temporal_range"] = _temporal_range(
        merge_kwargs.get("weather_layer", False), we.get("weather_years", 5),
        merge_kwargs.get("social_ES_layer", False), merge_kwargs.get("social_ES_years", 5))
    return gdf
