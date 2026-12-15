import sys
import gzip
import re
import html
import unicodedata
import zipfile
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
import geopandas as gpd
import os
from ._pretty import PrettyDict, PrettyList
import requests
import pandas as pd
import json
from hypercadaster_ES import utils
import polars as pl
from charset_normalizer import from_path
import time
import numpy as np
from tqdm import tqdm
import rasterio
from rasterio.merge import merge
import math

def download_file(dir, url, file, *, skip_if_exists=True, chunk_size=1024, timeout=60,
                  max_retries=3):
    """Stream-download ``url`` to ``dir/file``, robustly.

    Creates ``dir`` if needed and downloads in chunks (so large files don't have
    to fit in memory). The download streams to a temporary ``.part`` file that is
    atomically renamed only on success, so an interrupted transfer never leaves a
    truncated file behind. Transient failures (dropped connections, timeouts,
    HTTP 429/5xx) are retried with exponential backoff. On persistent failure the
    error is logged to stderr rather than raised, so a bulk loop (e.g. a whole
    province) continues past a dead resource; the missing file is then skipped
    downstream.

    Parameters
    ----------
    dir : str
        Destination directory (created if missing).
    url : str
        Source URL.
    file : str
        Output file name within ``dir``.
    skip_if_exists : bool, default True
        Return immediately when ``dir/file`` already exists.
    chunk_size : int, default 1024
        Streaming chunk size in bytes.
    timeout : int, default 60
        Per-request timeout in seconds.
    max_retries : int, default 3
        Number of attempts before giving up on transient failures.

    Returns
    -------
    None
    """
    file_path = os.path.join(dir, file)
    if skip_if_exists and os.path.exists(file_path):
        return
    os.makedirs(dir, exist_ok=True)
    part_path = file_path + ".part"
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(url, stream=True, timeout=timeout)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.exceptions.RequestException(f"transient status {response.status_code}")
            if response.status_code != 200:
                utils.log_detail(f"Error downloading {file}: Status {response.status_code}")
                return
            with open(part_path, 'wb') as archivo:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:
                        archivo.write(chunk)
            os.replace(part_path, file_path)
            return
        except requests.exceptions.RequestException as e:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass
            if attempt == max_retries:
                utils.log_detail(f"Error downloading {file} after {max_retries} attempts: {e}")
                return
            time.sleep(min(2 ** attempt, 30))
        except Exception as e:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass
            utils.log_detail(f"Unexpected error downloading {file}: {e}")
            return


# ---------------------------------------------------------------------------
# OpenStreetMap PBF extracts (Geofabrik)
# ---------------------------------------------------------------------------
# POIs are read locally from a Geofabrik ``.osm.pbf`` extract with pyrosm rather
# than queried tag-by-tag from Overpass: a whole province used to fire thousands
# of Overpass requests (one per POI subgroup per municipality) and took many
# hours; a single local extract is parsed once instead.
#
# pyrosm's own ``get_data()`` cannot be used for Spain — its subregion table
# builds URLs from accented display names (e.g. ".../Cataluña-latest.osm.pbf")
# that Geofabrik answers with an HTML 404 page. The ASCII slugs below are the
# real files (all verified to return application/octet-stream).
OSM_PBF_BASE_URL = "https://download.geofabrik.de"

# Autonomous-community name (as spelled in the bundled ine_inspire_codes.xlsx,
# see :func:`utils.get_administrative_divisions_naming`) -> Geofabrik path.
AUTONOMOUS_COMMUNITY_TO_GEOFABRIK = {
    "ANDALUCIA": "europe/spain/andalucia",
    "ARAGON": "europe/spain/aragon",
    "ASTURIAS": "europe/spain/asturias",
    "CANARIAS": "africa/canary-islands",
    "CANTABRIA": "europe/spain/cantabria",
    "CASTILLA LA MANCHA": "europe/spain/castilla-la-mancha",
    "CASTILLA LEON": "europe/spain/castilla-y-leon",
    "CATALUÑA": "europe/spain/cataluna",
    "CEUTA": "europe/spain/ceuta",
    "EXTREMADURA": "europe/spain/extremadura",
    "GALICIA": "europe/spain/galicia",
    "ILLES BALEARS": "europe/spain/islas-baleares",
    "LA RIOJA": "europe/spain/la-rioja",
    "MADRID": "europe/spain/madrid",
    "MELILLA": "europe/spain/melilla",
    "MURCIA": "europe/spain/murcia",
    "NAVARRA": "europe/spain/navarra",
    "PAIS VASCO": "europe/spain/pais-vasco",
    "VALENCIA": "europe/spain/valencia",
}


def download_osm_pbf(open_street_dir, subregion_slug, skip_if_exists=True):
    """Download (and cache) a Geofabrik OSM PBF extract.

    Parameters
    ----------
    open_street_dir : str
        Directory where ``.osm.pbf`` extracts are cached.
    subregion_slug : str
        Geofabrik path without the ``-latest.osm.pbf`` suffix, e.g.
        ``"europe/spain/cataluna"`` (see :data:`AUTONOMOUS_COMMUNITY_TO_GEOFABRIK`).
    skip_if_exists : bool, default True
        Reuse an already-downloaded extract instead of re-fetching.

    Returns
    -------
    str
        Absolute path to the local ``.osm.pbf`` file.
    """
    pbf_dir = os.path.join(open_street_dir, "pbf")
    file_name = f"{subregion_slug.split('/')[-1]}-latest.osm.pbf"
    file_path = os.path.join(pbf_dir, file_name)

    if skip_if_exists and os.path.exists(file_path) and os.path.getsize(file_path) > 0:
        return file_path

    os.makedirs(pbf_dir, exist_ok=True)
    url = f"{OSM_PBF_BASE_URL}/{subregion_slug}-latest.osm.pbf"
    part_path = file_path + ".part"

    utils.log_detail(f"Downloading OSM extract {subregion_slug} from Geofabrik...")
    for attempt in range(1, 4):
        try:
            response = requests.get(url, stream=True, timeout=120)
            if response.status_code in (429, 500, 502, 503, 504):
                raise requests.exceptions.RequestException(f"transient status {response.status_code}")
            if response.status_code != 200:
                utils.log_detail(f"Error downloading {file_name}: Status {response.status_code}")
                return None
            total = int(response.headers.get("Content-Length", 0))
            with open(part_path, "wb") as fh, tqdm(
                total=total, unit="B", unit_scale=True, unit_divisor=1024,
                desc=utils.log_desc(file_name), leave=False,
            ) as bar:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
                        bar.update(len(chunk))
            os.replace(part_path, file_path)
            return file_path
        except requests.exceptions.RequestException as e:
            if os.path.exists(part_path):
                try:
                    os.remove(part_path)
                except OSError:
                    pass
            if attempt == 3:
                utils.log_detail(f"Error downloading {file_name} after 3 attempts: {e}")
                return None
            time.sleep(min(2 ** attempt, 30))


def download_postal_codes(postal_codes_dir, province_codes=None):
    """Download and assemble Spanish postal-code boundary polygons.

    Fetches the per-province GeoJSON that backs the codigospostales.com map
    (``/data/poly/{province}.json``; the old ``/kml/k{province}.kml`` files are
    gone), maps its ``cp`` property onto the legacy ``PROV``/``CODPOS`` schema,
    stores it under ``{postal_codes_dir}/raw/``, then validates and concatenates
    them into ``{postal_codes_dir}/postal_codes.geojson``. Already-downloaded
    provinces are skipped. Individual province failures are logged and skipped
    rather than raised.

    Parameters
    ----------
    postal_codes_dir : str
        Output directory (a ``raw/`` subfolder must exist for intermediates).
    province_codes : list[str], optional
        2-digit province codes; defaults to all 52 Spanish provinces.

    Returns
    -------
    None
    """
    utils.log_step('Downloading postal codes from Spain')
    if province_codes is None:
        province_codes = ["{:02d}".format(i) for i in range(1, 53)]
    os.makedirs(f"{postal_codes_dir}/raw", exist_ok=True)
    for province_code in province_codes:
        if not os.path.exists(f"{postal_codes_dir}/raw/k{province_code}.geojson"):
            try:
                r = requests.get(f"https://www.codigospostales.com/data/poly/{province_code}.json",
                                 timeout=120)
                r.raise_for_status()
                geojson_data = r.json()
                for feature in geojson_data["features"]:
                    cp = str(feature["properties"]["cp"]).zfill(5)
                    feature["properties"] = {"PROV": cp[:2], "CODPOS": cp}
                with open(f"{postal_codes_dir}/raw/k{province_code}.geojson", 'w') as f:
                    json.dump(geojson_data, f)
            except Exception as e:
                utils.log_detail(f"Error downloading postal code {province_code} file: {e}")

    # Filter and concatenate downloaded geojson files
    patterns = [f'k{pr}.geojson' for pr in province_codes]
    raw_files = [filename for filename in os.listdir(f"{postal_codes_dir}/raw") 
                 if any(filename.endswith(pattern) for pattern in patterns)]
    
    if not raw_files:
        utils.log_detail("Error: No postal code files were successfully downloaded")
        return
    
    try:
        geojson_filenames = []
        for file in raw_files:
            try:
                gdf = gpd.read_file(f"{postal_codes_dir}/raw/{file}")
                if not gdf.empty:
                    geojson_filenames.append(gdf)
            except Exception as e:
                utils.log_detail(f"Error reading {file}: {e}")
                
        if not geojson_filenames:
            utils.log_detail("Error: No valid postal code files found")
            return
            
        concatenated_gdf = gpd.GeoDataFrame(pd.concat(geojson_filenames, ignore_index=True), 
                                           crs=geojson_filenames[0].crs)
        concatenated_gdf.geometry = concatenated_gdf.geometry.make_valid()
        concatenated_gdf.to_file(f"{postal_codes_dir}/postal_codes.geojson", driver="GeoJSON")
    except Exception as e:
        utils.log_detail(f"Error processing postal codes: {e}")


def download_census_tracts(census_tracts_dir, year):
    """Download and validate INE census-tract (sección censal) geometries.

    Downloads the national ``seccionado_{year}`` archive from ine.es, extracts
    the shapefile, repairs geometries and writes
    ``{census_tracts_dir}/validated_census_{year}.gpkg``. No-ops if that file
    already exists. Network/zip errors are logged and the function returns early.

    Parameters
    ----------
    census_tracts_dir : str
        Output directory for the archive, extraction and the validated GPKG.
    year : int
        Census cartography year (e.g. 2022).

    Returns
    -------
    None
    """
    utils.log_step(f"Downloading census tract geometries for year: {year}")
    output_file = f"{census_tracts_dir}/validated_census_{year}.gpkg"
    
    if not os.path.exists(output_file):
        extracted_dir = f"España_Seccionado{year}_ETRS89H30"
        
        if not os.path.exists(os.path.join(census_tracts_dir, extracted_dir)):
            os.makedirs(f"{census_tracts_dir}/zip", exist_ok=True)
            zip_file = f"{census_tracts_dir}/zip/census_{year}.zip"
            
            response = requests.get(f"https://www.ine.es/prodyser/cartografia/seccionado_{year}.zip",
                                    verify=utils.ca_bundle())
            if response.status_code == 200:
                with open(zip_file, 'wb') as archivo:
                    archivo.write(response.content)
                
                try:
                    with zipfile.ZipFile(zip_file, "r") as zip_ref:
                        zip_ref.extractall(census_tracts_dir)
                except zipfile.BadZipFile:
                    utils.log_detail(f"Error: Downloaded file is not a valid zip file")
                    return
            else:
                utils.log_detail(f"Error downloading census data: Status {response.status_code}")
                return

        # Find and read the shapefile
        extracted_path = os.path.join(census_tracts_dir, extracted_dir)
        if not os.path.exists(extracted_path):
            utils.log_detail(f"Error: Extracted directory {extracted_dir} not found")
            return
            
        shp_files = [f for f in os.listdir(extracted_path) if f.endswith(".shp")]
        if not shp_files:
            utils.log_detail(f"Error: No shapefile found in {extracted_dir}")
            return
            
        shp_path = os.path.join(extracted_path, shp_files[0])
        
        try:
            shp = gpd.read_file(shp_path)
            shp.geometry = shp.geometry.make_valid()
            shp.to_file(output_file, driver="GPKG")
        except Exception as e:
            utils.log_detail(f"Error processing census shapefile: {e}")
            return


def _download_inspire_zip(dest_dir, file_name, url):
    """Download an INSPIRE municipality zip, working around a Catastro feed bug.

    Municipalities whose name contains a special character (e.g. the ``Ç`` in
    ``SANT LLORENÇ DE MORUNYS``) are published in the ATOM feed with that
    character rendered as an extra space, so the enclosure URL points at a
    directory that does not exist and the server answers with an HTML
    "página no encontrada" page instead of the zip. The real directory simply
    drops the offending character (leaving a single space), so if the feed URL
    does not yield a valid zip we retry with runs of spaces collapsed. The first
    candidate that downloads to a valid zip is kept; a persistent failure is
    logged (the municipality is then skipped downstream).

    Returns True if a valid zip was obtained.
    """
    candidates = [url]
    collapsed = re.sub(r" {2,}", " ", url)
    if collapsed != url:
        candidates.append(collapsed)
    dest = os.path.join(dest_dir, file_name)
    for cand in candidates:
        download_file(dir=dest_dir, url=cand, file=file_name)
        if os.path.exists(dest) and zipfile.is_zipfile(dest):
            return True
        # Not a valid zip (soft-404 HTML page or a partial file): discard so the
        # next candidate — or a future re-run — is not skipped by skip_if_exists.
        if os.path.exists(dest):
            try:
                os.remove(dest)
            except OSError:
                pass
    utils.log_detail(
        f"Warning: could not download a valid zip for {file_name} "
        f"(tried {len(candidates)} URL variant(s)); municipality will be skipped")
    return False


def cadaster_downloader(cadaster_dir, cadaster_codes=None):
    """Download INSPIRE-harmonised cadastral data from the Spanish Catastro.

    Fetches the INSPIRE parcels, buildings and addresses layers for each requested
    municipality, saving per-municipality zips under ``{cadaster_dir}/{layer}/zip/``
    and unzipping them to ``.../unzip/``. Municipalities already present are
    skipped, so re-runs only fetch what is missing.

    .. note::
        Addresses come from CartoCiudad (see :func:`cartociudad_downloader`).
        The INSPIRE **Addresses** layer (``ES.SDGC.AD``) is still downloaded,
        but only as the fallback for buildings CartoCiudad has no address for
        (:func:`hypercadaster_ES.mergers.get_cadaster_address`). The parcels and
        buildings layers are required for building geometry, parcel geometry
        and inference.

    Parameters
    ----------
    cadaster_dir : str
        Root directory for the downloaded cadastral layers.
    cadaster_codes : list[str], optional
        Cadastral municipality codes to download; when None, every municipality
        in the derived provinces is fetched.

    Returns
    -------
    None
    """
    inspire_dict = {
        "parcels": "https://www.catastro.hacienda.gob.es/INSPIRE/CadastralParcels/ES.SDGC.CP.atom.xml",
        # Addresses come from CartoCiudad (cartociudad_downloader); the INSPIRE
        # Address feed is only the fallback for buildings CartoCiudad does not
        # cover (mergers.get_cadaster_address).
        "address": "https://www.catastro.hacienda.gob.es/INSPIRE/Addresses/ES.SDGC.AD.atom.xml",
        "buildings": "https://www.catastro.hacienda.gob.es/INSPIRE/buildings/ES.SDGC.BU.atom.xml"
    }
    for k, v in inspire_dict.items():
        utils.log_step(f"Downloading INSPIRE-harmonised cadaster data: {k}")
        municipalities = utils.list_municipalities(
            province_codes=list(set([code[:2] for code in cadaster_codes])),
            inspire_url=v, echo=False)
        if cadaster_codes is not None:
            municipalities = [item for item in municipalities if item['name'].split("-")[0] in cadaster_codes]
        nf = False
        for municipality in municipalities:
            if (not os.path.exists(f"{cadaster_dir}/{k}/zip/{municipality['url'].split('.')[-2]}.zip") and
                    municipality['url'].split('.')[-1] == 'zip'):
                nf = True
                # One rewritten line naming the municipality being fetched.
                sys.stderr.write("\r" + " " * 60 + "\r" + utils.log_indent(1) + municipality['name'])
                sys.stderr.flush()
                _download_inspire_zip(
                    dest_dir=f"{cadaster_dir}/{k}/zip/",
                    file_name=f"{municipality['url'].split('.')[-2]}.zip",
                    url=municipality['url'])
        if nf:
            sys.stderr.write("\r" + " " * 60 + "\r")
            sys.stderr.flush()
            utils.unzip_directory(f"{cadaster_dir}/{k}/zip/", f"{cadaster_dir}/{k}/unzip/")


# ---------------------------------------------------------------------------
# CartoCiudad addresses (CNIG Centro de Descargas)
# ---------------------------------------------------------------------------
# CartoCiudad replaces the INSPIRE Address feed as the address source. It is
# distributed as one GeoPackage per province through the CNIG download center.
# The public download page is JavaScript-driven, but the three underlying
# endpoints are stable and require no authentication for a single province:
#   1. POST archivosSerie  (codSerie, numPagina=0) -> HTML listing ALL 52 province
#      files, each row carrying its province display name and `sec` id. The listed
#      file is always the most recent monthly edition. (The `codProvincia` filter
#      exists but its codes do NOT match INE province codes — e.g. 44 returns
#      Cuenca, 50 returns Teruel — so we match by province name instead.)
#   2. POST initDescargaDir (secuencial=<sec>)     -> JSON {secuencialDescDir}.
#   3. POST descargaDir     (secDescDirLA=<id>)    -> the province .zip
#      (wrapping a .gpkg with a `portalpk_publi` address-point layer).
CARTOCIUDAD_BASE_URL = "https://centrodedescargas.cnig.es/CentroDescargas"
CARTOCIUDAD_COD_SERIE = "02122"
# Address-point layer inside each province GeoPackage.
CARTOCIUDAD_ADDRESS_LAYER = "portalpk_publi"
# The download center drops connections from clients without a browser-like
# User-Agent, so a session with one is reused across the three requests.
CARTOCIUDAD_USER_AGENT = "Mozilla/5.0 (compatible; hypercadaster_ES)"
# INE 2-digit province code -> province name as CNIG spells it in the listing.
# Matching is done on a normalised form (accents/entities/case/punctuation
# stripped), so the exact spelling here only needs to be close.
CARTOCIUDAD_PROVINCE_NAMES = {
    "01": "Araba/Álava", "02": "Albacete", "03": "Alicante/Alacant", "04": "Almería",
    "05": "Ávila", "06": "Badajoz", "07": "Balears, Illes", "08": "Barcelona",
    "09": "Burgos", "10": "Cáceres", "11": "Cádiz", "12": "Castellón/Castelló",
    "13": "Ciudad Real", "14": "Córdoba", "15": "A Coruña", "16": "Cuenca",
    "17": "Girona", "18": "Granada", "19": "Guadalajara", "20": "Gipuzkoa",
    "21": "Huelva", "22": "Huesca", "23": "Jaén", "24": "León", "25": "Lleida",
    "26": "La Rioja", "27": "Lugo", "28": "Madrid", "29": "Málaga", "30": "Murcia",
    "31": "Navarra", "32": "Ourense", "33": "Asturias", "34": "Palencia",
    "35": "Las Palmas", "36": "Pontevedra", "37": "Salamanca",
    "38": "Santa Cruz de Tenerife", "39": "Cantabria", "40": "Segovia",
    "41": "Sevilla", "42": "Soria", "43": "Tarragona", "44": "Teruel",
    "45": "Toledo", "46": "Valencia/València", "47": "Valladolid", "48": "Bizkaia",
    "49": "Zamora", "50": "Zaragoza", "51": "Ceuta", "52": "Melilla",
}


def _normalize_province_name(name):
    """Normalise a province name for matching (drop accents/entities/punctuation)."""
    name = html.unescape(name)
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _cartociudad_name_to_sec(session, timeout=60):
    """Return a ``{normalised province name: sec}`` map from the CartoCiudad listing.

    Fetches the full (all-provinces) ``archivosSerie`` listing and parses each row's
    province display name and its ``detalleArchivo?sec=<id>``.
    """
    resp = session.post(
        f"{CARTOCIUDAD_BASE_URL}/archivosSerie",
        data={"codSerie": CARTOCIUDAD_COD_SERIE, "numPagina": "0"},
        headers={"X-Requested-With": "XMLHttpRequest"},
        timeout=timeout,
    )
    resp.raise_for_status()
    name2sec = {}
    for row in re.split(r"<tr[ >]", resp.text):
        mname = re.search(r'txtLeftCenterTablas">([^<]+)</div>', row)
        msec = re.search(r"detalleArchivo\?sec=(\d+)", row)
        if mname and msec:
            name2sec[_normalize_province_name(mname.group(1))] = msec.group(1)
    return name2sec


def cartociudad_downloader(cartociudad_dir, province_codes, timeout=120, max_retries=3):
    """Download the most recent CartoCiudad address GeoPackage per province.

    For each 2-digit province code, resolves the current file on the CNIG
    download center, downloads and unzips it, and stores the address GeoPackage
    as ``{cartociudad_dir}/{province_code}.gpkg``. When the download center
    refuses the request (it blocks scripted downloads with a 403) or keeps
    failing, the province is fetched from the IDEE OGC API-Features instead
    (:func:`cartociudad_api_downloader`), which writes a GeoPackage with the
    same layer and columns. Provinces whose gpkg already exists are skipped, so
    re-runs only fetch what is missing. Failures for a single province are
    logged to stderr rather than raised, so a multi-province run continues past
    a dead resource.

    Parameters
    ----------
    cartociudad_dir : str
        Destination directory (created if missing).
    province_codes : list[str]
        2-digit province codes (e.g. ``["08", "25"]``).
    timeout : int, default 120
        Per-request timeout in seconds.
    max_retries : int, default 3
        Attempts before giving up on transient failures for a province.

    Returns
    -------
    None
    """
    os.makedirs(cartociudad_dir, exist_ok=True)
    # Provinces we still need (skip those already downloaded).
    needed = [p for p in province_codes
              if not os.path.exists(os.path.join(cartociudad_dir, f"{p}.gpkg"))]
    if not needed:
        return

    session = requests.Session()
    session.headers.update({"User-Agent": CARTOCIUDAD_USER_AGENT})
    try:
        name2sec = _cartociudad_name_to_sec(session, timeout=timeout)
    except Exception as e:
        utils.log_detail(f"Error listing CartoCiudad files on the CNIG download center: {e}")
        name2sec = {}

    for province_code in needed:
        gpkg_path = os.path.join(cartociudad_dir, f"{province_code}.gpkg")
        utils.log_step(f"Downloading CartoCiudad addresses for province {province_code}")
        prov_name = CARTOCIUDAD_PROVINCE_NAMES.get(province_code)
        sec = name2sec.get(_normalize_province_name(prov_name)) if prov_name else None
        for attempt in range(1, max_retries + 1 if sec is not None else 1):
            zip_path = gpkg_path + ".zip.part"
            try:

                init = session.post(
                    f"{CARTOCIUDAD_BASE_URL}/initDescargaDir",
                    data={"secuencial": sec},
                    headers={"X-Requested-With": "XMLHttpRequest"},
                    timeout=timeout,
                )
                init.raise_for_status()
                sec_desc = init.json().get("secuencialDescDir")
                if not sec_desc:
                    raise requests.exceptions.RequestException("no secuencialDescDir in response")

                with session.post(
                    f"{CARTOCIUDAD_BASE_URL}/descargaDir",
                    data={"secDescDirLA": sec_desc},
                    stream=True,
                    timeout=timeout,
                ) as resp:
                    if resp.status_code == 403:
                        utils.log_detail("CNIG download center refused the download (403)")
                        break
                    if resp.status_code in (429, 500, 502, 503, 504):
                        raise requests.exceptions.RequestException(f"transient status {resp.status_code}")
                    resp.raise_for_status()
                    with open(zip_path, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            if chunk:
                                fh.write(chunk)

                # The zip wraps a single .gpkg (plus a leeme.txt); extract it.
                with zipfile.ZipFile(zip_path) as zf:
                    gpkg_member = next(
                        (m for m in zf.namelist() if m.lower().endswith(".gpkg")), None)
                    if gpkg_member is None:
                        raise RuntimeError("no .gpkg inside CartoCiudad zip")
                    with zf.open(gpkg_member) as src, open(gpkg_path, "wb") as dst:
                        while True:
                            block = src.read(1 << 20)
                            if not block:
                                break
                            dst.write(block)
                break
            except Exception as e:
                if attempt == max_retries:
                    utils.log_detail(
                        f"Error downloading CartoCiudad province {province_code} "
                        f"after {max_retries} attempts: {e}")
                else:
                    time.sleep(min(2 ** attempt, 30))
            finally:
                if os.path.exists(zip_path):
                    try:
                        os.remove(zip_path)
                    except OSError:
                        pass

        if not os.path.exists(gpkg_path) and province_code in CARTOCIUDAD_API_PROVINCE_NAMES:
            utils.log_detail(f"Falling back to the CartoCiudad OGC API-Features for province {province_code}")
            try:
                cartociudad_api_downloader(gpkg_path, province_code)
            except Exception as e:
                utils.log_detail(
                    f"Error downloading CartoCiudad province {province_code} from API-Features: {e}; "
                    f"its addresses will be unavailable")


# ---------------------------------------------------------------------------
# CartoCiudad addresses via OGC API-Features (fallback)
# ---------------------------------------------------------------------------
# The CNIG download center started answering scripted `descargaDir` requests with
# 403 `X-Action: Block-Bot`. The same CartoCiudad portal/PK points are published
# through IDEE's OGC API-Features (CC BY 4.0), which is meant for programmatic
# access. Its INSPIRE schema differs from the GeoPackage, so the fallback rebuilds
# a `portalpk_publi` layer with the GeoPackage columns and writes it to the same
# `{province}.gpkg` path, keeping `mergers.get_cartociudad_address` unchanged:
#   - `component_ThoroughfareName` is "<tipo_vial> <nombre_via>"; split against the
#     raw `tipo_vial` vocabulary below (exact for 99.99% of the GeoPackage streets).
#     Basque provinces publish Basque type words/bilingual names there, so their
#     split is best-effort.
#   - `ine_mun` is absent; it is recovered from the municipality name via INE's
#     official municipality dictionary (articles un-inverted: "Roda, La" ->
#     "La Roda"), which matches every CartoCiudad municipality name exactly.
#   - `tipo` (Portal/PK) is not exposed; kilometre points are the road points
#     sourced from IGR-Redes de Transporte (exact for Lleida, 99.997% nationally
#     against the CNIG GeoPackages). `id_pob` is not exposed and is left empty.
CARTOCIUDAD_API_URL = "https://api-features.idee.es/collections/address/items"
CARTOCIUDAD_API_PAGE_SIZE = 10000          # server-side maximum per page
CARTOCIUDAD_API_WORKERS = 4
# The API filters on the exact province name; it matches the CNIG listing names
# except for these.
CARTOCIUDAD_API_PROVINCE_NAMES = {
    **CARTOCIUDAD_PROVINCE_NAMES,
    "03": "Alacant/Alicante", "07": "Illes Balears", "12": "Castelló/Castellón",
    "46": "València/Valencia",
}
_CARTOCIUDAD_PK_SOURCE_PREFIX = "IGR"
_CARTOCIUDAD_PK_STREET_TYPES = {"CARRETERA", "AUTOVIA", "AUTOPISTA", "ITINERARIO EUROPEO"}
# Every raw `tipo_vial` observed across the 52 CartoCiudad province GeoPackages.
_CARTOCIUDAD_RAW_STREET_TYPES = frozenset({
    'ACCESO', 'ACERA', 'AF', 'AGREGADO', 'AGRUPACION', 'AI', 'AJ', 'ALAMEDA', 'ALDAPA',
    'ALDEA', 'ALDEA, ALAMEDA', 'ALQUERIA', 'ALTO', 'ANDADOR', 'AO', 'AP', 'APARTAMENTOS',
    'ARBOLEDA', 'AREA', 'ARRABAL', 'ARROYO', 'AT', 'AUTOPISTA', 'AUTOVIA', 'AUZO',
    'AVENGUDA', 'AVENIDA', 'AVENIDA / ETORBIDEA', 'AVINGUDA', 'BAISHADA', 'BAIXADA',
    'BAJADA', 'BARRANC', 'BARRANCO', 'BARRANQUIL', 'BARREDUELA', 'BARRIADA', 'BARRIO',
    'BELENA', 'BI', 'BIDE', 'BLOC', 'BLOQUE', 'BT', 'BU', 'BULEVAR', 'CALEXON', 'CALEYA',
    'CALLE', 'CALLE / AUZOA', 'CALLE / BIDEA', 'CALLE / IBILBIDEA', 'CALLE / KALE',
    'CALLE / KALEA', 'CALLE / KARRIKA', 'CALLE / POLIGONO', 'CALLEJA', 'CALLEJA / KALEXKA',
    'CALLEJA / KARRIKA', 'CALLEJA, CALLEJON', 'CALLEJON', 'CALLEJUELA', 'CALLIZO',
    'CALZADA', 'CAMINO', 'CAMPA', 'CAMPA, CAMPO', 'CAMPO', 'CANADA', 'CANAL', 'CANTON',
    'CARRER', 'CARRERA', 'CARRERO', 'CARRETERA', 'CARRIL', 'CARRIL BICI', 'CASA', 'CASER',
    'CASERIO', 'CAÑADA', 'CB', 'CC', 'CD', 'CE', 'CERRO', 'CHALET', 'CINTURON',
    'CIRCUMVAL·LACIO', 'CIRCUNVALACION', 'CK', 'CLLJN', 'CLYON', 'COLEGIO, CIGARRAL',
    'COLONIA', 'COMPLEJO', 'COMPLEX', 'CONCEJO, COLEGIO', 'CONJUNTO', 'CORDEL',
    'CORREDERA', 'CORREDOIRA', 'CORREDOR', 'CORRIOL', 'CORTIJO', 'COSTA', 'COSTANILLA',
    'CUESTA', 'CUESTA / ALDAPA', 'CUESTA / KALEA', 'CV', 'DA', 'DE LA', 'DE LES',
    'DEMARCACION', 'DESCONOCIDO', 'DETRAS', 'DH', 'DI', 'DIPUTACION', 'DISEMINADO',
    'DISEMINADOS', 'DISSEMINAT', 'DRECERA', 'EC', 'EDIFICIO', 'ENLACE', 'ENPARANTZA',
    'ENTRADA', 'ENTRADA, ENSANCHE', 'ERA', 'ERREKA', 'ERREPIDE', 'ESCALERA', 'ESCALINATA',
    'ESPALDA', 'ESTRADA', 'ET', 'ETORBIDEA', 'ETORBIDEA / AVENIDA', 'EXPLANADA',
    'EXTRAMUROS', 'EXTRARRADIO', 'FABRICA', 'FERROCARRIL', 'FINCA', 'GALERIA', 'GENERICA',
    'GJ', 'GLORIETA', 'GRAN RECORREGUT', 'GRAN VIA', 'GRUPO', 'HF', 'HG', 'HI', 'HUERTA',
    'HUERTA, HUERTO', 'HUERTO', 'IBILBIDE', 'ID', 'ILLA', 'INGURUA', 'IT',
    'ITINERARIO EUROPEO', 'JA', 'JARDIN', 'JARDINES', 'KA', 'KALEA', 'KARRIKA', 'KL', 'KS',
    'KT', 'LA', 'LADERA', 'LADO, LADERA', 'LC', 'LF', 'LOMA', 'LT', 'LU', 'LUGAR',
    'MALECON', 'MANZANA', 'MASIAS', 'MD', 'MENDI', 'MERCADO', 'MIRADOR', 'MO', 'MOLL',
    'MONTE', 'MU', 'MUELLE', 'MUNICIPIO', 'MURALLA', 'NU', 'P', 'PAGO', 'PARAJE',
    'PARAJE / BIDEA', 'PARAJE / INGURUA', 'PARAMO', 'PARATGE', 'PARQUE', 'PARQUE / PARKEA',
    'PARTICULAR', 'PARTIDA', 'PAS', 'PASADIZO', 'PASAJE', 'PASAJE, PASADIZO', 'PASEO',
    'PE', 'PINAR', 'PISTA', 'PLACETA', 'PLATJA', 'PLAYA', 'PLAZA', 'PLAZA / AUZOA',
    'PLAZA / EMPARANTZA', 'PLAZA / ENPARANTZA', 'PLAZA / KALEA', 'PLAZA / KARRIKA',
    'PLAZOLETA', 'PLAZUELA', 'PLAÇA', 'POBLADO', 'POLG', 'POLIGONO', 'PRACIÑA',
    'PROLONGACION', 'PUENTE', 'PUENTE / BIDEA', 'PUERTO', 'PUERTO / KALEA',
    'PUERTO, PORTILLO', 'PUJADA', 'PV', 'QA', 'QI', 'QJ', 'QL', 'QN', 'RACO', 'RAMAL',
    'RAMBLA', 'RAMPA', 'RAVAL', 'RE', 'RENTO', 'RESIDENCIAL', 'RI', 'RIBERA',
    'RIBERA / ETORBIDEA', 'RIERA', 'RINCON', 'RINCON, RINCONADA', 'RINCONADA', 'RN', 'RO',
    'RONDA', 'ROTONDA', 'RUA', 'RUEIRO', 'RUELA', 'SALIDA', 'SECTOR', 'SENDA', 'SENDERO',
    'SERVENTIA', 'SG', 'SOLAR', 'SUBIDA', 'TERRENOS', 'TORRENT', 'TORRENTE', 'TRANS',
    'TRANSITO', 'TRANSVERSAL', 'TRASERA', 'TRAVESIA', 'TRAVESIA / ERREPIDEA',
    'TRAVESIA / PLAZA', 'TRAVESIA / ZEHARKALEA', 'TRAVESSERA', 'TRAVESSIA', 'UN',
    'URBANIZACION', 'VC', 'VECINDARIO', 'VEGA', 'VEINAT', 'VEREDA', 'VIA', 'VIADUCTO',
    'VIAL', 'VO', 'ZEARKALETA', 'ZK', 'ZONA', 'ZU',
})

_CARTOCIUDAD_RAW_STREET_TYPES_BY_LENGTH = sorted(_CARTOCIUDAD_RAW_STREET_TYPES, key=len, reverse=True)


def split_cartociudad_thoroughfare(thoroughfare):
    """Split a CartoCiudad ``"<tipo_vial> <nombre_via>"`` string into its two parts.

    Matches the longest known raw street type as a whole-word prefix; failing that,
    takes the first word when it resolves to a street type (regional variants,
    Catastro acronyms). Otherwise the whole string is the name.

    Returns
    -------
    tuple[str | None, str | None]
        ``(tipo_vial, nombre_via)``.
    """
    if thoroughfare is None or pd.isna(thoroughfare):
        return None, None
    s = " ".join(str(thoroughfare).split())
    u = s.upper()
    for street_type in _CARTOCIUDAD_RAW_STREET_TYPES_BY_LENGTH:
        if u == street_type:
            return street_type, None
        if u.startswith(street_type + " "):
            return street_type, s[len(street_type) + 1:]
    first, _, rest = s.partition(" ")
    if rest and _resolve_street_type_token(first.upper()) is not None:
        return first.upper(), rest
    return None, s or None


def _uninvert_ine_name(name):
    """INE lists articles last ("Roda, La", "Atzúbia, l'"); put them first, per part."""
    parts = []
    for part in str(name).split("/"):
        m = re.match(r"^(.*), (\S+)$", part.strip())
        if m:
            part = m.group(2) + m.group(1) if m.group(2).endswith("'") else f"{m.group(2)} {m.group(1)}"
        parts.append(part.strip())
    return "/".join(parts)


_INE_MUNICIPALITY_LOOKUP = None


def _ine_municipality_lookup(timeout=60):
    """Return ``{(province_code, normalised name): ine_code}`` from INE's dictionary.

    Uses the most recent ``diccionarioYY.xlsx`` published by INE (cached per process).
    """
    global _INE_MUNICIPALITY_LOOKUP
    if _INE_MUNICIPALITY_LOOKUP is None:
        year = time.localtime().tm_year % 100
        last_error = None
        for yy in (year, year - 1, year - 2):
            try:
                r = requests.get(f"https://www.ine.es/daco/daco42/codmun/diccionario{yy:02d}.xlsx",
                                 verify=utils.ca_bundle(), timeout=timeout)
                r.raise_for_status()
                df = pd.read_excel(io.BytesIO(r.content), header=1, dtype=str)
                break
            except Exception as e:
                last_error = e
        else:
            raise RuntimeError(f"could not download the INE municipality dictionary: {last_error}")
        cpro = df["CPRO"].str.zfill(2)
        ine = cpro + df["CMUN"].str.zfill(3)
        names = df["NOMBRE"].map(_uninvert_ine_name).map(_normalize_province_name)
        _INE_MUNICIPALITY_LOOKUP = dict(zip(zip(cpro, names), ine))
    return _INE_MUNICIPALITY_LOOKUP


def _cartociudad_api_page(session, province_name, offset, timeout, max_retries):
    params = {"f": "json", "limit": CARTOCIUDAD_API_PAGE_SIZE, "offset": offset,
              "component_AdminUnitName_3": province_name}
    for attempt in range(1, max_retries + 1):
        try:
            r = session.get(CARTOCIUDAD_API_URL, params=params, timeout=timeout)
            r.raise_for_status()
            features = r.json()["features"]
            break
        except Exception:
            if attempt == max_retries:
                raise
            time.sleep(min(2 ** attempt, 30))
    rows = []
    for f in features:
        p = f["properties"]
        lon, lat = f["geometry"]["coordinates"][:2]
        rows.append((f["id"], p.get("component_ThoroughfareName"),
                     p.get("locator_designator_addressNumber"),
                     p.get("locator_designator_addressNumberExtension"),
                     p.get("component_AddressAreaName"), p.get("component_PostalDescriptor"),
                     p.get("component_AdminUnitName_4"), p.get("component_AdminUnitName_3"),
                     p.get("component_AdminUnitName_2"), p.get("dataProvider"),
                     p.get("beginLifespanVersion"), lon, lat))
    return rows


def cartociudad_api_downloader(gpkg_path, province_code, timeout=300, max_retries=4):
    """Download one province of CartoCiudad addresses from the IDEE OGC API-Features.

    Fallback for :func:`cartociudad_downloader` when the CNIG download center is
    unreachable. Writes ``gpkg_path`` with a ``portalpk_publi`` layer in the
    CNIG GeoPackage schema (see the module notes above for the field mapping).

    Parameters
    ----------
    gpkg_path : str
        Output GeoPackage path (``{cartociudad_dir}/{province_code}.gpkg``).
    province_code : str
        2-digit INE province code.
    timeout : int, default 300
        Per-page request timeout in seconds.
    max_retries : int, default 4
        Attempts per page before giving up.

    Returns
    -------
    None
    """
    province_name = CARTOCIUDAD_API_PROVINCE_NAMES[province_code]
    session = requests.Session()
    session.headers.update({"User-Agent": CARTOCIUDAD_USER_AGENT})
    r = session.get(CARTOCIUDAD_API_URL, timeout=timeout,
                    params={"f": "json", "limit": 1, "component_AdminUnitName_3": province_name})
    r.raise_for_status()
    n = r.json().get("numberMatched") or 0
    if n == 0:
        raise RuntimeError(f"API-Features returned no addresses for province '{province_name}'")

    offsets = range(0, n, CARTOCIUDAD_API_PAGE_SIZE)
    rows = []
    with ThreadPoolExecutor(max_workers=CARTOCIUDAD_API_WORKERS) as pool:
        futures = [pool.submit(_cartociudad_api_page, session, province_name, o, timeout, max_retries)
                   for o in offsets]
        for fut in tqdm(as_completed(futures), total=len(futures),
                        desc=utils.log_desc(f"CartoCiudad API-Features ({province_name})"), leave=False):
            rows.extend(fut.result())
    if len(rows) != n:
        raise RuntimeError(f"API-Features returned {len(rows)} of {n} addresses")

    df = pd.DataFrame(rows, columns=[
        "id_porpk", "thoroughfare", "numero", "extension", "poblacion", "cod_postal",
        "municipio", "provincia", "comunidad_autonoma", "fuente_datos",
        "fecha_modificacion", "lon", "lat"])
    df = df.drop_duplicates("id_porpk")
    df["id_porpk"] = df["id_porpk"].str.removeprefix("AD_ADDRESS_PPK_")
    split = {t: split_cartociudad_thoroughfare(t) for t in df["thoroughfare"].dropna().unique()}
    df["tipo_vial"] = df["thoroughfare"].map(lambda t: split.get(t, (None, None))[0])
    df["nombre_via"] = df["thoroughfare"].map(lambda t: split.get(t, (None, None))[1])

    lookup = _ine_municipality_lookup()
    mun_to_ine = {m: lookup.get((province_code, _normalize_province_name(m)))
                  for m in df["municipio"].dropna().unique()}
    unmatched = sorted(m for m, code in mun_to_ine.items() if code is None)
    if unmatched:
        utils.log_detail(
            f"Warning: {len(unmatched)} CartoCiudad municipality name(s) in province {province_code} "
            f"not found in the INE dictionary; their addresses get no INE code: {unmatched[:10]}")
    df["ine_mun"] = df["municipio"].map(mun_to_ine)
    is_pk = (df["fuente_datos"].fillna("").str.startswith(_CARTOCIUDAD_PK_SOURCE_PREFIX)
             & df["tipo_vial"].isin(_CARTOCIUDAD_PK_STREET_TYPES))
    df["tipo"] = is_pk.map({True: "PK", False: "Portal"})
    df["id_pob"] = None

    gdf = gpd.GeoDataFrame(
        df[["id_porpk", "tipo", "tipo_vial", "nombre_via", "numero", "extension", "id_pob",
            "poblacion", "cod_postal", "ine_mun", "municipio", "provincia",
            "comunidad_autonoma", "fuente_datos", "fecha_modificacion"]],
        geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs="EPSG:4326")
    part_path = os.path.splitext(gpkg_path)[0] + ".part.gpkg"
    try:
        gdf.to_file(part_path, layer=CARTOCIUDAD_ADDRESS_LAYER, driver="GPKG")
        os.replace(part_path, gpkg_path)
    finally:
        if os.path.exists(part_path):
            os.remove(part_path)


def read_dataspace_credentials(client_name="hypercadaster_ES", filepath=os.path.expanduser("~/.dataspaces")):
    """
    Reads clientId and clientSecret from ~/.dataspaces for a given client name.
    """
    creds = {}
    current_client = None
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line.startswith("client:"):
                current_client = line.split(":", 1)[1].strip()
            elif line.startswith("clientId:") and current_client == client_name:
                creds["client_id"] = line.split(":", 1)[1].strip()
            elif line.startswith("clientSecret:") and current_client == client_name:
                creds["client_secret"] = line.split(":", 1)[1].strip()
    if "client_id" not in creds or "client_secret" not in creds:
        raise RuntimeError(f"Credentials for client '{client_name}' not found in {filepath}")
    return creds

def get_dataspace_token(client_id, client_secret):
    """
    Requests an OAuth2 access token using client credentials.
    """
    token_url = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    payload = {
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret
    }
    response = requests.post(token_url, data=payload)
    if response.status_code != 200:
        raise RuntimeError(f"Failed to get access token ({response.status_code}): {response.text}")
    return response.json()["access_token"]


def _is_readable_raster(path):
    """Return True if ``path`` is a raster whose pixel data can be fully read.

    Opening a GeoTIFF succeeds even when its strips are truncated; the corruption
    only surfaces on read, so this actually reads the first band to validate it.
    """
    try:
        with rasterio.open(path) as ds:
            ds.read(1)
        return True
    except Exception:
        return False


#: Copernicus DEM GLO-30 on the AWS Registry of Open Data (1° COGs, no login).
AWS_DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/"
               "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM/"
               "Copernicus_DSM_COG_10_{ns}{lat:02d}_00_{ew}{lon:03d}_00_DEM.tif")


def _dem_tile_from_aws(t_bbox, path, res=0.0003):
    """One DEM tile (``t_bbox`` on the grid of :func:`download_DEM_raster`) from
    the Copernicus GLO-30 COGs on AWS, resampled bilinearly to ``res`` degrees
    and written to ``path``; 0 over the sea (where there is no COG)."""
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, Resampling
    w = int(round((t_bbox[2] - t_bbox[0]) / res))
    h = int(round((t_bbox[3] - t_bbox[1]) / res))
    transform = from_origin(t_bbox[0], t_bbox[3], res, res)
    out = np.full((h, w), np.nan, dtype="float32")
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4",
               GDAL_HTTP_RETRY_DELAY="2", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")
    with rasterio.Env(**env):
        for lat in range(math.floor(t_bbox[1]), math.ceil(t_bbox[3])):
            for lon in range(math.floor(t_bbox[0]), math.ceil(t_bbox[2])):
                url = AWS_DEM_URL.format(ns="N" if lat >= 0 else "S", lat=abs(lat),
                                         ew="E" if lon >= 0 else "W", lon=abs(lon))
                if requests.head(url, timeout=60).status_code != 200:
                    continue                                    # sea: no tile
                part = np.full((h, w), np.nan, dtype="float32")
                with rasterio.open(f"/vsicurl/{url}") as src:
                    reproject(rasterio.band(src, 1), part, dst_transform=transform,
                              dst_crs="EPSG:4326", dst_nodata=np.nan,
                              resampling=Resampling.bilinear)
                out = np.where(np.isnan(out), part, out)
    out = np.nan_to_num(out, nan=0.0)
    with rasterio.open(path, "w", driver="GTiff", width=w, height=h, count=1,
                       dtype="float32", crs="EPSG:4326", transform=transform,
                       compress="deflate") as dst:
        dst.write(out, 1)


def download_DEM_raster(raster_dir, bbox, instance="COPERNICUS_30", max_pixels=2500):
    """Download the Copernicus DEM for ``bbox`` as a mosaic of grid tiles.

    Tiles are fetched from the Copernicus dataspace process API (requires
    ``~/.dataspaces`` credentials) or, when it refuses the request (no
    credentials, an exhausted quota: HTTP 401/403) and the instance is
    ``COPERNICUS_30``, from the same GLO-30 DEM on the AWS Registry of Open Data
    (:func:`_dem_tile_from_aws`). They are cached under ``{raster_dir}/tiles`` and
    merged into ``{raster_dir}/DEM.tif``. Each tile is streamed to a temporary
    ``.part`` file, verified to be a readable GeoTIFF and atomically renamed on
    success, and transient failures (dropped connections, HTTP 429/5xx, corrupt
    payloads) are retried with exponential backoff. Cached tiles are re-validated
    on every run and re-downloaded if corrupt — so a flaky download can never
    leave (or keep) a bad tile that breaks the merge.

    Parameters
    ----------
    raster_dir : str
        Output directory (``tiles/`` subfolder + merged ``DEM.tif``).
    bbox : sequence[float]
        Area of interest ``[min_lon, min_lat, max_lon, max_lat]``.
    instance : str, default "COPERNICUS_30"
        DEM instance (e.g. 30 m Copernicus GLO-30).
    max_pixels : int, default 2500
        Target tile size in pixels, controlling the global grid resolution.

    Returns
    -------
    str
        Path to the merged ``DEM.tif``.
    """
    os.makedirs(raster_dir, exist_ok=True)
    tiles_dir = os.path.join(raster_dir, "tiles")
    os.makedirs(tiles_dir, exist_ok=True)

    utils.log_step(f"Requesting DEM for area: {bbox} with instance {instance}")

    headers, use_aws = None, False

    def _to_aws(why):
        utils.log_detail(f"DEM: Copernicus dataspace unavailable ({why}); "
                         f"using the GLO-30 tiles on AWS Open Data")
        return True

    # --- Global grid resolution ---
    grid_res = max_pixels * 0.0003

    # --- Compute tiles aligned to global grid ---
    minx_idx = math.floor(bbox[0] / grid_res)
    maxx_idx = math.ceil(bbox[2] / grid_res)
    miny_idx = math.floor(bbox[1] / grid_res)
    maxy_idx = math.ceil(bbox[3] / grid_res)

    tiles = []
    for i in range(minx_idx, maxx_idx):
        for j in range(miny_idx, maxy_idx):
            t_minx = i * grid_res
            t_maxx = (i + 1) * grid_res
            t_miny = j * grid_res
            t_maxy = (j + 1) * grid_res
            tiles.append([t_minx, t_miny, t_maxx, t_maxy])

    tile_files = []

    evalscript = """
    //VERSION=3
    function setup() {
      return {
        input: ["DEM"],
        output: { bands: 1, sampleType: "FLOAT32" }
      };
    }

    function evaluatePixel(sample) {
      return [sample.DEM];  // positive above sea level, negative below
    }
    """

    url = "https://sh.dataspace.copernicus.eu/api/v1/process"

    for idx, t_bbox in enumerate(tiles):
        tile_name = f"{t_bbox[1]:.6f}_{t_bbox[0]:.6f}_{t_bbox[3]:.6f}_{t_bbox[2]:.6f}.tif"
        tile_path = os.path.join(tiles_dir, tile_name)

        # Reuse a cached tile only if it is a fully readable GeoTIFF; a corrupt
        # or truncated tile (e.g. left by an interrupted earlier run) is dropped
        # and re-downloaded rather than crashing the later merge.
        if os.path.exists(tile_path) and not _is_readable_raster(tile_path):
            utils.log_detail(f"DEM tile {tile_name}: cached file corrupt, re-downloading")
            try:
                os.remove(tile_path)
            except OSError:
                pass

        if not os.path.exists(tile_path) and not use_aws and headers is None:
            try:
                creds = read_dataspace_credentials("hypercadaster_ES")
                access_token = get_dataspace_token(creds["client_id"], creds["client_secret"])
                headers = {"Authorization": f"Bearer {access_token}"}
            except (OSError, KeyError, RuntimeError) as e:
                if instance != "COPERNICUS_30":
                    raise
                use_aws = _to_aws(type(e).__name__)

        if not os.path.exists(tile_path) and use_aws:
            _dem_tile_from_aws(t_bbox, tile_path + ".part")
            os.replace(tile_path + ".part", tile_path)

        if not os.path.exists(tile_path):
            request_payload = {
                "input": {
                    "bounds": {"properties": {"crs": "http://www.opengis.net/def/crs/OGC/1.3/CRS84"},
                               "bbox": t_bbox},
                    "data": [{"type": "dem",
                              "dataFilter": {"demInstance": instance},
                              "processing": {"upsampling": "BILINEAR", "downsampling": "BILINEAR"}}]
                },
                "output": {"resx": 0.0003, "resy": 0.0003,
                           "responses": [{"identifier": "default", "format": {"type": "image/tiff"}}]},
                "evalscript": evalscript
            }

            # Stream to a temporary file, verify it is a readable GeoTIFF, then
            # atomically rename — so an interrupted or corrupt download never
            # leaves a bad tile that a later run would blindly reuse. Retry
            # transient failures (dropped connections, 429/5xx, corrupt payload)
            # with exponential backoff.
            part_path = tile_path + ".part"
            max_retries = 4
            for attempt in range(1, max_retries + 1):
                try:
                    response = requests.post(url, json=request_payload, headers=headers,
                                             stream=True, timeout=120)
                    if response.status_code in (429, 500, 502, 503, 504):
                        raise requests.exceptions.RequestException(
                            f"transient DEM status {response.status_code}")
                    if response.status_code in (401, 403) and instance == "COPERNICUS_30":
                        use_aws = _to_aws(f"HTTP {response.status_code}")
                        _dem_tile_from_aws(t_bbox, part_path)
                        os.replace(part_path, tile_path)
                        break
                    if response.status_code != 200:
                        raise RuntimeError(
                            f"DEM request failed ({response.status_code}): {response.text[:200]}")
                    with open(part_path, "wb") as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            if chunk:
                                f.write(chunk)
                    if not _is_readable_raster(part_path):
                        raise requests.exceptions.RequestException(
                            "downloaded tile is not a readable GeoTIFF")
                    os.replace(part_path, tile_path)
                    break
                except requests.exceptions.RequestException as e:
                    if os.path.exists(part_path):
                        try:
                            os.remove(part_path)
                        except OSError:
                            pass
                    if attempt == max_retries:
                        raise RuntimeError(
                            f"DEM tile {tile_name} failed after {max_retries} attempts: {e}"
                        ) from e
                    sleep_s = min(2 ** attempt, 30)
                    utils.log_detail(
                        f"DEM tile {tile_name}: {type(e).__name__}, retry "
                        f"{attempt}/{max_retries - 1} in {sleep_s}s")
                    time.sleep(sleep_s)

        tile_files.append(tile_path)

    # --- Merge tiles ---
    src_files_to_mosaic = [rasterio.open(f) for f in tile_files]
    mosaic, out_trans = merge(src_files_to_mosaic)

    out_meta = src_files_to_mosaic[0].meta.copy()
    out_meta.update({"height": mosaic.shape[1],
                     "width": mosaic.shape[2],
                     "transform": out_trans})

    merged_path = os.path.join(raster_dir, "DEM.tif")
    with rasterio.open(merged_path, "w", **out_meta) as dest:
        dest.write(mosaic)

    utils.log_detail(f"DEM merged and saved to {merged_path}")
    return merged_path

def load_and_transform_barcelona_ground_premises(open_data_layers_dir):
    """Load and normalise the Barcelona ground-floor commercial premises dataset.

    Reads ``barcelona_ground_premises.csv`` from ``open_data_layers_dir``
    (auto-detecting the encoding) and expands the ``Nom_Activitat`` activity
    labels into multilingual ``ca/es/en`` tagged strings for downstream joins.

    Parameters
    ----------
    open_data_layers_dir : str
        Directory holding the downloaded Barcelona open-data CSVs.

    Returns
    -------
    pandas.DataFrame
        The premises table with normalised activity labels.
    """
    ground_premises = pd.read_csv(
        filepath_or_buffer=f"{open_data_layers_dir}/barcelona_ground_premises.csv",
        encoding=from_path(f"{open_data_layers_dir}/barcelona_ground_premises.csv").best().encoding,
        on_bad_lines='skip',
        sep=",", low_memory=False)
    ground_premises["Nom_Activitat"] = ground_premises["Nom_Activitat"].replace(
        {
            'Activitats emmagatzematge': "Activitats d'emmagatzematge@ca\tActividades de almacenamiento@es\tStorage activities@en",
            'Ensenyament': "Ensenyament@ca\tEnseñanza@es\tEducation@en",
            'Serveis a les empreses i oficines': "Serveis a les empreses i oficines@ca\tServicios a empresas y oficinas@es\tBusiness and office services@en",
            'Arts gràfiques': "Arts gràfiques@ca\tArtes gráficas@es\tGraphic arts@en",
            'Activitats de la construcció': "Activitats de la construcció@ca\tActividades de construcción@es\tConstruction activities@en",
            'Reparacions (Electrodomèstics i automòbils)': "Reparacions (Electrodomèstics i automòbils)@ca\tReparaciones (Electrodomésticos y automóviles)@es\tRepairs (Appliances and automobiles)@en",
            'Sanitat i assistència': "Sanitat i assistència@ca\tSanidad y asistencia@es\tHealthcare and assistance@en",
            'Maquinària': "Maquinària@ca\tMaquinaria@es\tMachinery@en",
            'Associacions': "Associacions@ca\tAsociaciones@es\tAssociations@en",
            'Locals buits en venda i lloguer – reanalisi': "Locals buits en venda i lloguer – reanalisi@ca\tLocales vacíos en venta y alquiler – reanálisis@es\tEmpty premises for sale and rent – reanalysis@en",
            'Vehicles': "Vehicles@ca\tVehículos@es\tVehicles@en",
            'Vestir': "Vestir@ca\tVestimenta@es\tClothing@en",
            'Restaurants': "Restaurants@ca\tRestaurantes@es\tRestaurants@en",
            'Pàrquings i garatges': "Pàrquings i garatges@ca\tAparcamientos y garajes@es\tParking and garages@en",
            'Locutoris': "Locutoris@ca\tLocutorios@es\tCall centers@en",
            'Autoservei / Supermercat': "Autoservei / Supermercat@ca\tAutoservicio / Supermercado@es\tSelf-service / Supermarket@en",
            'Altres': "Altres@ca\tOtros@es\tOthers@en",
            'Activitats industrials': "Activitats industrials@ca\tActividades industriales@es\tIndustrial activities@en",
            'Locals buits en venda': "Locals buits en venda@ca\tLocales vacíos en venta@es\tEmpty premises for sale@en",
            'Bars / CIBERCAFÈ': "Bars / CIBERCAFÈ@ca\tBares / CIBERCAFÉ@es\tBars / CYBERCAFÉ@en",
            'Farmàcies PARAFARMÀCIA': "Farmàcies PARAFARMÀCIA@ca\tFarmacias PARAFARMACIA@es\tPharmacies and para-pharmacies@en",
            'Arranjaments': "Arranjaments@ca\tArreglos@es\tAlterations@en",
            'Equipaments culturals i recreatius': "Equipaments culturals i recreatius@ca\tEquipamientos culturales y recreativos@es\tCultural and recreational facilities@en",
            "Centres d'estètica": "Centres d'estètica@ca\tCentros de estética@es\tAesthetic centers@en",
            'Serveis Socials': "Serveis Socials@ca\tServicios Sociales@es\tSocial services@en",
            'Fruites i verdures': "Fruites i verdures@ca\tFrutas y verduras@es\tFruits and vegetables@en",
            'Joieria, rellotgeria i bijuteria': "Joieria, rellotgeria i bijuteria@ca\tJoyería, relojería y bisutería@es\tJewelry, watches, and costume jewelry@en",
            'Perruqueries': "Perruqueries@ca\tPeluquerías@es\tHairdressing@en",
            'Drogueria i perfumeria': "Drogueria i perfumeria@ca\tDroguería y perfumería@es\tDrugstore and perfumery@en",
            'Material equipament llar': "Material equipament llar@ca\tMaterial de equipamiento del hogar@es\tHome equipment materials@en",
            'Basars': "Basars@ca\tBazares@es\tBazaars@en",
            'Pa, pastisseria i làctics': "Pa, pastisseria i làctics@ca\tPan, pastelería y lácteos@es\tBread, pastries, and dairy@en",
            'Activitats de transport': "Activitats de transport@ca\tActividades de transporte@es\tTransport activities@en",
            'Mobles i articles fusta i metall': "Mobles i articles fusta i metall@ca\tMuebles y artículos de madera y metal@es\tFurniture and wood/metal goods@en",
            'Serveis de telecomunicacions': "Serveis de telecomunicacions@ca\tServicios de telecomunicaciones@es\tTelecommunication services@en",
            'Plats preparats (no degustació)': "Plats preparats (no degustació)@ca\tPlatos preparados (sin degustación)@es\tPrepared dishes (no tasting)@en",
            'Bars especials amb actuació / Bars musicals / Discoteques /PUB': "Bars especials amb actuació / Bars musicals / Discoteques /PUB@ca\tBares especiales con actuación / Bares musicales / Discotecas / PUB@es\tSpecial bars with live performance / Music bars / Nightclubs / PUB@en",
            'Parament ferreteria': "Parament ferreteria@ca\tSuministros de ferretería@es\tHardware supplies@en",
            'Serveis de menjar take away MENJAR RÀPID': "Serveis de menjar take away MENJAR RÀPID@ca\tServicios de comida para llevar / Comida rápida@es\tTake-away / Fast food services@en",
            'Locals buits en lloguer': "Locals buits en lloguer@ca\tLocales vacíos en alquiler@es\tEmpty premises for rent@en",
            'Tintoreries': "Tintoreries@ca\tTintorerías@es\tDry cleaners@en",
            "serveis d'allotjament": "serveis d'allotjament@ca\tservicios de alojamiento@es\tAccommodation services@en",
            'Altres equipaments esportius': "Altres equipaments esportius@ca\tOtros equipamientos deportivos@es\tOther sports facilities@en",
            'Carn i Porc': "Carn i Porc@ca\tCarne y cerdo@es\tMeat and pork@en",
            'Begudes': "Begudes@ca\tBebidas@es\tBeverages@en",
            'Herbolaris, dietètica i NUTRICIÓ': "Herbolaris, dietètica i NUTRICIÓ@ca\tHerbolarios, dietética y NUTRICIÓN@es\tHerbalists, dietetics, and NUTRITION@en",
            'Informàtica': "Informàtica@ca\tInformática@es\tComputing@en",
            'Aparells domèstics': "Aparells domèstics@ca\tAparatos domésticos@es\tHousehold appliances@en",
            'Veterinaris / Mascotes': "Veterinaris / Mascotes@ca\tVeterinarios / Mascotas@es\tVeterinarians / Pets@en",
            'Música': "Música@ca\tMúsica@es\tMusic@en",
            'Finances i assegurances': "Finances i assegurances@ca\tFinanzas y seguros@es\tFinance and insurance@en",
            'Activitats immobiliàries': "Activitats immobiliàries@ca\tActividades inmobiliarias@es\tReal estate activities@en",
            'Equipaments religiosos': "Equipaments religiosos@ca\tEquipamientos religiosos@es\tReligious facilities@en",
            'Joguines i esports': "Joguines i esports@ca\tJuguetes y deportes@es\tToys and sports@en",
            'Manteniment, neteja i similars': "Manteniment, neteja i similars@ca\tMantenimiento, limpieza y similares@es\tMaintenance, cleaning, and similar@en",
            'Administració': "Administració@ca\tAdministración@es\tAdministration@en",
            'Fotografia': "Fotografia@ca\tFotografía@es\tPhotography@en",
            'Gimnàs /fitnes': "Gimnàs /fitnes@ca\tGimnasio / fitness@es\tGym / Fitness@en",
            'Locals buits en venda i lloguer': "Locals buits en venda i lloguer@ca\tLocales vacíos en venta y alquiler@es\tEmpty premises for sale and rent@en",
            'Combustibles i carburants': "Combustibles i carburants@ca\tCombustibles y carburantes@es\tFuels and combustibles@en",
            'Fabricació tèxtil': "Fabricació tèxtil@ca\tFabricación textil@es\tTextile manufacturing@en",
            'Tabac i articles fumadors': "Tabac i articles fumadors@ca\tTabaco y artículos de fumadores@es\tTobacco and smoking articles@en",
            'Merceria': "Merceria@ca\tMercería@es\tHaberdashery@en",
            'Floristeries': "Floristeries@ca\tFloristerías@es\tFlorists@en",
            'Llibres, diaris i revistes': "Llibres, diaris i revistes@ca\tLibros, diarios y revistas@es\tBooks, newspapers, and magazines@en",
            'Òptiques': "Òptiques@ca\tÓpticas@es\tOptics@en",
            'Ous i aus': "Ous i aus@ca\tHuevos y aves@es\tEggs and poultry@en",
            'Agències de viatge': "Agències de viatge@ca\tAgencias de viaje@es\tTravel agencies@en",
            'Souvenirs': "Souvenirs@ca\tSouvenirs@es\tSouvenirs@en",
            'Calçat i pell': "Calçat i pell@ca\tCalzado y piel@es\tFootwear and leather@en",
            'Xocolateries / Geladeries / Degustació': "Xocolateries / Geladeries / Degustació@ca\tChocolaterías / Heladerías / Degustación@es\tChocolate shops / Ice cream parlors / Tasting@en",
            'Segells, monedes i antiguitats': "Segells, monedes i antiguitats@ca\tSellos, monedas y antigüedades@es\tStamps, coins, and antiques@en",
            'Peix i marisc': "Peix i marisc@ca\tPescado y marisco@es\tFish and seafood@en",
            'serveis de menjar i begudes': "serveis de menjar i begudes@ca\tservicios de comida y bebidas@es\tFood and beverage services@en",
            'Altres ( per exemple VENDING)': "Altres ( per exemple VENDING)@ca\tOtros (por ejemplo, VENDING)@es\tOthers (e.g., VENDING)@en",
            'altres': "altres@ca\totros@es\tothers@en",
            'Resta alimentació': "Resta alimentació@ca\tResto alimentación@es\tOther food products@en",
            'Souvenirs i basars': "Souvenirs i basars@ca\tSouvenirs y bazares@es\tSouvenirs and bazaars@en",
            'Grans magatzems i hipermercats': "Grans magatzems i hipermercats@ca\tGrandes almacenes e hipermercados@es\tDepartment stores and hypermarkets@en"
        }
    )
    ground_premises = ground_premises.groupby("Referencia_Cadastral").agg(
        cases=('Referencia_Cadastral', 'size'),
        ground_premises_activities=('Nom_Activitat', lambda x: list(x)),
        ground_premises_names=('Nom_Local', lambda x: list(x)),
        ground_premises_last_revision=('Data_Revisio', 'max')
    ).reset_index().rename({"Referencia_Cadastral": "building_reference",
                            "cases": "number_of_ground_premises",
                            "last_revision": "last_revision_ground_premises"}, axis=1)
    ground_premises["building_reference"] = ground_premises["building_reference"].astype(str)

    return ground_premises

# Estructura de los ficheros .CAT
# Transposicion literal de la especificacion (salvo error u omision):
# https://www.catastro.hacienda.gob.es/documentos/formatos_intercambio/catastro_fin_cat_2006.pdf
catstruct = PrettyDict()
"""Fixed-width field layout of the Spanish cadastral **CAT** file, keyed by
record type.

Each record type maps to a list of field descriptors
``[start_column, length, kind, field_name, polars_dtype]`` where ``kind`` is
``'N'`` (numeric) or ``'X'`` (text). Record types: ``1`` header, ``11`` parcel,
``13`` unit, ``14`` construction/space, ``15`` real-estate unit, ``16``/``17``
cultivation, ``46``/``47`` addresses, ``90`` trailer. Consumed by
:func:`parse_CAT_file`.
"""
catstruct[1] = [
    [3, 1, 'X', 'tipo_entidad_generadora',pl.Utf8],
    [4, 9, 'N', 'codigo_entidad_generadora',pl.Utf8],
    [13, 27, 'X', 'nombre_entidad_generadora',pl.Utf8],
    [40, 8, 'N', 'fecha_generacion_fichero',pl.Utf8],
    [48, 6, 'N', 'hora_generacion_fichero',pl.Utf8],
    [54, 4, 'X', 'tipo_fichero',pl.Utf8],
    [58, 39, 'X', 'descripcion_contenido_fichero',pl.Utf8],
    [97, 21, 'X', 'nombre_fichero',pl.Utf8],
    [118, 3, 'N', 'codigo_entidad_destinataria',pl.Utf8],
    [121, 8, 'N', 'fecha_inicio_periodo',pl.Utf8],
    [129, 8, 'N', 'fecha_finalizacion_periodo',pl.Utf8]
]

# 11 - Registro de Finca
catstruct[11] = [
    [24, 2, 'N', 'codigo_delegacion_meh',pl.Utf8],
    [26, 3, 'N', 'codigo_municipio_dgc',pl.Utf8],
    [31, 14, 'X', 'parcela_catastral',pl.Utf8],
    [51, 2, 'N', 'codigo_provincia_ine',pl.Utf8],
    [53, 25, 'X', 'nombre_provincia',pl.Utf8],
    [78, 3, 'N', 'codigo_municipio_dgc_2',pl.Utf8],
    [81, 3, 'N', 'codigo_municipio_ine',pl.Utf8],
    [84, 40, 'X', 'nombre_municipio',pl.Utf8],
    [124, 30, 'X', 'nombre_entidad_menor',pl.Utf8],
    [154, 5, 'N', 'codigo_via_publica_dgc',pl.Utf8],
    [159, 5, 'X', 'tipo_via',pl.Utf8],
    [164, 25, 'X', 'nombre_via',pl.Utf8],
    [189, 4, 'N', 'primer_numero_policia',pl.Utf8],
    [193, 1, 'X', 'primera_letra',pl.Utf8],
    [194, 4, 'N', 'segundo_numero_policia',pl.Utf8],
    [198, 1, 'X', 'segunda_letra',pl.Utf8],
    [199, 5, 'N', 'kilometro_por_cien',pl.Utf8],
    [204, 4, 'X', 'bloque',pl.Utf8],
    [216, 25, 'X', 'direccion_no_estructurada',pl.Utf8],
    [241, 5, 'N', 'codigo_postal',pl.Utf8],
    [246, 2, 'X', 'distrito_municipal',pl.Utf8],
    [248, 3, 'N', 'codigo_municipio_origen_caso_agregacion_dgc',pl.Utf8],
    [251, 2, 'N', 'codigo_zona_concentracion',pl.Utf8],
    [253, 3, 'N', 'codigo_poligono',pl.Utf8],
    [256, 5, 'N', 'codigo_parcela',pl.Utf8],
    [261, 5, 'X', 'codigo_paraje_dgc',pl.Utf8],
    [266, 30, 'X', 'nombre_paraje',pl.Utf8],
    [296, 10, 'N', 'superficie_finca_o_parcela_catastral_m2',pl.Float32],
    [306, 7, 'N', 'superficie_construida_total',pl.Float32],
    [313, 7, 'N', 'superficie_construida_sobre_rasante',pl.Float32],
    [320, 7, 'N', 'superficie_construida_bajo_rasante',pl.Float32],
    [327, 7, 'N', 'superficie_cubierta',pl.Float32],
    [334, 9, 'N', 'coordenada_x_por_cien',pl.Float64],  # Float32 would round y (~4.6e8 cm) to ~0.3 m
    [343, 10, 'N', 'coordenada_y_por_cien',pl.Float64],
    [582, 20, 'X', 'referencia_catastral_bice',pl.Utf8],
    [602, 65, 'X', 'denominacion_bice',pl.Utf8],
    [667, 10, 'X', 'codigo_epsg',pl.Utf8]
]

# 13 - Registro de Unidad Constructiva
catstruct[13] = [
    [24, 2, 'N', 'codigo_delegacion_meh',pl.Utf8],
    [26, 3, 'N', 'codigo_municipio_dgc',pl.Utf8],
    [29, 2, 'X', 'clase_unidad_constructiva',pl.Utf8],
    [31, 14, 'X', 'parcela_catastral',pl.Utf8],
    [45, 4, 'X', 'codigo_unidad_constructiva',pl.Utf8],
    [51, 2, 'N', 'codigo_provincia_ine',pl.Utf8],
    [53, 25, 'X', 'nombre_provincia',pl.Utf8],
    [78, 3, 'N', 'codigo_municipio_dgc_2',pl.Utf8],
    [81, 3, 'N', 'codigo_municipio_ine',pl.Utf8],
    [84, 40, 'X', 'nombre_municipio',pl.Utf8],
    [124, 30, 'X', 'nombre_entidad_menor',pl.Utf8],
    [154, 5, 'N', 'codigo_via_publica_dgc',pl.Utf8],
    [159, 5, 'X', 'tipo_via',pl.Utf8],
    [164, 25, 'X', 'nombre_via',pl.Utf8],
    [189, 4, 'N', 'primer_numero_policia',pl.Utf8],
    [193, 1, 'X', 'primera_letra',pl.Utf8],
    [194, 4, 'N', 'segundo_numero_policia',pl.Utf8],
    [198, 1, 'X', 'segunda_letra',pl.Utf8],
    [199, 5, 'N', 'kilometro_por_cien',pl.Utf8],
    [216, 25, 'X', 'direccion_no_estructurada',pl.Utf8],
    [296, 4, 'N', 'año_construccion',pl.Int16],
    [300, 1, 'X', 'exactitud_año_construccion',pl.Utf8],
    [301, 7, 'N', 'superficie_suelo_ocupado',pl.Float32],
    [308, 5, 'N', 'longitud_fachada_cm',pl.Float32],
    [410, 4, 'X', 'codigo_unidad_constructiva_matriz',pl.Utf8]
]

# 14 - Registro de Construccion
catstruct[14] = [
    [24, 2, 'N', 'delegation_meh_code', pl.Utf8],
    [26, 3, 'N', 'municipality_cadaster_code', pl.Utf8],
    [29, 2, 'X', 'real_estate_type', pl.Utf8],
    [31, 14, 'X', 'building_reference', pl.Utf8],
    [45, 4, 'N', 'element_reference',pl.Utf8],
    [51, 4, 'X', 'space1_reference',pl.Utf8],
    [59, 4, 'X', 'building_space_block_name',pl.Utf8],
    [63, 2, 'X', 'building_space_stair_name',pl.Utf8],
    [65, 3, 'X', 'building_space_floor_name',pl.Utf8],
    [68, 3, 'X', 'building_space_door_name',pl.Utf8],
    [71, 3, 'X', 'building_space_detailed_use_type', pl.Utf8],
    [74, 1, 'X', 'retrofitted', pl.Utf8],
    [75, 4, 'N', 'building_space_retroffiting_year', pl.Int16],
    [79, 4, 'N', 'building_space_effective_year', pl.Int16],
    [83, 1, 'X', 'local_interior_indicator', pl.Utf8],
    [84, 7, 'N', 'building_space_area_without_communal', pl.Float32],
    [91, 7, 'N', 'building_space_area_balconies_terraces', pl.Float32],
    [98, 7, 'N', 'building_space_area_imputable_to_other_floors', pl.Float32],
    [105, 5, 'X', 'building_space_typology', pl.Utf8],
    [112, 3, 'X', 'distribution_method_for_communal_areas', pl.Utf8]
]

building_space_detailed_use_types = {
  "A": "Storage",
  "AAL": "Warehouse",
  "AAP": "Parking",
  "AES": "Station",
  "AAV": "Parking in a household",
  "BCR": "Irrigation hut",
  "BCT": "Transformer hut",
  "BIG": "Livestock facilities",
  "C": "Commerce",
  "CAT": "Automobile commerce",
  "CBZ": "Bazaar commerce",
  "CCE": "Retail commerce",
  "CCL": "Shoe commerce",
  "CCR": "Butcher commerce",
  "CDM": "Personal/Home commerce",
  "CDR": "Drugstore commerce",
  "CFN": "Financial commerce",
  "CFR": "Pharmacy commerce",
  "CFT": "Plumbing commerce",
  "CGL": "Galleries commerce",
  "CIM": "Printing commerce",
  "CJY": "Jewelry commerce",
  "CLB": "Bookstore commerce",
  "CMB": "Furniture commerce",
  "CPA": "Wholesale commerce",
  "CPR": "Perfumery commerce",
  "CRL": "Watchmaking commerce",
  "CSP": "Supermarket commerce",
  "CTJ": "Fabric commerce",
  "E": "Education",
  "EBL": "Education (Library)",
  "EBS": "Basic education",
  "ECL": "Cultural house education",
  "EIN": "Institute education",
  "EMS": "Museum education",
  "EPR": "Professional education",
  "EUN": "University education",
  "IIM": "Chemical industry",
  "IMD": "Wood industry",
  "G": "Hotel",
  "GC1": "Hotel Cafe 1 Star",
  "GC2": "Hotel Cafe 2 Stars",
  "GC3": "Hotel Cafe 3 Stars",
  "GC4": "Hotel Cafe 4 Stars",
  "GC5": "Hotel Cafe 5 Stars",
  "GH1": "Hotel 1 Star",
  "GH2": "Hotel 2 Stars",
  "GH3": "Hotel 3 Stars",
  "GH4": "Hotel 4 Stars",
  "GH5": "Hotel 5 Stars",
  "GPL": "Luxury apartments",
  "GP1": "Luxury apartments 1 Star",
  "GP2": "Luxury apartments 2 Stars",
  "GP3": "Luxury apartments 3 Stars",
  "GR1": "Restaurant 1 Star",
  "GR2": "Restaurant 2 Stars",
  "GR3": "Restaurant 3 Stars",
  "GR4": "Restaurant 4 Stars",
  "GR5": "Restaurant 5 Stars",
  "GS1": "Hostel Standard 1",
  "GS2": "Hostel Standard 2",
  "GS3": "Hostel Standard 3",
  "GTL": "Luxury guesthouse",
  "GT1": "Luxury guesthouse 1 Star",
  "GT2": "Luxury guesthouse 2 Stars",
  "GT3": "Luxury guesthouse 3 Stars",
  "I": "Industry",
  "IAG": "Agricultural industry",
  "IAL": "Food industry",
  "IAR": "Farming industry",
  "IBB": "Beverage industry",
  "IBR": "Clay industry",
  "ICN": "Construction industry",
  "ICT": "Quarry/Mining industry",
  "IEL": "Electric industry",
  "O99": "Other office activities",
  "P": "Public",
  "IMN": "Manufacturing industry",
  "IMT": "Metal industry",
  "IMU": "Machinery industry",
  "IPL": "Plastics industry",
  "IPP": "Paper industry",
  "IPS": "Fishing industry",
  "IPT": "Petroleum industry",
  "ITB": "Tobacco industry",
  "ITX": "Textile industry",
  "IVD": "Glass industry",
  "JAM": "Oil mills",
  "JAS": "Sawmills",
  "JBD": "Wineries",
  "JCH": "Mushroom farms",
  "JGR": "Farms",
  "JIN": "Greenhouses",
  "K": "Sports",
  "KDP": "Sports facilities",
  "KES": "Stadium",
  "KPL": "Sports complex",
  "KPS": "Swimming pool",
  "M": "Undeveloped land",
  "O": "Office",
  "O02": "Superior office",
  "O03": "Medium office",
  "O06": "Medical/Law office",
  "O07": "Nursing office",
  "O11": "Teacher's office",
  "O13": "University professor office",
  "O15": "Writer's office",
  "O16": "Plastic arts office",
  "O17": "Musician's office",
  "O43": "Salesperson office",
  "O44": "Agent office",
  "O75": "Weaver's office",
  "O79": "Tailor's office",
  "O81": "Carpenter's office",
  "O88": "Jeweler's office",
  "YSC": "Other rescue facilities",
  "YSL": "Silos, solid storage",
  "YSN": "Other sanatorium",
  "YSO": "Other provincial union",
  "PAA": "Public town hall (<20,000)",
  "PAD": "Public courthouse",
  "PAE": "Public town hall (>20,000)",
  "PCB": "Public government hall",
  "PDL": "Public delegation",
  "PGB": "Government building",
  "PJA": "Regional court",
  "PJO": "Provincial court",
  "R": "Religious",
  "RBS": "Religious basilica",
  "RCP": "Religious chapel",
  "RCT": "Religious cathedral",
  "RER": "Religious hermitage",
  "RPR": "Religious parish",
  "RSN": "Religious sanctuary",
  "T": "Entertainment",
  "TAD": "Auditorium",
  "TCM": "Cinema",
  "TCN": "Cinema (undecorated)",
  "TSL": "Entertainment hall",
  "TTT": "Theater",
  "V": "Housing",
  "Y": "Other uses",
  "YAM": "Other outpatient clinic",
  "YCA": "Casino (<20,000)",
  "YCB": "Club",
  "YCE": "Casino (>20,000)",
  "YCL": "Clinic",
  "YDG": "Gas storage",
  "YDL": "Liquid storage tanks",
  "YDS": "Other dispensary",
  "YGR": "Daycare",
  "YHG": "Hygiene facilities",
  "YHS": "Hospital",
  "YJD": "Private garden (100%)",
  "YPO": "Porch (100%)",
  "YRS": "Residence",
  "YSA": "Local union",
  "YSP": "Colonnade (50%)",
  "YOU": "Urbanization works",
  "YTD": "Open terrace (100%)",
  "YTZ": "Covered terrace (100%)",
  "Z": "Other uses",
  "ZAM": "Outpatient clinic",
  "ZBE": "Ponds, tanks",
  "ZCA": "Casino (<20,000)",
  "ZCB": "Club",
  "ZCE": "Casino (>20,000)",
  "ZCL": "Clinic",
  "ZCT": "Quarries",
  "ZDE": "Water treatment plants",
  "ZDG": "Gas storage",
  "ZDL": "Liquid storage tanks",
  "ZDS": "Other dispensary",
  "ZGR": "Daycare",
  "ZGV": "Gravel pits",
  "ZHG": "Hygiene facilities",
  "ZHS": "Hospital",
  "ZMA": "Open-pit mines",
  "ZME": "Docks and piers",
  "ZPC": "Fish farms",
  "ZRS": "Residence",
  "ZSA": "Local union",
  "ZSC": "Other rescue facilities",
  "ZSL": "Silos, solid storage",
  "ZSN": "Other sanatorium",
  "ZSO": "Other provincial union",
  "ZVR": "Landfill"
}

building_space_detailed_use_types = PrettyDict(building_space_detailed_use_types)
"""Cadastral **detailed** space use-type code → English label (the short CAT
codes such as ``"A"`` → ``"Storage"``)."""

building_space_typologies = { #https://www.boe.es/buscar/act.php?id=BOE-A-1993-19265
    "PDEP": {
        "Use": "Unknown/Undefined",
        "UseLevel": 1,
        "UseClass": "Undefined Space",
        "UseClassModality": "No Classification",
        "ConstructionValue": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    },
    "0000": {
        "Use": "Unknown/Undefined",
        "UseLevel": 1,
        "UseClass": "Undefined Space",
        "UseClassModality": "No Classification",
        "ConstructionValue": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    },
    "0111": {
        "Use": "Residential",
        "UseLevel": 1,
        "UseClass": "Collective Urban Housing",
        "UseClassModality": "Open Building",
        "ConstructionValue": [1.65, 1.40, 1.20, 1.05, 0.95, 0.85, 0.75, 0.65, 0.55]
    },
    "0112": {
        "Use": "Residential",
        "UseLevel": 1,
        "UseClass": "Collective Urban Housing",
        "UseClassModality": "Closed Block",
        "ConstructionValue": [1.60, 1.35, 1.15, 1.00, 0.90, 0.80, 0.70, 0.60, 0.50]
    },
    "0113": {
        "Use": "Residential",
        "UseLevel": 1,
        "UseClass": "Collective Urban Housing",
        "UseClassModality": "Garages, Storage Rooms, and Premises in Structure",
        "ConstructionValue": [0.80, 0.70, 0.62, 0.53, 0.46, 0.40, 0.30, 0.26, 0.20]
    },
    "0121": {
        "Use": "Residential",
        "UseLevel": 1,
        "UseClass": "Single-Family Urban Housing",
        "UseClassModality": "Isolated or Semi-Detached Building",
        "ConstructionValue": [2.15, 1.80, 1.45, 1.25, 1.10, 1.00, 0.90, 0.80, 0.70]
    },
    "0122": {
        "Use": "Residential",
        "UseLevel": 1,
        "UseClass": "Single-Family Urban Housing",
        "UseClassModality": "Row or Closed Block",
        "ConstructionValue": [2.00, 1.65, 1.35, 1.15, 1.05, 0.95, 0.85, 0.75, 0.65]
    },
    "0123": {
        "Use": "Residential",
        "UseLevel": 1,
        "UseClass": "Single-Family Urban Housing",
        "UseClassModality": "Garages and Porches on Ground Floor",
        "ConstructionValue": [0.90, 0.85, 0.75, 0.65, 0.60, 0.55, 0.45, 0.40, 0.35]
    },
    "0131": {
        "Use": "Residential",
        "UseLevel": 1,
        "UseClass": "Rural Building",
        "UseClassModality": "Exclusive Housing Use",
        "ConstructionValue": [1.35, 1.20, 1.05, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40]
    },
    "0132": {
        "Use": "Residential",
        "UseLevel": 1,
        "UseClass": "Rural Building",
        "UseClassModality": "Annexes",
        "ConstructionValue": [0.70, 0.60, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20]
    },
    "0211": {
        "Use": "Industrial",
        "UseLevel": 3,
        "UseClass": "Manufacturing and Storage Sheds",
        "UseClassModality": "Single-Story Manufacturing",
        "ConstructionValue": [1.05, 0.90, 0.75, 0.60, 0.50, 0.45, 0.40, 0.37, 0.35]
    },
    "0212": {
        "Use": "Industrial",
        "UseLevel": 3,
        "UseClass": "Manufacturing and Storage Sheds",
        "UseClassModality": "Multi-Story Manufacturing",
        "ConstructionValue": [1.15, 1.00, 0.85, 0.70, 0.60, 0.55, 0.52, 0.50, 0.40]
    },
    "0213": {
        "Use": "Industrial",
        "UseLevel": 2,
        "UseClass": "Manufacturing and Storage Sheds",
        "UseClassModality": "Storage",
        "ConstructionValue": [0.85, 0.70, 0.60, 0.50, 0.45, 0.35, 0.30, 0.25, 0.20]
    },
    "0221": {
        "Use": "Industrial",
        "UseLevel": 2,
        "UseClass": "Garages and Parking Lots",
        "UseClassModality": "Garages",
        "ConstructionValue": [1.15, 1.00, 0.85, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20]
    },
    "0222": {
        "Use": "Industrial",
        "UseLevel": 2,
        "UseClass": "Garages and Parking Lots",
        "UseClassModality": "Parking Lots",
        "ConstructionValue": [0.60, 0.50, 0.45, 0.40, 0.35, 0.30, 0.20, 0.10, 0.05]
    },
    "0231": {
        "Use": "Industrial",
        "UseLevel": 2,
        "UseClass": "Transport Services",
        "UseClassModality": "Service Stations",
        "ConstructionValue": [1.80, 1.60, 1.40, 1.25, 1.20, 1.10, 1.00, 0.90, 0.80]
    },
    "0232": {
        "Use": "Industrial",
        "UseLevel": 2,
        "UseClass": "Transport Services",
        "UseClassModality": "Stations",
        "ConstructionValue": [2.55, 2.25, 2.00, 1.80, 1.60, 1.40, 1.25, 1.10, 1.00]
    },
    "0311": {
        "Use": "Offices",
        "UseLevel": 1,
        "UseClass": "Exclusive Building",
        "UseClassModality": "Multiple Offices",
        "ConstructionValue": [2.35, 2.00, 1.70, 1.50, 1.30, 1.15, 1.00, 0.90, 0.80]
    },
    "0312": {
        "Use": "Offices",
        "UseLevel": 1,
        "UseClass": "Exclusive Building",
        "UseClassModality": "Single Offices",
        "ConstructionValue": [2.55, 2.20, 1.85, 1.60, 1.40, 1.25, 1.10, 1.00, 0.90]
    },
    "0321": {
        "Use": "Offices",
        "UseLevel": 1,
        "UseClass": "Mixed Building",
        "UseClassModality": "Attached to Housing",
        "ConstructionValue": [2.05, 1.80, 1.50, 1.30, 1.10, 1.00, 0.90, 0.80, 0.70]
    },
    "0322": {
        "Use": "Offices",
        "UseLevel": 1,
        "UseClass": "Mixed Building",
        "UseClassModality": "Attached to Industry",
        "ConstructionValue": [1.40, 1.25, 1.10, 1.00, 0.85, 0.65, 0.55, 0.45, 0.35]
    },
    "0331": {
        "Use": "Offices",
        "UseLevel": 1,
        "UseClass": "Banking and Insurance",
        "UseClassModality": "In Exclusive Building",
        "ConstructionValue": [2.95, 2.65, 2.35, 2.10, 1.90, 1.70, 1.50, 1.35, 1.20]
    },
    "0332": {
        "Use": "Offices",
        "UseLevel": 1,
        "UseClass": "Banking and Insurance",
        "UseClassModality": "In Mixed Building",
        "ConstructionValue": [2.65, 2.35, 2.10, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05]
    },
    "0411": {
        "Use": "Commercial",
        "UseLevel": 2,
        "UseClass": "Commerce in Mixed Building",
        "UseClassModality": "Shops and Workshops",
        "ConstructionValue": [1.95, 1.60, 1.35, 1.20, 1.05, 0.95, 0.85, 0.75, 0.65]
    },
    "0412": {
        "Use": "Commercial",
        "UseLevel": 2,
        "UseClass": "Commerce in Mixed Building",
        "UseClassModality": "Commercial Galleries",
        "ConstructionValue": [1.85, 1.65, 1.45, 1.30, 1.15, 1.00, 0.90, 0.80, 0.70]
    },
    "0421": {
        "Use": "Commercial",
        "UseLevel": 2,
        "UseClass": "Commerce in Exclusive Building",
        "UseClassModality": "Single Floor",
        "ConstructionValue": [2.50, 2.15, 1.85, 1.60, 1.40, 1.25, 1.10, 1.00, 0.85]
    },
    "0422": {
        "Use": "Commercial",
        "UseLevel": 2,
        "UseClass": "Commerce in Exclusive Building",
        "UseClassModality": "Multiple Floors",
        "ConstructionValue": [2.75, 2.35, 2.00, 1.75, 1.50, 1.35, 1.20, 1.05, 0.90]
    },
    "0431": {
        "Use": "Commercial",
        "UseLevel": 2,
        "UseClass": "Markets and Supermarkets",
        "UseClassModality": "Markets",
        "ConstructionValue": [2.00, 1.80, 1.60, 1.45, 1.30, 1.15, 1.00, 0.90, 0.80]
    },
    "0432": {
        "Use": "Commercial",
        "UseLevel": 2,
        "UseClass": "Markets and Supermarkets",
        "UseClassModality": "Hypermarkets and Supermarkets",
        "ConstructionValue": [1.80, 1.60, 1.45, 1.30, 1.15, 1.00, 0.90, 0.80, 0.70]
    },
    "0511": {
        "Use": "Sports",
        "UseLevel": 2,
        "UseClass": "Covered",
        "UseClassModality": "Various Sports",
        "ConstructionValue": [2.10, 1.90, 1.70, 1.50, 1.30, 1.10, 0.90, 0.70, 0.50]
    },
    "0512": {
        "Use": "Sports",
        "UseLevel": 2,
        "UseClass": "Covered",
        "UseClassModality": "Pools",
        "ConstructionValue": [2.30, 2.05, 1.85, 1.65, 1.45, 1.30, 1.15, 1.00, 0.90]
    },
    "0521": {
        "Use": "Sports",
        "UseLevel": 2,
        "UseClass": "Uncovered",
        "UseClassModality": "Various Sports",
        "ConstructionValue": [0.70, 0.55, 0.50, 0.45, 0.35, 0.25, 0.20, 0.10, 0.05]
    },
    "0522": {
        "Use": "Sports",
        "UseLevel": 2,
        "UseClass": "Uncovered",
        "UseClassModality": "Pools",
        "ConstructionValue": [0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.35, 0.30, 0.25]
    },
    "0531": {
        "Use": "Sports",
        "UseLevel": 2,
        "UseClass": "Auxiliaries",
        "UseClassModality": "Locker Rooms, Water Treatment, Heating, etc.",
        "ConstructionValue": [1.50, 1.35, 1.20, 1.05, 0.90, 0.80, 0.70, 0.60, 0.50]
    },
    "0541": {
        "Use": "Sports",
        "UseLevel": 3,
        "UseClass": "Sports Shows",
        "UseClassModality": "Stadiums, Bullrings",
        "ConstructionValue": [2.40, 2.15, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05, 0.95]
    },
    "0542": {
        "Use": "Sports",
        "UseLevel": 3,
        "UseClass": "Sports Shows",
        "UseClassModality": "Racecourses, Dog Tracks, Velodromes, etc.",
        "ConstructionValue": [2.20, 1.95, 1.75, 1.55, 1.40, 1.25, 1.10, 1.00, 0.90]
    },
    "0611": {
        "Use": "Shows",
        "UseLevel": 3,
        "UseClass": "Various",
        "UseClassModality": "Covered",
        "ConstructionValue": [1.90, 1.70, 1.50, 1.35, 1.20, 1.05, 0.95, 0.85, 0.75]
    },
    "0612": {
        "Use": "Shows",
        "UseLevel": 3,
        "UseClass": "Various",
        "UseClassModality": "Uncovered",
        "ConstructionValue": [0.80, 0.70, 0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30]
    },
    "0621": {
        "Use": "Shows",
        "UseLevel": 3,
        "UseClass": "Musical Bars, Party Halls, and Discotheques",
        "UseClassModality": "In Exclusive Building",
        "ConstructionValue": [2.65, 2.35, 2.10, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05]
    },
    "0622": {
        "Use": "Shows",
        "UseLevel": 3,
        "UseClass": "Musical Bars, Party Halls, and Discotheques",
        "UseClassModality": "Attached to Other Uses",
        "ConstructionValue": [2.20, 1.95, 1.75, 1.55, 1.40, 1.25, 1.10, 1.00, 0.90]
    },
    "0631": {
        "Use": "Shows",
        "UseLevel": 3,
        "UseClass": "Cinemas and Theaters",
        "UseClassModality": "Cinemas",
        "ConstructionValue": [2.55, 2.30, 2.05, 1.80, 1.60, 1.45, 1.30, 1.15, 1.00]
    },
    "0632": {
        "Use": "Shows",
        "UseLevel": 3,
        "UseClass": "Cinemas and Theaters",
        "UseClassModality": "Theaters",
        "ConstructionValue": [2.70, 2.40, 2.15, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05]
    },
    "0711": {
        "Use": "Leisure and Hospitality",
        "UseLevel": 2,
        "UseClass": "With Residence",
        "UseClassModality": "Hotels, Hostels, Motels",
        "ConstructionValue": [2.65, 2.35, 2.10, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05]
    },
    "0712": {
        "Use": "Leisure and Hospitality",
        "UseLevel": 2,
        "UseClass": "With Residence",
        "UseClassModality": "Aparthotels, Bungalows",
        "ConstructionValue": [2.85, 2.55, 2.30, 2.05, 1.85, 1.65, 1.45, 1.30, 1.15]
    },
    "0721": {
        "Use": "Leisure and Hospitality",
        "UseLevel": 2,
        "UseClass": "Without Residence",
        "UseClassModality": "Restaurants",
        "ConstructionValue": [2.60, 2.35, 2.00, 1.75, 1.50, 1.35, 1.20, 1.05, 0.95]
    },
    "0722": {
        "Use": "Leisure and Hospitality",
        "UseLevel": 2,
        "UseClass": "Without Residence",
        "UseClassModality": "Bars and Cafeterias",
        "ConstructionValue": [2.35, 2.00, 1.70, 1.50, 1.30, 1.15, 1.00, 0.90, 0.80]
    },
    "0731": {
        "Use": "Leisure and Hospitality",
        "UseLevel": 2,
        "UseClass": "Exhibitions and Meetings",
        "UseClassModality": "Casinos and Social Clubs",
        "ConstructionValue": [2.60, 2.35, 2.10, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05]
    },
    "0732": {
        "Use": "Leisure and Hospitality",
        "UseLevel": 2,
        "UseClass": "Exhibitions and Meetings",
        "UseClassModality": "Exhibitions and Congresses",
        "ConstructionValue": [2.50, 2.25, 2.00, 1.80, 1.60, 1.45, 1.25, 1.10, 1.00]
    },
    "0811": {
        "Use": "Health and Welfare",
        "UseLevel": 2,
        "UseClass": "Healthcare with Beds",
        "UseClassModality": "Sanatoriums and Clinics",
        "ConstructionValue": [3.15, 2.80, 2.50, 2.25, 2.00, 1.80, 1.60, 1.45, 1.30]
    },
    "0812": {
        "Use": "Health and Welfare",
        "UseLevel": 2,
        "UseClass": "Healthcare with Beds",
        "UseClassModality": "Hospitals",
        "ConstructionValue": [3.05, 2.70, 2.40, 2.15, 1.90, 1.70, 1.50, 1.35, 1.20]
    },
    "0821": {
        "Use": "Health and Welfare",
        "UseLevel": 2,
        "UseClass": "Various Healthcare",
        "UseClassModality": "Ambulatory Care and Clinics",
        "ConstructionValue": [2.40, 2.15, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05, 0.95]
    },
    "0822": {
        "Use": "Health and Welfare",
        "UseLevel": 2,
        "UseClass": "Various Healthcare",
        "UseClassModality": "Spas and Bathhouses",
        "ConstructionValue": [2.65, 2.35, 2.10, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05]
    },
    "0831": {
        "Use": "Health and Welfare",
        "UseLevel": 2,
        "UseClass": "Welfare and Assistance",
        "UseClassModality": "With Residence (Asylums, Residences, etc.)",
        "ConstructionValue": [2.45, 2.20, 2.00, 1.80, 1.60, 1.40, 1.25, 1.10, 1.00]
    },
    "0832": {
        "Use": "Health and Welfare",
        "UseLevel": 2,
        "UseClass": "Welfare and Assistance",
        "UseClassModality": "Without Residence (Dining Rooms, Clubs, Daycares, etc.)",
        "ConstructionValue": [1.95, 1.75, 1.55, 1.40, 1.25, 1.10, 1.00, 0.90, 0.80]
    },
    "0911": {
        "Use": "Cultural and Religious",
        "UseLevel": 2,
        "UseClass": "Cultural with Residence",
        "UseClassModality": "Boarding Schools",
        "ConstructionValue": [2.40, 2.15, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05, 0.95]
    },
    "0912": {
        "Use": "Cultural and Religious",
        "UseLevel": 2,
        "UseClass": "Cultural with Residence",
        "UseClassModality": "University Halls of Residence",
        "ConstructionValue": [2.60, 2.35, 2.10, 1.90, 1.70, 1.50, 1.35, 1.20, 1.05]
    },
    "0921": {
        "Use": "Cultural and Religious",
        "UseLevel": 2,
        "UseClass": "Cultural without Residence",
        "UseClassModality": "Faculties, Colleges, and Schools",
        "ConstructionValue": [1.95, 1.75, 1.55, 1.40, 1.25, 1.10, 1.00, 0.90, 0.80]
    },
    "0922": {
        "Use": "Cultural and Religious",
        "UseLevel": 2,
        "UseClass": "Cultural without Residence",
        "UseClassModality": "Libraries and Museums",
        "ConstructionValue": [2.30, 2.05, 1.85, 1.65, 1.45, 1.30, 1.15, 1.00, 0.90]
    },
    "0931": {
        "Use": "Cultural and Religious",
        "UseLevel": 2,
        "UseClass": "Religious",
        "UseClassModality": "Convents and Parish Centers",
        "ConstructionValue": [1.75, 1.55, 1.40, 1.25, 1.10, 1.00, 0.90, 0.80, 0.70]
    },
    "0932": {
        "Use": "Cultural and Religious",
        "UseLevel": 2,
        "UseClass": "Religious",
        "UseClassModality": "Churches and Chapels",
        "ConstructionValue": [2.90, 2.60, 2.30, 2.00, 1.80, 1.60, 1.40, 1.20, 1.05]
    },
    "1011": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Historic-Artistic",
        "UseClassModality": "Monumental",
        "ConstructionValue": [2.90, 2.60, 2.30, 2.00, 1.80, 1.60, 1.40, 1.20, 1.05]
    },
    "1012": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Historic-Artistic",
        "UseClassModality": "Environmental or Typical",
        "ConstructionValue": [2.30, 2.05, 1.85, 1.65, 1.45, 1.30, 1.15, 1.00, 0.90]
    },
    "1021": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Official",
        "UseClassModality": "Administrative",
        "ConstructionValue": [2.55, 2.20, 1.85, 1.60, 1.30, 1.15, 1.00, 0.90, 0.80]
    },
    "1022": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Official",
        "UseClassModality": "Representative",
        "ConstructionValue": [2.75, 2.35, 2.00, 1.75, 1.50, 1.35, 1.20, 1.05, 0.95]
    },
    "1031": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Special",
        "UseClassModality": "Penitentiary, Military, and Various",
        "ConstructionValue": [2.20, 1.95, 1.75, 1.55, 1.40, 1.25, 1.10, 1.00, 0.85]
    },
    "1032": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Special",
        "UseClassModality": "Interior Urbanization Works",
        "ConstructionValue": [0.26, 0.22, 0.18, 0.15, 0.11, 0.08, 0.06, 0.04, 0.03]
    },
    "1033": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Special",
        "UseClassModality": "Campgrounds",
        "ConstructionValue": [0.18, 0.16, 0.14, 0.12, 0.10, 0.08, 0.06, 0.04, 0.02]
    },
    "1034": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Special",
        "UseClassModality": "Golf Courses",
        "ConstructionValue": [0.050, 0.040, 0.035, 0.030, 0.025, 0.020, 0.015, 0.010, 0.005]
    },
    "1035": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Special",
        "UseClassModality": "Gardening",
        "ConstructionValue": [0.17, 0.15, 0.13, 0.11, 0.09, 0.07, 0.05, 0.03, 0.01]
    },
    "1036": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Special",
        "UseClassModality": "Silos and Solid Storage (m³)",
        "ConstructionValue": [0.35, 0.30, 0.25, 0.20, 0.17, 0.15, 0.14, 0.12, 0.10]
    },
    "1037": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Special",
        "UseClassModality": "Liquid Storage (m³)",
        "ConstructionValue": [0.37, 0.34, 0.31, 0.29, 0.25, 0.23, 0.20, 0.17, 0.15]
    },
    "1038": {
        "Use": "Unique Buildings",
        "UseLevel": 1,
        "UseClass": "Special",
        "UseClassModality": "Gas Storage (m³)",
        "ConstructionValue": [0.80, 0.65, 0.50, 0.40, 0.37, 0.35, 0.31, 0.27, 0.25]
    }
}

building_space_typologies = PrettyDict(building_space_typologies)
"""Cadastral construction **typology** codes → valuation parameters, per the
Spanish cadastral valuation norm (BOE-A-1993-19265)."""

building_space_age_value = [
    {
        "Age": [0, 4],
        "1": [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
        "2": [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
        "3": [1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00]
    },
    {
        "Age": [5, 9],
        "1": [0.93, 0.93, 0.92, 0.92, 0.92, 0.92, 0.90, 0.90, 0.90],
        "2": [0.93, 0.93, 0.91, 0.91, 0.91, 0.91, 0.89, 0.89, 0.89],
        "3": [0.92, 0.92, 0.90, 0.90, 0.90, 0.90, 0.88, 0.88, 0.88]
    },
    {
        "Age": [10, 14],
        "1": [0.87, 0.87, 0.85, 0.85, 0.85, 0.85, 0.82, 0.82, 0.82],
        "2": [0.86, 0.86, 0.84, 0.84, 0.84, 0.84, 0.80, 0.80, 0.80],
        "3": [0.84, 0.84, 0.82, 0.82, 0.82, 0.82, 0.78, 0.78, 0.78]
    },
    {
        "Age": [15, 19],
        "1": [0.82, 0.82, 0.79, 0.79, 0.79, 0.79, 0.74, 0.74, 0.74],
        "2": [0.80, 0.80, 0.77, 0.77, 0.77, 0.77, 0.72, 0.72, 0.72],
        "3": [0.78, 0.78, 0.74, 0.74, 0.74, 0.74, 0.69, 0.69, 0.69]
    },
    {
        "Age": [20, 24],
        "1": [0.77, 0.77, 0.73, 0.73, 0.73, 0.73, 0.67, 0.67, 0.67],
        "2": [0.75, 0.75, 0.70, 0.70, 0.70, 0.70, 0.64, 0.64, 0.64],
        "3": [0.72, 0.72, 0.67, 0.67, 0.67, 0.67, 0.61, 0.61, 0.61]
    },
    {
        "Age": [25, 29],
        "1": [0.72, 0.72, 0.68, 0.68, 0.68, 0.68, 0.61, 0.61, 0.61],
        "2": [0.70, 0.70, 0.65, 0.65, 0.65, 0.65, 0.58, 0.58, 0.58],
        "3": [0.67, 0.67, 0.61, 0.61, 0.61, 0.61, 0.54, 0.54, 0.54]
    },
    {
        "Age": [30, 34],
        "1": [0.68, 0.68, 0.63, 0.63, 0.63, 0.63, 0.56, 0.56, 0.56],
        "2": [0.65, 0.65, 0.60, 0.60, 0.60, 0.60, 0.53, 0.53, 0.53],
        "3": [0.62, 0.62, 0.56, 0.56, 0.56, 0.56, 0.49, 0.49, 0.49]
    },
    {
        "Age": [35, 39],
        "1": [0.64, 0.64, 0.59, 0.59, 0.59, 0.59, 0.51, 0.51, 0.51],
        "2": [0.61, 0.61, 0.56, 0.56, 0.56, 0.56, 0.48, 0.48, 0.48],
        "3": [0.58, 0.58, 0.51, 0.51, 0.51, 0.51, 0.44, 0.44, 0.44]
    },
    {
        "Age": [40, 44],
        "1": [0.61, 0.61, 0.55, 0.55, 0.55, 0.55, 0.47, 0.47, 0.47],
        "2": [0.57, 0.57, 0.52, 0.52, 0.52, 0.52, 0.44, 0.44, 0.44],
        "3": [0.54, 0.54, 0.47, 0.47, 0.47, 0.47, 0.39, 0.39, 0.39]
    },
    {
        "Age": [45, 49],
        "1": [0.58, 0.58, 0.52, 0.52, 0.52, 0.52, 0.43, 0.43, 0.43],
        "2": [0.54, 0.54, 0.48, 0.48, 0.48, 0.48, 0.40, 0.40, 0.40],
        "3": [0.50, 0.50, 0.43, 0.43, 0.43, 0.43, 0.35, 0.35, 0.35]
    },
    {
        "Age": [50, 54],
        "1": [0.55, 0.55, 0.49, 0.49, 0.49, 0.49, 0.40, 0.40, 0.40],
        "2": [0.51, 0.51, 0.45, 0.45, 0.45, 0.45, 0.37, 0.37, 0.37],
        "3": [0.47, 0.47, 0.40, 0.40, 0.40, 0.40, 0.32, 0.32, 0.32]
    },
    {
        "Age": [55, 59],
        "1": [0.52, 0.52, 0.46, 0.46, 0.46, 0.46, 0.37, 0.37, 0.37],
        "2": [0.48, 0.48, 0.42, 0.42, 0.42, 0.42, 0.34, 0.34, 0.34],
        "3": [0.44, 0.44, 0.37, 0.37, 0.37, 0.37, 0.29, 0.29, 0.29]
    },
    {
        "Age": [60, 64],
        "1": [0.49, 0.49, 0.43, 0.43, 0.43, 0.43, 0.34, 0.34, 0.34],
        "2": [0.45, 0.45, 0.39, 0.39, 0.39, 0.39, 0.31, 0.31, 0.31],
        "3": [0.41, 0.41, 0.34, 0.34, 0.34, 0.34, 0.26, 0.26, 0.26]
    },
    {
        "Age": [65, 69],
        "1": [0.47, 0.47, 0.41, 0.41, 0.41, 0.41, 0.32, 0.32, 0.32],
        "2": [0.43, 0.43, 0.37, 0.37, 0.37, 0.37, 0.29, 0.29, 0.29],
        "3": [0.39, 0.39, 0.32, 0.32, 0.32, 0.32, 0.24, 0.24, 0.24]
    },
    {
        "Age": [70, 74],
        "1": [0.45, 0.45, 0.39, 0.39, 0.39, 0.39, 0.30, 0.30, 0.30],
        "2": [0.41, 0.41, 0.35, 0.35, 0.35, 0.35, 0.27, 0.27, 0.27],
        "3": [0.37, 0.37, 0.30, 0.30, 0.30, 0.30, 0.22, 0.22, 0.22]
    },
    {
        "Age": [75, 79],
        "1": [0.43, 0.43, 0.37, 0.37, 0.37, 0.37, 0.28, 0.28, 0.28],
        "2": [0.39, 0.39, 0.33, 0.33, 0.33, 0.33, 0.25, 0.25, 0.25],
        "3": [0.35, 0.35, 0.28, 0.28, 0.28, 0.28, 0.20, 0.20, 0.20]
    },
    {
        "Age": [80, 84],
        "1": [0.41, 0.41, 0.35, 0.35, 0.35, 0.35, 0.26, 0.26, 0.26],
        "2": [0.37, 0.37, 0.31, 0.31, 0.31, 0.31, 0.23, 0.23, 0.23],
        "3": [0.33, 0.33, 0.26, 0.26, 0.26, 0.26, 0.19, 0.19, 0.19]
    },
    {
        "Age": [85, 89],
        "1": [0.40, 0.40, 0.33, 0.33, 0.33, 0.33, 0.25, 0.25, 0.25],
        "2": [0.36, 0.36, 0.29, 0.29, 0.29, 0.29, 0.21, 0.21, 0.21],
        "3": [0.31, 0.31, 0.25, 0.25, 0.25, 0.25, 0.18, 0.18, 0.18]
    },
    {
        "Age": [90, np.inf],
        "1": [0.39, 0.39, 0.32, 0.32, 0.32, 0.32, 0.24, 0.24, 0.24],
        "2": [0.35, 0.35, 0.28, 0.28, 0.28, 0.28, 0.20, 0.20, 0.20],
        "3": [0.30, 0.30, 0.24, 0.24, 0.24, 0.24, 0.17, 0.17, 0.17]
    }
]

building_space_age_value = PrettyList(building_space_age_value)
"""Cadastral **age-depreciation** coefficient table. One entry per age band
(``"Age"`` = ``[min, max]`` years) giving the depreciation factors for each use
category (``"1"``–``"3"``) across the nine valuation categories."""

# 15 - Registro de Inmueble
catstruct[15] = [
    [24, 2, 'N', 'delegation_meh_code', pl.Utf8],
    [26, 3, 'N', 'municipality_cadaster_code', pl.Utf8],
    [29, 2, 'X', 'real_estate_type', pl.Utf8],
    [31, 14, 'X', 'building_reference', pl.Utf8],
    [45, 4, 'N', 'space1_reference', pl.Utf8],
    [49, 1, 'X', 'space2_reference', pl.Utf8],
    [50, 1, 'X', 'space3_reference', pl.Utf8],
    [51, 8, 'N', 'real_estate_fix_number', pl.Utf8],
    [59, 15, 'X', 'real_estate_id_city_council', pl.Utf8],
    [74, 19, 'X', 'register_reference', pl.Utf8],
    [93, 2, 'N', 'province_code', pl.Utf8],
    [95, 25, 'X', 'province_name', pl.Utf8],
    [120, 3, 'N', 'municipality_cadaster_code_2', pl.Utf8],
    [123, 3, 'N', 'municipality_ine_code', pl.Utf8],
    [126, 40, 'X', 'municipality_name', pl.Utf8],
    [166, 30, 'X', 'minor_entity_name', pl.Utf8],
    [196, 5, 'N', 'street_cadaster_code', pl.Utf8],
    [201, 5, 'X', 'street_type', pl.Utf8],
    [206, 25, 'X', 'street_name', pl.Utf8],
    [231, 4, 'N', 'street_number1', pl.Utf8],
    [235, 1, 'X', 'street_letter1', pl.Utf8],
    [236, 4, 'N', 'street_number2', pl.Utf8],
    [240, 1, 'X', 'street_letter2', pl.Utf8],
    [241, 5, 'N', 'km', pl.Utf8],
    [246, 4, 'X', 'building_block_name', pl.Utf8],
    [250, 2, 'X', 'building_stair_name', pl.Utf8],
    [252, 3, 'X', 'building_floor_name', pl.Utf8],
    [255, 3, 'X', 'building_door_name', pl.Utf8],
    [258, 25, 'X', 'street_unstructured', pl.Utf8],
    [283, 5, 'N', 'postal_code', pl.Utf8],
    [288, 2, 'X', 'district_code', pl.Utf8],
    [290, 3, 'N', 'alternative_municipality_cadaster_code', pl.Utf8],
    [293, 2, 'N', 'concentration_zone_code', pl.Utf8],
    [295, 3, 'N', 'polygon_code', pl.Utf8],
    [298, 5, 'N', 'parcel_code', pl.Utf8],
    [303, 5, 'X', 'site_cadastral_code', pl.Utf8],
    [308, 30, 'X', 'site_name', pl.Utf8],
    [368, 4, 'X', 'real_estate_notarial_deed_order', pl.Utf8],
    [372, 4, 'N', 'building_space_year', pl.Int16],
    [428, 1, 'X', 'building_space_use_type', pl.Utf8],
    [442, 10, 'N', 'building_space_total_area', pl.Float32],
    [452, 10, 'N', 'building_space_related_area', pl.Float32],
    [462, 9, 'N', 'building_space_participation_rate', pl.Float32]
]

building_space_use_types = {
    "1": "Buildings intended for electricity and gas production, oil refining, and nuclear power plants",
    "2": "Dams, waterfalls, and reservoirs",
    "3": "Highways, roads, and toll tunnels",
    "4": "Airports and commercial ports",
    "A": "Warehouse - Parking",
    "V": "Residential",
    "I": "Industrial",
    "O": "Offices",
    "C": "Commercial",
    "K": "Sports facilities",
    "T": "Entertainment venues",
    "G": "Leisure and Hospitality",
    "Y": "Healthcare and Charity",
    "E": "Cultural",
    "R": "Religious",
    "M": "Urbanization and landscaping works, undeveloped land",
    "P": "Singular building",
    "B": "Agricultural warehouse",
    "J": "Agricultural industrial",
    "Z": "Agricultural"
}

building_space_use_types = PrettyDict(building_space_use_types)
"""Cadastral **primary** use-type code → English label."""

street_type_names = {
    "AL": "ALAMEDA",
    "AD": "ALDEA",
    "AP": "APARTAMENTOS",
    "AY": "ARROYO",
    "AV": "AVENIDA",
    "BJ": "BAJADA",
    "BR": "BARRANCO",
    "BO": "BARRIO",
    "BL": "BLOQUE",
    "CL": "CALLE",
    "CJ": "CALLEJA",
    "CM": "CAMINO",
    "CR": "CARRETERA",
    "CS": "CASERIO",
    "CH": "CHALET",
    "CG": "COLEGIO",
    "CO": "COLONIA",
    "CN": "CONJUNTO",
    "CT": "CUESTA",
    "DS": "DISEMINADO",
    "ED": "EDIFICIO",
    "EN": "ENTRADA",
    "ES": "ESCALINATA",
    "EX": "EXPLANADA",
    "EM": "EXTRAMUROS",
    "ER": "EXTRARRADIO",
    "FC": "FERROCARRIL",
    "GL": "GLORIETA",
    "GV": "GRAN VÍA",
    "GR": "GRUPO",
    "HT": "HUERTA",
    "JR": "JARDINES",
    "LD": "LADO",
    "LG": "LUGAR",
    "MZ": "MANZANA",
    "MS": "MASÍA",
    "MC": "MERCADO",
    "MT": "MONTE",
    "ML": "MUELLE",
    "MN": "MUNICIPIO",
    "PA": "PARCELA",
    "PQ": "PARQUE",
    "PI": "PARROQUIA",
    "PD": "PARTIDA",
    "PJ": "PASAJE",
    "PS": "PASEO",
    "PZ": "PLAZA",
    "PB": "POBLADO",
    "PG": "POLIGONO",
    "PR": "PROLONGACION",
    "PT": "PUENTE",
    "PU": "PUERTA",
    "QT": "QUINTA",
    "RM": "RAMAL",
    "RB": "RAMBLA",
    "RP": "RAMPA",
    "RR": "RIERA",
    "RC": "RINCÓN",
    "RD": "RONDA",
    "RU": "RÚA",
    "SA": "SALIDA",
    "SC": "SECTOR/SECCIÓN",
    "SD": "SENDA",
    "SL": "SOLAR/SALÓN",
    "SB": "SUBIDA",
    "TN": "TERRENOS",
    "TO": "TORRENTE",
    "TR": "TRAVESIA",
    "UR": "URBANIZACION",
    "VI": "VÍA",
    "VP": "VÍA PÚBLICA",
    "AR": "ÁREA/ARRABAL",
}
street_type_names = PrettyDict(street_type_names)


# ---------------------------------------------------------------------------
# CartoCiudad street-type normalisation
# ---------------------------------------------------------------------------
# CartoCiudad's ``tipo_vial`` is inconsistent: it mixes the canonical Catastro
# names with regional-language variants (Catalan/Valencian/Galician/Basque/
# Aranese/Asturian/Aragonese), bilingual "SPANISH / REGIONAL" forms, multi-value
# "X, Y" descriptors, abbreviations, typos and opaque short codes. This normaliser
# maps each value to the canonical Catastro full name where one exists; genuine
# Spanish names with no Catastro equivalent (BULEVAR, AUTOPISTA, DISEMINADO,
# PARAJE, ...) are kept as-is; unrecognised short codes become None. Built from a
# full scan of all 52 provinces (see the mapping-review CSV for provenance).
_STREET_TYPE_CANONICAL = {v.split("/")[0].strip() for v in street_type_names.values()} | {"ARRABAL"}


def _strip_accents(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c))


_STREET_TYPE_ACCENTLESS = {_strip_accents(n): n for n in _STREET_TYPE_CANONICAL}

# Regional-language / typo / abbreviation / user-flagged variant -> canonical name.
# (Genuine Spanish synonyms with no Catastro type are intentionally absent -> kept.)
CARTOCIUDAD_STREET_TYPE_REGIONAL = {
    # Catalan / Valencian
    "CARRER": "CALLE", "AVINGUDA": "AVENIDA", "PLAÇA": "PLAZA", "PLACETA": "PLAZA",
    "RAVAL": "ARRABAL", "TRAVESSERA": "TRAVESIA", "TRAVESSIA": "TRAVESIA",
    "BAIXADA": "BAJADA", "PUJADA": "SUBIDA", "BLOC": "BLOQUE", "MASIA": "MASÍA",
    "MASIES": "MASÍA", "MASIAS": "MASÍA", "TORRENT": "TORRENTE", "MOLL": "MUELLE",
    "ILLA": "MANZANA", "RACO": "RINCÓN", "RACÓ": "RINCÓN", "DRECERA": "SENDA",
    "CORRIOL": "SENDA", "PLATJA": "PLAYA", "VEINAT": "BARRIO", "VEÏNAT": "BARRIO",
    "PARATGE": "PARAJE", "BARRANC": "BARRANCO", "CIRCUMVAL·LACIO": "CIRCUNVALACION",
    "COMPLEX": "COMPLEJO", "CARRERO": "CALLEJA", "CALEXON": "CALLEJA", "DISSEMINAT": "DISEMINADO",
    # Aranese
    "BAISHADA": "BAJADA",
    # Galician
    "CORREDOIRA": "CAMINO", "ESTRADA": "CARRETERA", "SERVENTIA": "SENDA",
    "PRACIÑA": "PLAZA", "RUELA": "CALLEJA", "RUEIRO": "BARRIO",
    # Asturian / Aragonese / dialectal
    "CALEYA": "CALLEJA", "CALLIZO": "CALLEJA", "BELENA": "CALLEJA", "BARREDUELA": "CALLEJA",
    # Basque
    "KALEA": "CALLE", "KALE": "CALLE", "KARRIKA": "CALLE", "KALEXKA": "CALLEJA",
    "ETORBIDEA": "AVENIDA", "ENPARANTZA": "PLAZA", "EMPARANTZA": "PLAZA", "AUZO": "BARRIO",
    "AUZOA": "BARRIO", "BIDE": "CAMINO", "BIDEA": "CAMINO", "IBILBIDE": "PASEO",
    "IBILBIDEA": "PASEO", "ERREPIDE": "CARRETERA", "ERREPIDEA": "CARRETERA",
    "MENDI": "MONTE", "ERREKA": "ARROYO", "ALDAPA": "CUESTA", "ZEHARKALEA": "TRAVESIA",
    "ZEARKALETA": "TRAVESIA", "INGURUA": "ZONA",
    # typos / abbreviations / plural / user-flagged
    "AVENGUDA": "AVENIDA", "CASER": "CASERIO", "POLG": "POLIGONO", "CLLJN": "CALLEJÓN",
    "CANADA": "CAÑADA", "JARDIN": "JARDINES", "CAMPA": "CAMPO", "PARTICULAR": "PARTIDA",
    "DISEMINADOS": "DISEMINADO",
}
# Junk / meaningless values -> None.
_STREET_TYPE_JUNK = {"", "NONE", "GENERICA", "DESCONOCIDO", "DE", "DE LA", "DE LES"}
# Best-effort maps for a couple of guessable short codes; the rest -> None.
_STREET_TYPE_SHORT_CODE_MAP = {"LU": "LUGAR", "ET": "AVENIDA"}
# Opaque short codes observed across the 52 provinces -> None (no readable type).
_STREET_TYPE_UNKNOWN_CODES = {
    "AF", "AI", "AJ", "AO", "AT", "BI", "BT", "BU", "CB", "CC", "CD", "CE", "CK", "CV",
    "DA", "DH", "DI", "EC", "GJ", "HF", "HG", "HI", "ID", "IT", "JA", "KA", "KL", "KS",
    "KT", "LA", "LC", "LF", "LT", "MD", "MO", "MU", "NU", "P", "PE", "PV", "QA", "QI",
    "QJ", "QL", "QN", "RE", "RI", "RN", "RO", "SG", "UN", "VC", "VO", "ZK", "ZU", "CLYON",
}


def _resolve_street_type_token(p):
    if p in CARTOCIUDAD_STREET_TYPE_REGIONAL:
        return CARTOCIUDAD_STREET_TYPE_REGIONAL[p]
    if p in _STREET_TYPE_CANONICAL:
        return p
    if p in _STREET_TYPE_ACCENTLESS:            # accent restore: VIA->VÍA, RINCON->RINCÓN
        return _STREET_TYPE_ACCENTLESS[p]
    if p in street_type_names:                  # raw Catastro acronym -> full name
        return street_type_names[p].split("/")[0].strip()
    return None


def normalize_cartociudad_street_type(value):
    """Normalise a CartoCiudad ``tipo_vial`` value to a canonical street-type name.

    Maps regional-language variants, bilingual ``SPANISH / REGIONAL`` forms,
    ``X, Y`` descriptors, abbreviations and typos to the canonical Catastro full
    name; keeps genuine Spanish names that have no Catastro equivalent; and returns
    None for junk and unrecognised short codes. See
    :data:`CARTOCIUDAD_STREET_TYPE_REGIONAL` and the mapping-review CSV for details.
    """
    if value is None:
        return None
    s = " ".join(str(value).upper().split())
    if s in _STREET_TYPE_JUNK:
        return None
    primary = s.split("/")[0].strip()                              # bilingual: keep Spanish side
    parts = [p.strip() for p in primary.split(",") if p.strip()]   # descriptor: prefer the cadaster part
    if not parts:
        return None
    for p in parts:
        r = _resolve_street_type_token(p)
        if r is not None:
            return r
    first = parts[0]
    if first in _STREET_TYPE_SHORT_CODE_MAP:
        return _STREET_TYPE_SHORT_CODE_MAP[first]
    if first in _STREET_TYPE_UNKNOWN_CODES:
        return None
    return first


def strip_street_type(address):
    """Drop the leading street-TYPE token(s) (CALLE, AVENIDA, CARRER, URBANIZACION,
    …) from an address so the street NAME drives comparison — the CAT per-space
    address and the CartoCiudad parcel label often disagree on the type prefix
    (``CALLE URBANIZACION DEVESA PARK`` vs ``URBANIZACION DEVESA PARK``), which
    should not block their harmonisation. Keeps everything after the type(s).
    Returns the upper-cased remainder (empty string when nothing is left)."""
    if not address:
        return ""
    tokens = " ".join(str(address).upper().split()).split()
    while tokens and _resolve_street_type_token(tokens[0]) is not None:
        tokens.pop(0)
    return " ".join(tokens)


"""Cadastral two-letter street-type acronym → full Spanish literal."""

# 16 - Registro de reparto de elementos comunes
catstruct[16] = [
   [24, 2, 'N', 'codigo_delegacion_meh', pl.Utf8],
   [26, 3, 'N', 'codigo_municipio_dgc', pl.Utf8],
   [31, 14, 'X', 'parcela_catastral', pl.Utf8],
   [45, 4, 'N', 'numero_elemento', pl.Utf8],
   [49, 2, 'X', 'calificacion_catastral_subparcela_abstracta', pl.Utf8],
   [51, 4, 'N', 'numero_orden_segmento', pl.Utf8],
   [55, 59, 'N', 'b1', pl.Utf8],
   [114, 59, 'N', 'b2', pl.Utf8],
   [173, 59, 'N', 'b3', pl.Utf8],
   [232, 59, 'N', 'b4', pl.Utf8],
   [291, 59, 'N', 'b5', pl.Utf8],
   [350, 59, 'N', 'b6', pl.Utf8],
   [409, 59, 'N', 'b7', pl.Utf8],
   [468, 59, 'N', 'b8', pl.Utf8],
   [527, 59, 'N', 'b9', pl.Utf8],
   [586, 59, 'N', 'b10', pl.Utf8],
   [645, 59, 'N', 'b11', pl.Utf8],
   [704, 59, 'N', 'b12', pl.Utf8],
   [763, 59, 'N', 'b13', pl.Utf8],
   [822, 59, 'N', 'b14', pl.Utf8],
   [881, 59, 'N', 'b15', pl.Utf8]
]

# 17 - Registro de cultivos
catstruct[17] = [
   [24, 2, 'N', 'codigo_delegacion_meh', pl.Utf8],
   [26, 3, 'N', 'codigo_municipio_dgc', pl.Utf8],
   [29, 2, 'X', 'naturaleza_suelo_ocupado', pl.Utf8], # 'UR' urbana, 'RU' rustica
   [31, 14, 'X', 'parcela_catastral', pl.Utf8],
   [45, 4, 'X', 'codigo_subparcela', pl.Utf8],
   [51, 4, 'N', 'numero_orden_fiscal_en_parcela', pl.Utf8],
   [55, 1, 'X', 'tipo_subparcela', pl.Utf8], # 'T' terreno, 'A' absracta, 'D' dominio publico
   [56, 10, 'N', 'superficie_subparcela_m2', pl.Float32],
   [66, 2, 'X', 'calificacion_catastral_o_clase_cultivo', pl.Utf8],
   [68, 40, 'X', 'denominacion_clase_cultivo', pl.Utf8],
   [108, 2, 'N', 'intensidad_productiva', pl.Utf8],
   [127, 3, 'X', 'codigo_modalidad_reparto', pl.Utf8] # [TA]C[1234]
]

# 46 - Registro de situaciones finales de titularidad
catstruct[46] = [
   [24, 2, 'N', 'codigo_delegacion_meh', pl.Utf8],
   [26, 3, 'N', 'codigo_municipio_dgc', pl.Utf8],
   [29, 2, 'X', 'naturaleza_suelo_ocupado', pl.Utf8], # 'UR' urbana, 'RU' rustica
   [31, 14, 'X', 'parcela_catastral', pl.Utf8],
   [45, 4, 'X', 'codigo_subparcela', pl.Utf8],
   [49, 1, 'X', 'primer_carac_control', pl.Utf8],
   [50, 1, 'X', 'segundo_carac_control', pl.Utf8],
   [51, 2, 'X', 'codigo_derecho', pl.Utf8],
   [53, 5, 'N', 'porcentaje_derecho', pl.Utf8],
   [58, 3, 'N', 'ordinal_derecho', pl.Utf8],
   [61, 9, 'X', 'nif_titular', pl.Utf8],
   [70, 60, 'X', 'nombre_titular', pl.Utf8], # Primer apellido, segundo y nombre o razón social
   [130, 1, 'X', 'motivo_no_nif', pl.Utf8], # 1 Extranjero, 2 menor de edad, 9 otras situaciones
   [131, 2, 'N', 'codigo_provincia_ine', pl.Utf8],
   [133, 25, 'X', 'nombre_provincia', pl.Utf8],
   [158, 3, 'N', 'codigo_municipio_dgc', pl.Utf8],
   [161, 3, 'N', 'codigo_municipio_ine', pl.Utf8],
   [164, 40, 'X', 'nombre_municipio', pl.Utf8],
   [204, 30, 'X', 'nombre_entidad_menor', pl.Utf8],
   [235, 5, 'N', 'codigo_via_publica_dgc', pl.Utf8],
   [239, 5, 'X', 'tipo_via', pl.Utf8],
   [244, 25, 'X', 'nombre_via', pl.Utf8],
   [269, 4, 'N', 'primer_numero_policia', pl.Utf8],
   [273, 1, 'X', 'primera_letra', pl.Utf8],
   [274, 4, 'N', 'segundo_numero_policia', pl.Utf8],
   [278, 1, 'X', 'segunda_letra', pl.Utf8],
   [279, 5, 'N', 'kilometro_por_cien', pl.Utf8],
   [284, 4, 'X', 'bloque', pl.Utf8],
   [288, 2, 'X', 'escalera', pl.Utf8],
   [290, 3, 'X', 'planta', pl.Utf8],
   [293, 3, 'X', 'puerta', pl.Utf8],
   [296, 25, 'X', 'direccion_no_estructurada', pl.Utf8],
   [321, 5, 'N', 'codigo_postal', pl.Utf8],
   [326, 5, 'N', 'apartado_correos', pl.Utf8],
   [331, 9, 'X', 'nif_conyuge', pl.Utf8],
   [340, 9, 'X', 'nif_cb', pl.Utf8],
   [349, 20, 'X', 'complemento_titularidad', pl.Utf8]
]

# 47 - Registro de comunidad de bienes formalmente constituida presente en una situación final
catstruct[47] = [
   [24, 2, 'N', 'codigo_delegacion_meh', pl.Utf8],
   [26, 3, 'N', 'codigo_municipio_dgc', pl.Utf8],
   [29, 2, 'X', 'naturaleza_suelo_ocupado', pl.Utf8], # 'UR' urbana, 'RU' rustica
   [31, 14, 'X', 'parcela_catastral', pl.Utf8],
   [45, 4, 'X', 'codigo_subparcela', pl.Utf8],
   [49, 1, 'X', 'primer_carac_control', pl.Utf8],
   [50, 1, 'X', 'segundo_carac_control', pl.Utf8],
   [51, 9, 'X', 'nif_comunidad_bienes', pl.Utf8],
   [60, 60, 'X', 'denominacion_razon_socil', pl.Utf8],
   [120, 2, 'N', 'codigo_provincia_ine', pl.Utf8],
   [122, 25, 'X', 'nombre_provincia', pl.Utf8],
   [147, 3, 'N', 'codigo_municipio_dgc', pl.Utf8],
   [150, 3, 'N', 'codigo_municipio_ine', pl.Utf8],
   [153, 40, 'X', 'nombre_municipio', pl.Utf8],
   [193, 30, 'X', 'nombre_entidad_menor', pl.Utf8],
   [223, 5, 'N', 'codigo_via_publica_dgc', pl.Utf8],
   [228, 5, 'X', 'tipo_via', pl.Utf8],
   [233, 25, 'X', 'nombre_via', pl.Utf8],
   [258, 4, 'N', 'primer_numero_policia', pl.Utf8],
   [262, 1, 'X', 'primera_letra', pl.Utf8],
   [263, 4, 'N', 'segundo_numero_policia', pl.Utf8],
   [267, 1, 'X', 'segunda_letra', pl.Utf8],
   [268, 5, 'N', 'kilometro_por_cien', pl.Utf8],
   [273, 4, 'X', 'bloque', pl.Utf8],
   [277, 2, 'X', 'escalera', pl.Utf8],
   [279, 3, 'X', 'planta', pl.Utf8],
   [282, 3, 'X', 'puerta', pl.Utf8],
   [285, 25, 'X', 'direccion_no_estructurada', pl.Utf8],
   [310, 5, 'N', 'codigo_postal', pl.Utf8],
   [315, 5, 'N', 'apartado_correos', pl.Utf8]
]

# 90 - Registro de cola
catstruct[90] = [
   [10, 7, 'N', 'numero_registros_tipo_11', pl.Utf8],
   [24, 7, 'N', 'numero_registros_tipo_13', pl.Utf8],
   [31, 7, 'N', 'numero_registros_tipo_14', pl.Utf8],
   [38, 7, 'N', 'numero_registros_tipo_15', pl.Utf8],
   [45, 7, 'N', 'numero_registros_tipo_16', pl.Utf8],
   [52, 7, 'N', 'numero_registros_tipo_17', pl.Utf8],
   [59, 7, 'N', 'numero_registros_tipo_46', pl.Utf8],
   [66, 7, 'N', 'numero_registros_tipo_47', pl.Utf8]
]


def parse_CAT_file(cadaster_code, CAT_files_dir, allowed_dataset_types = [14, 15], cat_kind="U",
                   wait_timeout=30):
    """Parse a Spanish cadastral CAT (alphanumeric) file into per-type tables.

    CAT files are fixed-width records keyed by a 2-digit record type. This reads
    the municipality's ``.CAT`` file, slices each line according to the
    ``catstruct`` field layout, and writes one Parquet per selected record type
    under ``CAT_files_dir``. Record type 14 = building spaces (construcciones),
    15 = real-estate units (bienes inmuebles).

    Parameters
    ----------
    cadaster_code : str
        Cadastral municipality code identifying the CAT file to parse.
    CAT_files_dir : str
        Directory containing the raw CAT file and receiving the Parquet outputs.
    allowed_dataset_types : list[int], default [14, 15]
        Record types to extract.
    cat_kind : {"U", "R"}, default "U"
        Urban (``{province}_U_*_CAT``) or rural (``{province}_R_*_CAT``) CAT
        file. Rural tables are cached as ``{code}_R_{type}.parquet``; urban
        ones keep the historical ``{code}_{type}.parquet`` names.
    wait_timeout : float, default 30
        Seconds to wait (re-listing the directory) for a missing CAT file to be
        uploaded. 0 returns None straight away.

    Returns
    -------
    dict[int, polars.DataFrame] or None
        One table per record type (also cached as Parquet under
        ``CAT_files_dir/parquet``), or None when no CAT file is found.
    """
    # Parquet cache name: rural tables get their own prefix so they never
    # collide with the urban cache of the same municipality.
    cache_prefix = cadaster_code if cat_kind == "U" else f"{cadaster_code}_{cat_kind}"

    # Function to parse a single line into a dictionary for each record type
    def process_line(line, allowed_dataset_types):
        # Skip empty lines or lines with only whitespace
        if not line or not line.strip():
            return None

        if len(line) < 2 or not line[:2].strip().isdigit():
            return None

        parsed_row = {}

        line = line.encode('utf-8').decode('utf-8')
        line_type = int(line[0:2])  # Record type

        # Only process if the record type is below 15 and known in catstruct
        if line_type in allowed_dataset_types and line_type in catstruct:
            row = []
            for campos in catstruct[line_type]:
                ini = campos[0] - 1  # Offset
                fin = ini + campos[1]  # Length
                valor = line[ini:fin].strip()  # Extracted value
                row.append(valor)

            # Store parsed row with its type
            parsed_row[line_type] = row

        return parsed_row


    # Function to combine parsed rows into Polars DataFrames
    def combine_dataframes(parsed_rows):
        # Initialize an empty dictionary to accumulate rows for each record type
        row_data = {dataset_type: [] for dataset_type in catstruct}

        # Aggregate rows for each type from parsed rows
        for row_dict in parsed_rows:
            if row_dict is None:
                continue

            for dataset_type, row in row_dict.items():
                row_data[dataset_type].append(row)

        # Create DataFrames from aggregated rows and schema
        combined_dfs = {}
        for dataset_type, rows in row_data.items():
            schema = {i[3]: i[4] for i in catstruct[dataset_type]}
            cleaned_rows = []
            for row in rows:
                cleaned_row = [None if v == "" else v for v in row]
                cleaned_rows.append(cleaned_row)
            combined_dfs[dataset_type] = pl.DataFrame(cleaned_rows, schema=schema, orient="row")

        return combined_dfs


    # Main function to process the file in chunks and save as Parquet
    def process_file_in_chunks(inputfile, CAT_files_dir, cadaster_code, allowed_dataset_types):
        if isinstance(allowed_dataset_types, str) or isinstance(allowed_dataset_types, int):
            allowed_dataset_types = [int(allowed_dataset_types)]
        elif isinstance(allowed_dataset_types, list):
            allowed_dataset_types = [int(dt) for dt in allowed_dataset_types]

        if all(os.path.exists(f"{CAT_files_dir}/parquet/{cache_prefix}_{dataset_type}.parquet")
               for dataset_type in allowed_dataset_types):
            combined_dfs = {k: None for k in catstruct.keys()}
            for dataset_type in allowed_dataset_types:
                combined_dfs[dataset_type] = pl.read_parquet(
                    f"{CAT_files_dir}/parquet/{cache_prefix}_{dataset_type}.parquet"
                )
            return combined_dfs

        # Decompress .gz to a temporary plain file, delete it after reading
        decompressed_path = None
        if inputfile.endswith('.gz'):
            decompressed_path = inputfile[:-3]
            with gzip.open(inputfile, 'rb') as gz_file, open(decompressed_path, 'wb') as out_file:
                out_file.write(gz_file.read())

        try:
            read_path = decompressed_path if decompressed_path else inputfile
            with open(read_path, encoding='latin-1') as rf:
                lines = rf.readlines()
        finally:
            if decompressed_path and os.path.exists(decompressed_path):
                os.remove(decompressed_path)

        # Parse each line serially. ``process_line`` is cheap fixed-width string
        # slicing, so a plain pass is faster than dispatching every line to a
        # joblib/loky worker: the per-task pickling + fresh-interpreter import
        # overhead dominated the actual parsing (and could crash workers while
        # they re-imported heavy optional deps such as networkx/osmnx).
        parsed_rows = [
            process_line(line, allowed_dataset_types)
            for line in tqdm(lines, desc=utils.log_desc("Reading the CAT file..."))
        ]

        # Combine all parsed rows into DataFrames
        combined_dfs = combine_dataframes(parsed_rows)

        # Save each DataFrame to Parquet
        for dataset_type, df in combined_dfs.items():
            if len(df) > 1:
                output_path = f"{CAT_files_dir}/parquet/{cache_prefix}_{dataset_type}.parquet"
                df.write_parquet(output_path)

        return combined_dfs


    def get_CAT_file_path(CAT_files_dir, cadaster_code, timeout=30):
        def is_kind(fname):
            # 08001U_23012026.CAT(.gz): the letter after the code is U or R.
            # Unlabelled plain .CAT files count as urban, as before.
            k = fname[len(cadaster_code):len(cadaster_code) + 1]
            return k == cat_kind or (cat_kind == "U" and k not in ("U", "R"))

        def sort_key(path):
            # Strip .CAT.gz or .CAT extension to get base like "08001U_23012026"
            base = os.path.basename(path)
            if base.endswith('.CAT.gz'):
                base = base[:-7]
            elif base.endswith('.CAT'):
                base = base[:-4]
            # Date at end of base is DDMMYYYY; sort as YYYYMMDD
            return f"{base[:5]}_{base[-4:]}{base[-6:-4]}{base[-8:-6]}"

        CAT_file = None
        message_displayed = False
        task_time = 0
        start_time = time.time()
        province_code = cadaster_code[:2]

        # Always look once; only then wait (timeout > 0) for an upload.
        while CAT_file is None and (timeout <= 0 or task_time < timeout):
            try:
                all_entries = os.listdir(CAT_files_dir)

                # Search province subdirectories for .CAT.gz files
                CAT_files = []
                for entry in all_entries:
                    entry_path = os.path.join(CAT_files_dir, entry)
                    if (os.path.isdir(entry_path)
                            and entry.startswith(f"{province_code}_{cat_kind}_")
                            and entry.endswith("_CAT")):
                        for fname in os.listdir(entry_path):
                            if (fname.startswith(cadaster_code) and fname.endswith('.CAT.gz')
                                    and is_kind(fname)):
                                CAT_files.append(os.path.join(entry_path, fname))

                # Fall back to plain .CAT files directly in CAT_files_dir
                if not CAT_files:
                    for fname in all_entries:
                        if fname.startswith(cadaster_code) and fname.endswith('.CAT') and is_kind(fname):
                            CAT_files.append(os.path.join(CAT_files_dir, fname))

                if CAT_files:
                    CAT_files.sort(key=sort_key, reverse=True)
                    return CAT_files[0]
                else:
                    if timeout <= 0:
                        break
                    if not message_displayed:
                        utils.log_detail(
                            f"Please, upload the CAT file in {CAT_files_dir} for municipality {cadaster_code} (cadaster code)."
                            "\nYou can download them in subsets of provinces clicking in 'Downloads of alphanumeric information by province (CAT format)'"
                            "\nof the following website: https://www.sedecatastro.gob.es/Accesos/SECAccDescargaDatos.aspx"
                        )
                        message_displayed = True
                    time.sleep(3)
                    task_time = time.time() - start_time
            except KeyboardInterrupt:
                utils.log_detail("Process interrupted by user. Exiting gracefully...")
                return None

        return CAT_file

    # Ensure directories exist
    os.makedirs(f"{CAT_files_dir}", exist_ok=True)
    os.makedirs(f"{CAT_files_dir}/parquet", exist_ok=True)

    inputfile = get_CAT_file_path(CAT_files_dir, cadaster_code, timeout=wait_timeout)

    if inputfile is not None:
        combined_dfs = process_file_in_chunks(inputfile, CAT_files_dir, cadaster_code, allowed_dataset_types)
        return combined_dfs
