# hypercadaster_ES

A comprehensive Python library for downloading, processing, and analyzing Spanish cadastral data with integration of external geographic datasets and EnergyPlus model generation.

[![Python Version](https://img.shields.io/badge/python-3.12+-blue.svg)](https://python.org)
[![License](https://img.shields.io/badge/license-EUPL%20v1.2-blue.svg)](https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12)
[![Version](https://img.shields.io/badge/version-1.10.0-green.svg)](https://github.com/BeeGroup-cimne/hypercadaster_ES)

## 🎯 Overview

**hypercadaster_ES** is a powerful Python library designed for comprehensive analysis of Spanish cadastral data. It provides tools for downloading official cadastral information, integrating it with external geographic datasets, performing advanced building analysis including geometric inference, orientation analysis, and exporting building models for energy simulation (EnergyPlus IDF).

### Key Features

- 🏘️ **Comprehensive Cadastral Data Access**: Download building and parcel data from the Spanish Cadastre, and nationwide address points from CartoCiudad (CNIG)
- 🗺️ **Multi-source Data Integration**: Merge with census tracts, postal codes, elevation models, and OpenStreetMap data
- 🧮 **Socioeconomic Enrichment**: INE indicators via `social_ES` (income atlas, population, education, dwelling stock & tenure, empty & secondary dwellings, rental & housing prices, electricity) joined per building, plus per-building Essential-Characteristics downscaling
- 🛰️ **Satellite Surface Indicators**: Summer NDVI (Sentinel-2) and land surface temperature (Landsat 8/9) per building and its surroundings via `merge(remote_sensing_layer=True)` (through [greenshadow](https://github.com/BeeGroup-cimne/greenshadow)), aggregated to square grids, H3 hexagons and street networks ([city2graph](https://city2graph.net))
- 🌦️ **Weather Enrichment**: Annual ERA5-Land climate indicators per building (heating/cooling degree days, precipitation, solar irradiation, temperature, humidity, wind) via `merge(weather_layer=True)`, gathered from the Copernicus analysis-ready (ARCO) Zarr stores
- 🏗️ **Advanced Building Analysis**: Geometric inference, floor footprint calculation, building space classification, shadow analysis
- 📊 **Orientation & Environmental Analysis**: Building orientation analysis, street relationships, shadow calculations, terrain analysis
- 🔌 **External Tool Integration**: Export capabilities for building energy simulation tools (EnergyPlus via eppy+geomeppy)
- 📈 **Scalable Processing**: Optimized for large-scale municipal and provincial analysis with DuckDB persistence
- ⚡ **Memory Efficient**: Central DuckDB database reduces memory footprint; heavy BLOB columns loaded on demand

## 📚 Documentation

### Getting Started
- [**Installation & Quick Start**](docs/installation-quickstart.md) - Installation methods, basic usage, and first steps
- [**Configuration & Examples**](docs/configuration-examples.md) - Advanced configuration and example workflows

### Library Reference
- [**Energy Model & Scenarios**](docs/energy-model.md) - How the EnergyPlus model is built, the occupant-behaviour model, and the scenarios
- [**Land Surface Temperature Models**](docs/lst-model.md) - How the satellite NDVI / LST layer, the per-pixel LST model at the Landsat overpass and the MODIS afternoon / evening / night fusion are computed and validated, and how the night LST feeds the weather indicators
- [**Weather Indicators & Microclimate**](docs/microclimate.md) - How the ERA5-Land climate is brought to each building: elevation (lapse rate), distance to the sea, the urban heat island from the night LST, and aligned to the weather stations of the area (kriging of their daily errors); validated against Meteocat and AEMET stations
- [**Heat in the City: Urban Heat Island & Pedestrian Heat Stress**](docs/heat-stress.md) - What the air, surface and pedestrian heat maps show; how the urban heat island is added to the air, and how the mean radiant temperature and UTCI a pedestrian meets are computed from the ICGC LiDAR (Catalonia), checked against Barcelona's Aribau and Balmes streets
- [**Library Structure**](docs/library-structure.md) - Module overview and key entry points
- [**Visualisation**](docs/visualisation.md) - Every plot the library draws, with figures: maps, terrain, wall types, thermal zones, shadows, the 3-D views and the scenario report
- [**Data Sources & Coverage**](docs/data-sources-coverage.md) - Available datasets and geographic coverage
- [**Aggregation Indicators**](docs/aggregation-indicators.md) - Every field of the aggregation output (grid / H3 cells, overview cells, buildings, weather stations, rasters): unit, source column, how it is aggregated, what empty cells get, and the QGIS map that draws it
- [**Output Data Schema**](docs/output-schema.md) - Complete data structure and column reference
- **API Reference** - Generated from docstrings with [pdoc](https://pdoc.dev): run `./scripts/build_api_docs.sh` and open `docs/api/index.html`

### Development
- [**Contributing**](docs/contributing.md) - How to contribute to the project
- [**Changelog**](docs/changelog.md) - Version history and changes

## 🚀 Quick Start

### Library installation
```bash
pip install hypercadaster-ES
```

### Basic Usage
```python
import hypercadaster_ES as hc

# Download data for Barcelona municipality
hc.download("./data", cadaster_codes=["08900"])

# Merge all data into a unified GeoDataFrame (persisted to building_results.duckdb internally)
gdf = hc.merge("./data", cadaster_codes=["08900"])

# Optional: save the GeoDataFrame for later use (e.g., as Parquet or pickle)
gdf.to_parquet("./data/barcelona_data.parquet")  # or to_pickle(..., compression="gzip")
```

### Accessing Results via DuckDB
The central `building_results.duckdb` is the canonical artifact. Query
directly instead of materialising full GeoDataFrames:

```python
# Read inferred indicators from DB (returns pandas DataFrame)
br = hc.utils.read_br_inferred_indicators("08900", "./data")

# Fetch heavy shadow/terrain columns for one building (on demand)
heavy = hc.utils.get_heavy_columns_for_building(
    "./data", "08900", "8341105DF2884A"
)

# Access other tables via ResultsHandle (advanced)
from hypercadaster_ES import _db
handle = hc.ResultsHandle("./data/results/building_results.duckdb", "08900")
spaces_df = handle.sbr_to_pandas()  # space-level results
```

For detailed installation instructions and advanced examples, see [Installation & Quick Start](docs/installation-quickstart.md).

## 🎯 Key Applications

- **Urban Planning & Municipal Management**: Building stock analysis, zoning compliance, infrastructure planning
- **Energy & Environmental Analysis**: Building energy modeling, carbon footprint analysis
- **Real Estate & Economic Analysis**: Property valuation, market analysis, location intelligence
- **Academic Research**: Urban geography, transportation research, social sciences applications

## 📊 Geographic Coverage

- **National Coverage**: Complete coverage of peninsular Spain, Balearic Islands, Canary Islands (except Basque Country and Navarre)
- **Enhanced Coverage**: Additional Barcelona open data layers
- **Scale Range**: Individual buildings to entire autonomous communities

## 🏗️ Advanced Features

- **Building Inference Engine**: Advanced geometric analysis, floor footprint calculation, orientation analysis, shadow and terrain analysis
- **Multi-source Integration**: Cadastral, census, elevation, postal, and OpenStreetMap data
- **CAT Files Support**: Detailed building space classification from official cadastral CAT format
- **Energy Simulation Ready**: Export formats compatible with building energy simulation tools (EnergyPlus IDF via hc.energy.build_energy_model)
- **POI Proximity Analysis**: Points of interest from OpenStreetMap with distance-based indicators
- **Socioeconomic Layer**: INE indicators via `social_ES` joined at the finest geographic level (`merge(social_ES_layer=True)`), each figure taken from a single source dataset, with `ec__*` Essential-Characteristics downscaling when CAT files are used
- **Satellite Layer**: NDVI and land surface temperature on one 10 m raster per municipality (`merge(remote_sensing_layer=True)` → `rs__*`), plus pixel aggregations to grid / H3 / street network (`hc.remote_sensing`); ERA5-Land-driven LST models for the season, its heatwave days and its hottest day at the Landsat overpass (`hc.lst_model`) and in the afternoon, evening and night from MODIS (`hc.lst_fusion`)
- **Weather Layer**: Annual ERA5-Land climate indicators per building (`merge(weather_layer=True)`) — degree days, precipitation, irradiation, temperature, humidity, wind — via the Copernicus analysis-ready (ARCO) Zarr stores with `cdsapi` fallback
- **Commercial Premises Analysis**: Barcelona-specific ground floor commercial data

## 👥 Authors & Contributors

**Main Authors:**
- **Jose Manuel Broto Vispe** - jmbroto@cimne.upc.edu
- **Gerard Mor** - gmor@cimne.upc.edu
- **Maite Sellart** - tsellart@cimne.upc.edu

**Co-authors:**
- **David Blanco** - dblanco@cimne.upc.edu
- **Kerin Cardona** - kcardona@cimne.upc.edu
- **Jordi Cipriano** - cipriano@cimne.upc.edu
- **Gerard Laguna** - glaguna@cimne.upc.edu
- **Nadiya Mehraj** - nmehraj@cimne.upc.edu

**Institutional Affiliations:**
- **CIMNE** - Centre Internacional de Mètodes Numèrics en Enginyeria, Building Energy and Environment (BEE) group
- **Universitat Politècnica de Catalunya (UPC)** - Technical University of Catalonia

## 📄 License

This project is licensed under the **EUPL v1.2**. See the [license](https://joinup.ec.europa.eu/collection/eupl/eupl-text-eupl-12) for details.

---

*hypercadaster_ES - Built with ❤️ for the Spanish urban analysis and building research community*

*Last updated: December 2026 | Version 1.10.0*