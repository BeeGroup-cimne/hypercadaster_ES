import pathlib
from setuptools import find_packages, setup

HERE = pathlib.Path(__file__).parent

VERSION = "1.10.0"
PACKAGE_NAME = "hypercadaster_es"
AUTHOR = "Jose Manuel Broto Vispe"
AUTHOR_EMAIL = "jmbroto@cimne.upc.edu"
URL = "https://github.com/BeeGroup-cimne"

LICENSE = "EUPL-1.2"
DESCRIPTION = "Python library to obtain the Spanish cadaster data joined with external attributes."
LONG_DESCRIPTION = (HERE / "README.md").read_text(encoding="utf-8")
LONG_DESC_TYPE = "text/markdown"

INSTALL_REQUIRES = [
    # --- Core numerics & ML ---
    "numpy>=1.24,<3.0",
    "scipy>=1.10,<2.0",
    "pandas>=2.1,<3.0",
    "polars>=1.21,<2.0",  # rolling_min(min_samples=...)
    "scikit-learn>=1.3,<2.0",
    "joblib>=1.3",
    "threadpoolctl>=3.3",

    # --- Parallel & task orchestration ---
    "dask>=2024.4",
    "cloudpickle>=3.0",
    "toolz>=0.12",
    "partd>=1.4",

    # --- Geospatial core (ABI-sensitive caps) ---
    "shapely>=2.0,<3.0",
    "pyproj>=3.5,<4.0",
    "rasterio>=1.3,<2.0",
    "geopandas>=1.1.2,<1.2",
    "pyogrio>=0.8,<1.0",
    "affine>=2.4",
    "snuggs>=1.4",
    "pygeoif>=0.7",

    # --- OSM / Networks ---
    "pyrosm>=0.6",  # local PBF POI parsing (MIT); avoids Overpass rate limits
    "networkx>=3.2",

    # --- Energy modeling (EnergyPlus IDF; both MIT-licensed) ---
    "eppy>=0.5.63",
    "geomeppy>=0.12",

    # --- File formats & tabular IO ---
    "pyarrow>=23.0.1",
    "openpyxl>=3.1",
    "et-xmlfile>=1.1",
    "arrow>=1.4.0",
    "lxml>=6.1.0",
    "duckdb>=1.5.3,<3",

    # --- Weather (ERA5-Land -> EPW) ---
    "cdsapi>=0.7",  # Copernicus CDS client (Apache-2.0)
    "xarray>=2024.1",  # (Apache-2.0)
    "cfgrib>=0.9.10",  # GRIB engine for xarray; pulls eccodes (Apache-2.0)
    "pvlib>=0.11",  # solar position / irradiance (BSD-3)
    "pythermalcomfort>=4.0",  # heat index (Lu & Romps) for the heat-stress counts (MIT)

    # --- Web / HTTP ---
    "requests>=2.33,<3.0",
    "urllib3>=2.8,<3",
    "charset-normalizer>=3.3",
    "idna>=3.15",
    "certifi>=2026.10.18",
    "beautifulsoup4>=4.12",
    "soupsieve>=4.0",
    "xmltodict>=0.13",

    # --- Plotting & visuals ---
    "matplotlib>=3.8,<4",
    "contourpy>=1.2",
    "cycler>=0.12",
    "kiwisolver>=1.4",
    "fonttools>=4.53",
    "pillow>=13.0",
    "folium>=0.20.0",
    "contextily>=1.5",  # basemap tiles (BSD-3); imported at module level in utils
    "plotly>=5.20",  # interactive energy-scenario reports (MIT)

    # --- CLI & packaging helpers ---
    "click>=8.1",
    "click-plugins>=1.1",
    "cligj>=0.7",
    "packaging>=23.2",

    # --- Dates, timezones & text utils ---
    "python-dateutil>=2.8.2",
    "pytz>=2024.1",
    "tzdata>=2024.1",
    "regex>=2023.12,<2027.0",
    "tqdm>=4.66",
    "six>=1.16",

    # --- YAML / config ---
    "PyYAML>=6.0",

    # --- Socioeconomic INE datasets (EUPL-1.2) ---
    # 1.0.3 emits the Essential-Characteristics variables already translated to
    # English snake_case and adds the dwellings / empty-and-secondary censuses;
    # 1.0.6 reads the cached censuses without contacting www.ine.es (before, an
    # INE outage lost the population/education/essential-characteristics layers).
    "social_ES>=1.0.6",
]


setup(
    name=PACKAGE_NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=LONG_DESCRIPTION,
    long_description_content_type=LONG_DESC_TYPE,
    author=AUTHOR,
    author_email=AUTHOR_EMAIL,
    url=URL,
    license=LICENSE,
    packages=find_packages(),
    include_package_data=True,
    package_data={
        'hypercadaster_es': ['cached_files/*.xlsx'],
        'hypercadaster_ES': ['energy_config.yaml', 'aggregation_config.yaml'],
    },
    license_files=("LICENSE",),
    install_requires=INSTALL_REQUIRES,
    python_requires=">=3.12",
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research", 
        "License :: OSI Approved :: European Union Public Licence 1.2 (EUPL 1.2)",
        "Programming Language :: Python :: 3.12",
        "Topic :: Scientific/Engineering :: GIS",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "Operating System :: OS Independent",
    ],
    keywords="cadastral data, geospatial, spain, gis, real estate",
    extras_require={
        "dev": ["black>=24.0", "ruff>=0.4", "pytest>=7.0", "pytest-cov>=4.0", "pdoc>=14.0"],
        # Satellite NDVI / LST layer (greenshadow is EUPL-1.2 and needs GDAL;
        # its satellite extra brings pystac-client, planetary-computer, odc-stac,
        # rioxarray: MIT/Apache-2.0).
        "remote_sensing": ["greenshadow[satellite]>=1.4.0"],
        # Pedestrian heat stress from the ICGC LiDAR (Catalonia; greenshadow's
        # terrain and tree crowns, EUPL-1.2, with laspy and numba).
        "outdoor_comfort": ["greenshadow>=1.4.0"],
        # ... its rays on an NVIDIA GPU (numba-cuda, BSD-2; else on the CPU).
        "outdoor_comfort_gpu": ["greenshadow>=1.4.0", "numba-cuda[cu13]>=0.30"],
        # H3 and street-network aggregations (h3: Apache-2.0, city2graph: BSD-3).
        "aggregation": ["h3>=4.0", "city2graph>=1.2"],
        # "pdal": ["pdal>=3.0"],  # if/when you wire PDAL features
    },
)
