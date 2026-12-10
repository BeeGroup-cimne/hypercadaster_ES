#!/usr/bin/env python3
"""
Building Analysis from Bounding Box Example

This script demonstrates how to analyze building data for all municipalities
within a specified geographical bounding box using hypercadaster_ES.
The script automatically discovers municipalities intersecting the bounding box,
converts INE codes to cadastral codes, and processes building data without
building inference for faster execution.

⚠️  IMPORTANT: For large areas (>20 municipalities or metropolitan regions),
    use buildings_batched_processing.py instead for better performance,
    memory management, and progress monitoring.

Key features demonstrated:
- Automatic municipality discovery from bounding box coordinates
- INE to cadastral code conversion  
- Multi-municipality data download and processing
- All auxiliary data layers included (neighborhoods, postal codes, census, elevations, open data)
- Building processing without geometric inference for performance
- Comprehensive output with address-focused results
- Optimized spatial operations for efficient zone joining

Performance notes:
- This script works well for small to medium areas (1-20 municipalities)
- For the Barcelona metropolitan area (93 municipalities), processing time is ~1-2 hours
- Zone joining has been optimized with vectorized operations for faster processing

Author: hypercadaster_ES examples
"""

import hypercadaster_ES as hc
import pprint as pp

# Configuration
# Working directory where all data will be stored
wd = "/home/gmor/Nextcloud2/Beegroup/data/hypercadaster_ES"  # "/home/gmor/Nextcloud2/Beegroup/data/hypercadaster_ES"

# Define bounding box in longitude/latitude format [min_lon, min_lat, max_lon, max_lat]
# Example: Barcelona metropolitan area
bbox = [1.9, 41.2, 2.6, 41.6]

print("Discovering municipalities within bounding box...")
print(f"Bounding box: {bbox} (lon_min, lat_min, lon_max, lat_max)")

# Get INE municipality codes for municipalities intersecting the bounding box
ine_codes = hc.utils.get_ine_codes_from_bounding_box(wd, bbox)
print(f"Found {len(ine_codes)} municipalities in bounding box:")

# Performance warning for large areas
if len(ine_codes) > 20:
    print(f"\n⚠️  WARNING: Large area detected ({len(ine_codes)} municipalities)")
    print("   For better performance and progress monitoring, consider using:")
    print("   examples/buildings_batched_processing.py")
    print("   This script may take 1-2+ hours to complete.")
    print()

names = hc.utils.municipality_name(ine_codes)
pp.pprint(names, compact=True)

# Convert INE codes to cadastral codes
cadaster_codes = hc.utils.ine_to_cadaster_codes(ine_codes)

# The municipalities touching the box extend beyond it: widen the box to their
# whole outline for the weather grid and the satellite layer.
full_bbox = hc.utils.municipalities_bbox(wd, ine_codes)
print(f"Box widened to the municipalities' outline: {full_bbox}")
print(f"\nCorresponding cadastral codes: {cadaster_codes}")

# Download all required data for discovered municipalities
print("Downloading cadastral and auxiliary data for all municipalities...")
hc.download(
    wd=wd,
    cadaster_codes=cadaster_codes
)

# Configuration parameters for merge operation
# These are explicitly defined for clarity and potential modification
province_codes = None              # Not using province-level codes
neighborhood_layer = True          # Include neighborhood data where available
postal_code_layer = True           # Include postal code boundaries
census_layer = True                # Include INE census tract data
elevations_layer = True            # Include digital elevation model
open_data_layers = True            # Include open data layers where available
building_parts_inference = False   # Disable building geometric inference for faster processing
building_parts_plots = False       # Disable plot generation
plot_zones_ratio = None            # No plot generation needed
use_CAT_files = True               # Use detailed CAT format files
CAT_files_rel_dir = "CAT_files"    # Directory containing CAT files
weather_layer = True               # Add annual ERA5-Land climate indicators
weather_years = 5                  # ...for the 5 most recent complete years
weather_bbox = full_bbox           # Weather grid over the municipalities' whole outline
# Satellite NDVI / LST: joined once at the end over the whole box (one raster,
# continuous across municipal borders), not per municipality inside merge().
remote_sensing_layer = True        # needs: pip install 'hypercadaster_ES[remote_sensing]'
remote_sensing_lst_model = False   # overpass LST model (ERA5-Land driven); memory grows with the box
remote_sensing_lst_fusion = False  # afternoon / evening / night LST from MODIS (implies the model)

# Perform analysis for all municipalities in bounding box
print("Processing data without building inference for faster execution...")
gdf = hc.merge(
    wd=wd, 
    cadaster_codes=cadaster_codes, 
    province_codes=province_codes, 
    ine_codes=ine_codes,
    neighborhood_layer=neighborhood_layer, 
    postal_code_layer=postal_code_layer, 
    census_layer=census_layer,
    elevations_layer=elevations_layer,
    open_data_layers=open_data_layers,
    building_parts_inference=building_parts_inference,
    building_parts_plots=building_parts_plots,
    plot_zones_ratio=plot_zones_ratio,
    use_CAT_files=use_CAT_files,
    CAT_files_rel_dir=CAT_files_rel_dir,
    weather_layer=weather_layer,
    weather_years=weather_years,
    weather_bbox=weather_bbox
)

# Satellite layer over the whole bounding box, after the merge of every municipality
if remote_sensing_layer:
    gdf = hc.remote_sensing.join_remote_sensing(
        gdf, hc.utils.remote_sensing_dir_(wd), bbox=full_bbox,
        lst_model=remote_sensing_lst_model, lst_fusion=remote_sensing_lst_fusion,
        era5_dir=hc.utils.weather_era5_dir_(wd), cadaster_dir=hc.utils.cadaster_dir_(wd))

# Filter only the buildings and the first address
gdf = gdf[~gdf.building_status.isna()]
gdf = gdf.drop_duplicates(subset="building_reference")

# Save results with descriptive naming
bbox_str = f"{bbox[0]}_{bbox[1]}_{bbox[2]}_{bbox[3]}".replace(".", "p")
output_filename = f"{wd}/bbox_{bbox_str}.pkl"
print(f"Saving results to: {output_filename}")
gdf.to_pickle(output_filename, compression="gzip")

print(f"Analysis completed. Processed {len(gdf)} building records from {len(cadaster_codes)} municipalities.")
print(f"Bounding box: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")
print("Note: Building inference was disabled for faster multi-municipality processing.")