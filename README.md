# Global Remote Sensing Precipitation Products

A [marimo](https://marimo.io) notebook (`precipitation_products_access.py`) that
compares six gridded daily precipitation products — CHIRPS, IMERG, GSMaP, ERA5,
MSWEP and GPCP — for the region around Kathmandu, Nepal, over 25–30 September 2024.

The products come from Google Earth Engine (CHIRPS, IMERG, GSMaP), the Copernicus
Climate Data Store (ERA5), and manually downloaded files in `data/` (MSWEP, GPCP).
They are plotted side by side with a shared colour scale so their differences
become visible.

Run the notebook with:

```bash
conda env create --file environment.yml
conda activate precipitation-products
marimo edit precipitation_products_access.py
```

## Data files and outputs

- **CHIRPS, IMERG, GSMaP** — no local files: read directly from Google Earth Engine.
- **ERA5** — downloaded via the Climate Data Store to `data/era5_daily_tp_kathmandu.nc` and read back from there.
- **MSWEP** — daily `YYYYDDD.nc` files (day-of-year names) read from `data/drive-download-20261120T140858Z-1-001/`.
- **GPCP** — daily `GPCPDAY.3.3_GPCPDAY_L3_YYYYMMDD_V3.3.nc4` files read from `data/`.
- **Figures** — each comparison figure is saved as `product_comparison_kathmandu_<date>.png` in the working directory.
- **`data/`** — the folder itself is tracked in git (via `.gitkeep` placeholders), but the NetCDF files in it are gitignored: place your downloaded files there.
