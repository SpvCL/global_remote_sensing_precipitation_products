import marimo

__generated_with = "0.25.1"
app = marimo.App(width="medium")


@app.cell
def _():
    return


@app.cell
def _():
    import marimo as mo
    import xarray as xr
    import ee
    import xee
    import xee.helpers as helpers
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    import datetime as dt
    import pandas as pd

    return ccrs, cfeature, dt, ee, helpers, mo, pd, plt, xr


@app.cell
def _(mo):
    mo.md(r"""
    # Comparing daily precipitation products — Kathmandu, 25–30 Sep 2024

    This notebook loads **six gridded precipitation products** for one region and one
    week, and plots them side by side so their differences become visible.

    **The products** (each differs in *how* it was made — that is the whole point of the
    comparison):

    - **CHIRPS** — gauge observations blended with infrared satellite estimates. Built
      for drought/famine early warning. 0.05°, daily, 1981–present. Strong where gauges
      exist; smooths extremes.
    - **IMERG (V07)** — pure satellite product (microwave + infrared, multi-sensor).
      0.1°, half-hourly, 2000–present. Good at *where/when* rain happens, weaker on
      exact amounts.
    - **GSMaP (v8, operational)** — JAXA's satellite retrieval, similar family to
      IMERG. 0.1°, hourly. Often behaves differently from IMERG in complex terrain.
    - **ERA5** — ECMWF reanalysis: a physics model constrained by observations. 0.25°,
      hourly. Globally consistent but precipiation is model-generated, not measured.
    - **MSWEP (V3)** — the "everything blend": gauges + satellite + reanalysis, merged
      with machine learning. 0.1°, 3-hourly. Usually the best performer *where gauges
      are ingested* — which is also its caveat (partial self-validation).
    - **GPCP (V3.3)** — WMO-sponsored low-resolution product (gauge + satellite).
      1°, daily/monthly, 1979–present. Too coarse for local detail, but globally
      homogeneous.

    **Shared conventions** used throughout, so every product can be treated identically:

    1. the precipitation variable is called `precipitation`, in **mm/day**;
    2. spatial dimensions are called `x` (longitude) and `y` (latitude), cropped to the
       region under study (±6° around Kathmandu);
    3. the time dimension contains **one value per day**;
    4. each dataset carries a short name in its `id` attribute (used as plot title).

    Every loading section below ends by enforcing these four conventions, that is why
    the plotting function can ignore which product it is drawing.


    **"A day range"** is defined differently by each data portal:
    * Google Earth Engine filterDate treats the end date as EXCLUSIVE → [start, end) is exactly our 6 days, no adjustment needed;
    * the CDS daily-statistics request treats the end date as INCLUSIVE → requesting start/end would give 7 days, so we trim ERA5 to this index afterwards;
    * the manually downloaded files simply exist as one file per day, so we loop over these dates.
    """)
    return


@app.cell
def _(dt, pd):
    lat_kath, lon_kath = 27.70169, 85.3206  # coordinates of the region under study

    N = lat_kath + 6  # North bound of the region under study
    S = lat_kath - 6  # South bound of the region under study
    W = lon_kath - 6  # West bound of the region under study
    E = lon_kath + 6  # East bound of the region under study

    start, end = '2024-09-25', '2024-10-01'  # time under study

    # One shared calendar for ALL products: 25–30 Sep 2024 (6 days).

    d0, d1 = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    idx = pd.date_range(start, end, inclusive='left')  # the 6 days we compare
    return E, N, S, W, end, idx, start


@app.cell
def _(mo):
    mo.md(r"""
    ### CHIRPS, IMERG and GSMaP via [Google Earth Engine](https://earthengine.google.com/)

    These three products are hosted as ready-made collections in Google Earth Engine
    (GEE), so they can be loaded *directly into the notebook* — no manual downloads.
    A Google account and an Earth Engine project are required (ours is called
    "_precipitationpresentationprep_").

    The workflow for each collection:

    1. build the collection **server-side** (filter by date, select the precipitation
       band) — GEE only sends back what we ask for, which keeps the transfer small;
    2. extract the grid definition of the collection and open it as an `xarray`
       Dataset via the `xee` engine;
    3. crop to the region, rename variables/attributes to the shared conventions,
       and aggregate to daily sums (IMERG is half-hourly, GSMaP hourly).
    """)
    return


@app.cell
def _(ee):
    # First we authenticate on Google Earth Engine and go through the project.
    # A browser window/tab opens the first time (and whenever the token expires).
    ee.Authenticate()
    ee.Initialize(project='precipitationpresentationprep')  # make sure to have a project at your disposal
    return


@app.cell(hide_code=True)
def _(E, N, S, W, dt, ee, end, helpers, start, xr):
    # --- Build the collections server-side ---
    # {display name: (GEE collection ID, band with the precipitation estimate)}
    # `filterDate` is end-exclusive, so [start, end) = our 6 shared days.
    collections = {
        'CHIRPS': ('UCSB-CHG/CHIRPS/DAILY', 'precipitation'),
        'IMERG': ('NASA/GPM_L3/IMERG_V07', 'precipitation'),
        'GSMaP': ('JAXA/GPM_L3/GSMaP/v8/operational', 'hourlyPrecipRateGC'),
    }

    region = {  # the region to extract, in the dataset's own coordinate names
        'x': slice(W, E),
        'y': slice(S, N),
    }

    _ds_list = []
    for _name, (_collection_id, _band) in collections.items():
        _image = (
            ee.ImageCollection(_collection_id)
              .filterDate(start, end)
              .select(_band)
        )

        # Extract the grid parameters from the collection (docs recipe #1).
        _grid = helpers.extract_grid_params(_image)

        # Open as an xarray Dataset (docs: open_dataset signature).
        _ds = xr.open_dataset(
            _image,
            engine='ee',
            crs=_grid['crs'],
            crs_transform=_grid['crs_transform'],
            shape_2d=_grid['shape_2d']
        )

        # Crop to the region under study — shared convention #2.
        _ds = _ds.sortby('y').sel(region)

        # Shared conventions #1, #2, #4: variable name, dim names, product id.
        _ds = _ds.rename({_band: 'precipitation'})
        _ds.attrs['id'] = _name

        # Shared convention #3: exactly one value per day. IMERG arrives
        # half-hourly and GSMaP hourly, so if consecutive times are closer
        # than a day apart, aggregate the sub-daily values into daily SUMS.
        if _ds.time.values[1] - _ds.time.values[0] < dt.timedelta(days=1):
            _ds = _ds.resample(time='1D').sum()

        _ds_list.append(_ds)

    chirps, imerg, gsmap = _ds_list
    return chirps, gsmap, imerg


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### ERA5 using the [Climate Data Store](https://cds.climate.copernicus.eu/datasets)

    ERA5 is *not* available via Earth Engine, so we use the Copernicus **Climate Data
    Store (CDS)** instead. Unlike GEE, the CDS **downloads a file to your device**
    rather than streaming from the cloud. A (free) account is required: log in once,
    accept the dataset licence, and put your Personal Access Token in `~/.cdsapirc`.

    The request below already handles two things the CDS would otherwise trip us up on:

    - **area**: `area=[N, W, S, E]` crops the download to our region server-side;
    - **day definition**: `daily_statistic='daily_sum'` lets the CDS sum the hourly
      accumulations into daily totals *for us* (we chose UTC days here; a
      `time_zone` parameter exists if we ever want local-time days).

    One caveat worth remembering: ERA5's "total precipitation" is the model's
    accumulated amount, so its daily totals can sit slightly differently on the
    clock than gauge-based products' days, which is a subtlety when comparing to daily
    gauge data.
    """)
    return


@app.cell
def _(E, N, S, W, end, start):
    import cdsapi
    client = cdsapi.Client()
    client.retrieve(
        'derived-era5-single-levels-daily-statistics',
        {
            'product_type': ['reanalysis'],
            'variable': ['total_precipitation'],
            'date': f'{start}/{end}',       # CDS: end date INCLUSIVE
            'daily_statistic': 'daily_sum',  # sum hourly accumulations per day
            'time_zone': 'utc+00:00',        # days defined in UTC
            'frequency': '1_hourly',
            'area': [N, W, S, E],            # [North, West, South, East]
            'data_format': 'netcdf',
            'download_format': 'unarchived',
        },
        'data/era5_daily_tp_kathmandu.nc'  # change to the right path to the data
    )
    return


@app.cell
def _(idx, xr):
    era5 = xr.load_dataset('data/era5_daily_tp_kathmandu.nc')  # change to the right path to the data

    # Align with the shared conventions. Note the chain order:
    #  1. rename dims/variables to the shared names;
    #  2. multiply by 1000 — CDS returns metres of water, we work in millimetres.
    #     (Arithmetic on a Dataset drops its attributes, so `id` is set AFTER.)
    #  3. trim to `idx` — the CDS request included the end date, giving 7 days
    #     where every other product has 6. Selecting on the shared calendar
    #     guarantees all products align on exactly the same days.
    era5 = era5.rename({'valid_time': 'time', 'tp': 'precipitation',
                        'longitude': 'x', 'latitude': 'y'}) * 1000
    era5 = era5.sel(time=idx)
    era5.attrs['id'] = 'ERA5'
    return (era5,)


@app.cell
def _(mo):
    mo.md(r"""
    ### MSWEP from [GloH2O](https://www.gloh2o.org/)

    MSWEP is free for non-commercial use, but not openly downloadable: you submit a
    request form and GloH2O emails you access to a shared drive with the data. We
    downloaded the daily files **manually** into `data/` — there is no public API.

    The daily files are named `YYYYDDD`, where `DDD` is the **day of the year**
    (e.g. 25 Sep 2024 → `2024269`). Rather than hand-computing day-of-year numbers
    (error-prone in leap years like 2024!), we let pandas do it with the `%j`
    strftime directive.
    """)
    return


@app.cell
def _(E, N, S, W, idx, xr):
    mswep_days = []

    # Each day is one small NetCDF file; loop over the shared calendar.
    for _day in idx:
        # %Y%j = year + zero-padded day-of-year → e.g. '2024269'
        _fname = 'data/drive-download-20261120T140858Z-1-001/{}.nc'.format(  # change to the right path to the data
            _day.strftime('%Y%j'))
        _ds_d = xr.open_dataset(_fname)

        # Crop to the region — sort first so the slice works ascending.
        _ds_d = _ds_d.sortby('lat').sel(lat=slice(S, N), lon=slice(W, E))
        mswep_days.append(_ds_d)

    # Combine the daily files into one dataset along time…
    mswep = xr.concat(mswep_days, dim='time')
    # …and enforce the shared conventions (#1, #2, #4).
    mswep = mswep.rename({'lon': 'x', 'lat': 'y'})
    mswep.attrs['id'] = 'MSWEP'
    return (mswep,)


@app.cell
def _(mo):
    mo.md(r"""
    ### GPCP from [NASA Earthdata](https://opendap.earthdata.nasa.gov/)

    GPCP daily files come from NASA's Earthdata Cloud: again registration-based
    access, and again we downloaded the files manually into `data/`.

    Its daily files are named with plain `YYYYMMDD` dates (see the product README) —
    different convention, same loop structure as MSWEP. Note that GPCP's native grid
    is **1°**, so in our 12°×12° window it has only ~12×12 grid cells: the visibly
    coarsest panel in the plots is *by construction*, not by accident.
    """)
    return


@app.cell
def _(E, N, S, W, idx, xr):
    gpcp_days = []

    # Same structure as the MSWEP cell, only the filename format differs.
    for _day in idx:
        _fname = 'data/GPCPDAY.3.3_GPCPDAY_L3_{}_V3.3.nc4'.format(  # change to the right path to the data
            _day.strftime('%Y%m%d'))  # YYYYMMDD
        _ds_d = xr.open_dataset(_fname, engine='netcdf4')

        # Cropping early keeps the (much larger) file handling light later.
        _ds_d = _ds_d.sortby('lat').sel(lat=slice(S, N), lon=slice(W, E))
        gpcp_days.append(_ds_d)

    gpcp = xr.concat(gpcp_days, dim='time')

    # Shared conventions: GPCP also names its variable differently ('precip').
    gpcp = gpcp.rename({'lon': 'x', 'lat': 'y', 'precip': 'precipitation'})
    gpcp.attrs['id'] = 'GPCP'
    return (gpcp,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Plotting the products side by side

    The function below is deliberately product-agnostic: thanks to the four shared
    conventions, it can plot any of our datasets without knowing where the data came
    from. All six panels share one colour scale (built from the 2nd–98th percentiles
    of **all** products together), so colours, not just shapes, are directly
    comparable between panels.
    """)
    return


@app.cell
def _(ccrs, cfeature, pd, plt):
    def plot_side_to_side(datasets, day):
        """
        Plot daily precipitation maps for several products side by side,
        sharing one common colour scale.

        Layout is a fixed 2x3 grid: the datasets in `datasets` fill the panels
        row-wise (top-left → bottom-right). Each panel shows `precipitation`
        at time *position* `day`, drawn on a PlateCarree map with coastlines
        and borders.

        All panels share a single vmin/vmax derived from the 2nd and 98th
        percentiles of all datasets combined, so colours are directly
        comparable across products. One figure-level colorbar (attached to
        the last panel's mappable) serves the whole figure.

        The suptitle shows the calendar date resolved from
        datasets[0].time[day]; a ValueError is raised if the products' time
        coordinates disagree on the date at that position.

        Parameters
        ----------
        datasets : sequence of xr.Dataset
            Datasets to plot, in panel order. Each must follow the shared
            conventions (see top of the notebook):
              - a `precipitation` variable with dims ('time', 'y', 'x'),
              - coordinates 'x' (longitude) and 'y' (latitude),
              - an 'id' attribute used as the panel title.
            The 2x3 layout holds at most 6 datasets; zip() silently drops
            extras and leaves empty axes for fewer.
        day : int
            Time POSITION to display (index into the concatenated dataset,
            not a calendar date). The suptitle shows the corresponding date.

        Returns
        -------
        matplotlib.figure.Figure
            The figure containing all panels.

        Notes
        -----
        - vmin/vmax use robust percentiles (2/98) rather than min/max so a
          single extreme value cannot wash out the colour scale.
        - Units are labelled "mm/day"; inputs must be daily totals in mm.
        - Data are plotted with an explicit PlateCarree transform, so the
          function stays correct even if the axes projection changes.
        """
        def style_map(ax):
            # Cartographic dressing shared by every panel.
            # (STATES adds US state outlines — a no-op outside the US, kept
            # here so the same function also works for a US case study.)
            ax.add_feature(cfeature.STATES, linewidth=0.2, edgecolor="0")
            ax.coastlines(lw=0.7, color="0.25")
            ax.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor="0")
            ax.set_facecolor("#f3f6f8")   # pale blue-grey "ocean" backdrop
            ax.gridlines(
                draw_labels=False,
                linewidth=0.2,
                color="gray",
                alpha=0.35,
                linestyle="--",
            )

        # Shared colour scale across ALL panels, computed once:
        # 2nd–98th percentile across every dataset keeps the products
        # comparable and is robust to isolated extremes.
        vmin = min(float(ds.precipitation.quantile(0.02)) for ds in datasets)
        vmax = max(float(ds.precipitation.quantile(0.98)) for ds in datasets)

        # Resolve the calendar date at this time position, and make sure
        # all products agree — a silent mismatch would put a wrong date in
        # the title.
        times = [pd.to_datetime(ds.time.isel(time=day).values) for ds in datasets]
        if len({t.date() for t in times}) > 1:
            raise ValueError(
                f"Products disagree on the date at time index {day}: "
                f"{[str(t) for t in times]}"
            )
        date_str = f"{times[0]:%d %b %Y}"

        fig, axs = plt.subplots(
            2, 3,
            figsize=(12, 5),
            subplot_kw={"projection": ccrs.PlateCarree()},
        )

        maps = []
        for ds, ax in zip(datasets, axs.flat):        # pairwise dataset→panel
            da = ds.precipitation.isel(time=day)      # select by POSITION

            mappable = da.plot(
                x="x",
                y="y",
                ax=ax,
                transform=ccrs.PlateCarree(),   # explicit: data are plain lon/lat
                cmap="YlGnBu",
                vmin=vmin,
                vmax=vmax,
                add_colorbar=False,             # one shared bar below
            )
            maps.append(mappable)

            style_map(ax)
            ax.set_xlabel("")
            ax.set_ylabel("")
            ax.set_title(ds.attrs["id"], fontsize=9, fontweight="bold")

        # One figure-level colorbar, anchored to the last mappable
        # (identical normalisation makes any of them equivalent).
        fig.colorbar(
            maps[-1],
            ax=axs,
            shrink=0.6,
            pad=0.04,
            label="Precipitation (mm/day)",
        )

        fig.suptitle("Precipitation in Nepal on {}".format(date_str), fontsize=16, fontweight="bold")
        fig.savefig("product_comparison_kathmandu_{}".format(date_str))

        return fig

    return (plot_side_to_side,)


@app.cell
def _(mo):
    # A slider picks the day (position 0–5 = 25–30 Sep 2024) to display.
    day_slider = mo.ui.slider(start=0, stop=5, step=1, value=0, label="Day")
    day_slider
    return (day_slider,)


@app.cell
def _(chirps, day_slider, era5, gpcp, gsmap, imerg, mswep, plot_side_to_side):
    day = day_slider.value

    plot_side_to_side([chirps, imerg, gsmap, era5, mswep, gpcp], day)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What to look for in the comparison

    Move the slider through the week and ask, for each day:

    - **Do the products agree on *whether* it rained, and *where*?**
      Satellite-only products can disagree on rain placement;
      blends (CHIRPS, MSWEP) follow the gauges that went into them.
    - **Do they agree on *how much*?** Panel-by-panel, compare the darkest
      colours. Model- and blend-based products often produce *smoother* fields
      with lower maxima; satellite retrievals can spike higher.
    - **How does the Himalaya's orographic precipitation show up?** Our box spans
      the Gangetic plain (~100 m) to the high Himalaya (>8000 m) — watch how each
      product handles the elevation gradient, and remember that gauge networks
      are extremely sparse at altitude (which anchors CHIRPS/MSWEP, and leaves
      satellite products unconstrained).
    - **Which product looks "blocky"?** That's GPCP — its 1° grid is
      inherent to the product, a reminder that spatial resolution itself is a
      product property to compare, not a flaw of the plotting.

    Keep in mind the products are *not* fully independent: CHIRPS, MSWEP (and
    GPCP's land estimate) all ingest rain-gauge data. If one product "validates
    well", part of that skill may simply be shared gauges.
    """)
    return


if __name__ == "__main__":
    app.run()
