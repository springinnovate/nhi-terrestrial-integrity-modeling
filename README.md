# NHI Terrestrial Integrity Modeling

## Where does vegetation follow the gradients seen at reference sites?

A dry ridge can have less tree cover than a wet valley even when both follow the
same ecological gradient. Given the rainfall, soils and terrain at each location,
what vegetation would we expect at each one? The model learns those relationships
at reference sites you choose, then predicts vegetation across your region. It
compares observations with predictions using Mahalanobis distance. **The errors
at held-out reference sites define what “close” means**, including how different
responses miss their predictions together.

**Try the map.** In EOLabs, open **Choose a tool → Data tools → Map ecosystem
similarity to reference conditions**. Choose an area of interest (AOI) and
reference sites, run the tool, then pick pixels outside the sites to compare.
[Open the WWF Resilience Platform](https://resilience.wwfus.science/) · [Run the analysis locally](#run-the-analysis)

![EOLabs map of Sabah with cream reference polygons, a purple-to-yellow similarity surface and a histogram of scores.](docs/images/sabah-reference-similarity.jpg)

**Sabah, Malaysian Borneo, 2018.** The map scores 237,189 pixels outside the
cream reference polygons. Purple marks the largest departures. Scores rise
through green to bright yellow where observations most closely match the
reference pattern.

| Location | Similarity | What the model found |
| --- | ---: | --- |
| 4.39571° N, 116.93848° E | 0.749 | About 75% of the represented reference area had a larger combined prediction error than this pixel. |
| 5.01434° N, 116.31775° E | 0.0034 | Less than 1% had a larger error. The vegetation here departs unusually far from expectation for its setting. |

<details>
<summary>See the area of interest and the sites used to train the Sabah model</summary>

![EOLabs setup with the Sabah analysis boundary in orange and the selected protected-area polygons in cream on satellite imagery.](docs/images/sabah-reference-sites.jpg)

The orange outline is the Sabah workshop area. For this illustration we chose
the catalog's Category Ia protected-area polygons (`Terrestrial_PA_Ia.gpkg`,
September 2026), filtered to Malaysia (`ISO3` equals `MYS`). Only pixels inside
both a reference polygon and the AOI could train the models. We used the
prepared 2018 Earth Engine inputs on a 500 m grid. The score describes
similarity to this choice of sites. [Protected Planet data](https://www.protectedplanet.net/en/data/wdpca)

</details>

### How the model measures similarity

#### Learn the gradients at reference sites

For pixel $i$, let $\mathbf{x}_i$ be its environmental predictors, such as
rainfall, soil moisture and landform. Let $\mathbf{y}_i$ collect its $m$ observed
ecological responses, such as tree cover, green-up timing and productivity.
For each response $j$, fit a separate curve to the usable reference samples
$R_j$. The feature vector $\boldsymbol{\phi}_j(\mathbf{x})$ contains cubic
spline terms for each continuous predictor and indicator terms for landform.
The ridge fit estimates an intercept $b_j$ and coefficients $\boldsymbol{\beta}_j$.

```math
(\hat b_j,\hat{\boldsymbol{\beta}}_j)
= \underset{b,\,\boldsymbol{\beta}}{\arg\min}
\left\{
\sum_{r\in R_j} w_r
  \left[y_{rj}-b-\boldsymbol{\phi}_j(\mathbf{x}_r)^\top\boldsymbol{\beta}\right]^2
+ \lambda\lVert\boldsymbol{\beta}\rVert_2^2
\right\}
```

Each sampled pixel represents an area $a_r$. The fit weights $w_r$ are those
areas scaled to a mean of one within the fit. The penalty $\lambda$ controls
how strongly the coefficients are shrunk.

#### Measure error where the model has never trained

Hold out whole spatial blocks of reference sites. The South Africa configuration
assigns 100 km blocks to five folds. For each reference pixel $r$ in fold
$k(r)$, predict its response with a model trained on the other folds.
Pool the held-out errors to get one area-weighted root mean squared error
(RMSE) $s_j$ per response.

```math
e^{\mathrm{cv}}_{rj}=y_{rj}-\hat f_j^{(-k(r))}(\mathbf{x}_r),
\qquad
s_j=\sqrt{\frac{\sum_{r\in R_j}a_r(e^{\mathrm{cv}}_{rj})^2}
                    {\sum_{r\in R_j}a_r}}
```

A tree-cover observation five percentage points below prediction is half a
typical error if the held-out RMSE is ten points. The signed standardized
error is $-0.5$. The held-out errors also show which responses tend to miss
together. For example, overpredicting both gross and net productivity may be
common at reference sites.

#### Predict across the region and compare the errors

Refit each response on all its usable reference sites. At an eligible AOI
pixel, apply each final model to the local environment, collect the expected
responses into a vector, and scale the observed-minus-expected differences.

```math
\begin{aligned}
\hat f_j(\mathbf{x}_i) &= \hat b_j+\boldsymbol{\phi}_j(\mathbf{x}_i)^\top\hat{\boldsymbol{\beta}}_j \\
\hat{\mathbf y}_i &= \big(\hat f_1(\mathbf{x}_i),\ldots,\hat f_m(\mathbf{x}_i)\big)^\top \\
\mathbf z_i &= \operatorname{diag}(s_1,\ldots,s_m)^{-1}(\mathbf y_i-\hat{\mathbf y}_i)
\end{aligned}
```

For calibration, form $\mathbf z_r^{\mathrm{cv}}$ from the held-out errors
divided by the same RMSEs. Over the reference samples with all $m$ responses,
let $q_r=a_r/\sum_t a_t$ be each sample's share of represented area. Their
weighted center $\boldsymbol{\mu}$ and covariance $C$ describe the size and
direction of errors seen together at reference sites.

```math
\begin{aligned}
\boldsymbol{\mu} &= \sum_r q_r\mathbf z_r^{\mathrm{cv}} \\
C &= \sum_r q_r(\mathbf z_r^{\mathrm{cv}}-\boldsymbol{\mu})
                 (\mathbf z_r^{\mathrm{cv}}-\boldsymbol{\mu})^\top \\
C_\rho &= (1-\rho)C+\rho\,\operatorname{diag}(C_{11},\ldots,C_{mm})
\end{aligned}
```

Shrinkage toward the diagonal stabilizes the inverse when responses are
strongly correlated ($\rho=0.10$ in the supplied configuration). The
**Mahalanobis distance** measures how far a pixel's error vector lies from
that reference center. An error along a direction that varies widely among
reference sites counts less than an equally large error in a tightly
constrained direction.

```math
D_i=\sqrt{(\mathbf z_i-\boldsymbol{\mu})^\top C_\rho^{-1}(\mathbf z_i-\boldsymbol{\mu})}
```

Compute each reference distance $D_r^{\mathrm{cv}}$ the same way using its
held-out vector. Rank the mapped pixel against that distribution. The
departure percentile $P_i$ counts the area at or below its distance.
EOLabs displays the complementary **reference similarity** $S_i$.

```math
P_i=\sum_r q_r\,\mathbf{1}\!\left[D_r^{\mathrm{cv}}\le D_i\right],
\qquad S_i=1-P_i
```

Larger $S_i$ means the combined response is more reference-like for that
environment. Reference pixels and pixels missing a fitted response receive
no similarity score. To investigate a low score, inspect the signed
response rasters to see which observations were above or below expectation.
Attributing the departure to degradation takes ecological evidence.
[Model fitting and validation](scripts/habitat_training.py) · [Distance and raster prediction](scripts/habitat_condition.py)

### Earth Engine datasets

The provided stack defines 18 candidate responses and 20 environmental predictors.
Individual products have different footprints and native resolutions. For example,
gridMET drought covers the contiguous United States. The model screens bands for
coverage in the selected area. The grassland example also builds a reference
mask (`d01`). The Sabah run supplied its own reference polygons.
[Band definitions, asset IDs and thresholds](config/south_africa_reference_condition_analysis.toml) · [Earth Engine calculations](scripts/earth_engine_stack.py)

| Role and bands | What the bands measure | Earth Engine catalog or data provider |
| --- | --- | --- |
| Reference mask · d01 | Persistent natural or semi-natural grassland with low human pressure | [Global Pasture Watch grassland probability][grassland], [Global Human Modification 2022][hm], [WCS Human Footprint (HII)][hii] |
| Response · d02–d03 | Median and 95th-percentile vegetation greenness (NDVI) | [Landsat 8-day NDVI][landsat] |
| Response · d04–d07, d17 | Green-up timing, length and number of growing seasons | [MODIS land cover dynamics (MCD12Q2)][phenology] |
| Response · d08–d11 | Short vegetation height and fractions of tree cover, non-tree vegetation and bare ground | [Global Pasture Watch short vegetation height][height], [MODIS vegetation continuous fields (MOD44B)][cover] |
| Response · d12–d16, d18–d19 | Leaf area, absorbed photosynthetically active radiation (FPAR), net and gross primary productivity | [MODIS LAI/FPAR (MOD15A2H)][lai], [MODIS annual productivity (MOD17A3HGF)][productivity] |
| Predictor · d20–d29 | Temperature, precipitation, growing-season climate, rainfall variability and drought | [ERA5 daily][era5d], [ERA5 monthly][era5m], [MODIS growing-season dates][phenology], [gridMET drought][drought] |
| Predictor · d30–d32 | Burned months, variation in surface water and distance to streams | [VIIRS burned area (VNP64A1)][fire], [JRC monthly water history][water], [MERIT Hydro][hydro] |
| Predictor · d33–d34, d38–d39 | Soil organic carbon (5–15 cm), soil moisture (10–40 cm) and snow depth when present | [ISRIC SoilGrids][soil], [GLDAS Noah 2.1][gldas], [SMAP L4 (SPL4SMGP v8)][smap] |
| Predictor · d35–d37 | Landform class, topographic diversity and annual evapotranspiration | [ERGo SRTM landforms][srtm], [ERGo ALOS topographic diversity][alos], [MODIS evapotranspiration (MOD16A2GF)][et] |

[grassland]: https://developers.google.com/earth-engine/datasets/catalog/projects_global-pasture-watch_assets_ggc-30m_v1_nat-semi-grassland_p
[hm]: https://zenodo.org/records/14502573
[hii]: https://wcshumanfootprint.org/data-access
[landsat]: https://developers.google.com/earth-engine/datasets/catalog/LANDSAT_COMPOSITES_C02_T1_L2_8DAY_NDVI
[phenology]: https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD12Q2
[height]: https://developers.google.com/earth-engine/datasets/catalog/projects_global-pasture-watch_assets_gsvh-30m_v1_short-veg-height_m
[cover]: https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD44B
[lai]: https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD15A2H
[productivity]: https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD17A3HGF
[era5d]: https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_DAILY
[era5m]: https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_MONTHLY
[drought]: https://developers.google.com/earth-engine/datasets/catalog/GRIDMET_DROUGHT
[fire]: https://developers.google.com/earth-engine/datasets/catalog/NASA_VIIRS_002_VNP64A1
[water]: https://developers.google.com/earth-engine/datasets/catalog/JRC_GSW1_4_MonthlyHistory
[hydro]: https://developers.google.com/earth-engine/datasets/catalog/MERIT_Hydro_v1_0_1
[soil]: https://docs.isric.org/globaldata/soilgrids/access_on_gee.html
[gldas]: https://developers.google.com/earth-engine/datasets/catalog/NASA_GLDAS_V021_NOAH_G025_T3H
[smap]: https://developers.google.com/earth-engine/datasets/catalog/NASA_SMAP_SPL4SMGP_008
[srtm]: https://developers.google.com/earth-engine/datasets/catalog/CSP_ERGo_1_0_Global_SRTM_landforms
[alos]: https://developers.google.com/earth-engine/datasets/catalog/CSP_ERGo_1_0_Global_ALOS_topoDiversity
[et]: https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD16A2GF

---

## Run the analysis

Start with the Earth Engine workflow below, or use the Python library if you
already have aligned rasters. [Python library and inputs](#install-the-habitat-condition-library)

### Run the South Africa example

From the repository root, use Python 3.11 or newer. In the example TOML, set
`earth_engine.project` to a project registered for Earth Engine that your
account can use. The AOI is included. To restrict predictions to grassland,
supply `data/grassland_mask_2018.tif` with target pixels equal to 1. To score
the full eligible AOI, remove both `application_mask_path` and
`application_mask_label` from `[inference]`. Paths in the TOML are relative
to the configuration file. [Example configuration](config/south_africa_reference_condition_analysis.toml)

```powershell
python -m pip install -r requirements.txt
earthengine authenticate

$analysis = "config/south_africa_reference_condition_analysis.toml"
$sampleName = "south_africa_reference_condition_2018_spatial_sample"
python -m scripts.fetch_gee_raster_tiles $analysis
python -m scripts.build_spatial_sample $analysis
python -m scripts.fit_grassland_integrity_parameters $analysis "outputs/samples/$sampleName.parquet"
python -m scripts.apply_reference_condition_models $analysis "outputs/integrity_parameters/$sampleName"
```

Open the `*_reference_similarity.png` in `outputs/reference_condition_inference/`
under the analysis name. The CLI writes **departure percentile** $P_i$ to
`*_reference_departure_percentile.tif`. Its map displays $1-P_i$. The Python
runner writes that similarity value directly to `reference_similarity.tif`.

### Install the Habitat condition library

The callable runner requires Python 3.11 or newer. Install it from a checkout:

```shell
python -m pip install .
```

For a pinned application dependency, put this in its requirements file, replacing
`<full-commit-sha>` with the chosen Git commit:

```text
nhi-terrestrial-integrity-modeling @ git+https://github.com/springinnovate/nhi-terrestrial-integrity-modeling.git@<full-commit-sha>
```

```python
from nhi_terrestrial_integrity_modeling.prepared_runner import run_habitat_condition
from nhi_terrestrial_integrity_modeling.prepared_rasters import RasterBand
from nhi_terrestrial_integrity_modeling.habitat_training import IntegrityConfiguration
```

Pass `run_habitat_condition` named predictor and response bands on the same
EPSG:6933 grid, a binary reference band (1 marks reference sites), a polygonal
AOI in that CRS, the fitting settings and a new output directory. Include one
categorical predictor and identify it by name. An optional assessment mask
limits which pixels get predictions. The result includes paths to the
similarity, expected-response, raw-deviation, standardized-deviation and status
GeoTIFFs. [Parameters and return values](scripts/prepared_runner.py) · [Runnable examples](tests/test_prepared_runner.py)

The five output GeoTIFFs use one compression thread by default. When a run has two
CPUs available, pass `output_compression_threads=2` to compress its TIFF tiles
using two threads. This per-output option takes precedence over GDAL's global
thread setting for these writers. Budget simultaneous jobs separately.
The base installation contains the prepared-raster runner and its dependencies.
The CLI workflows below run from this checkout with
`python -m pip install -r requirements.txt`.

The packaging test also needs the build dependencies declared in
[pyproject.toml](pyproject.toml) installed in the test environment. Run the tests
with `python -m unittest discover -s tests`.

### Build the original Earth Engine image

Install the optional client with `python -m pip install ".[earth-engine]"`.
The scientific builder returns an Earth Engine image; the calling application
initializes Earth Engine and owns downloading, progress and caching.

```python
from importlib.resources import as_file, files
from nhi_terrestrial_integrity_modeling.analysis_config import load_raster_stack_configuration
from nhi_terrestrial_integrity_modeling.earth_engine_stack import build_earth_engine_stack

resource = files("nhi_terrestrial_integrity_modeling.config").joinpath(
    "south_africa_reference_condition_analysis.toml"
)
with as_file(resource) as path:
    stack = load_raster_stack_configuration(path, year=2018)
image = build_earth_engine_stack(stack)  # After the caller initializes Earth Engine.
```

This builds the original scientific stack independently of the example AOI,
project, cache and fitting settings. The caller chooses which bands to download
and supplies the reference sites for a prepared-raster run. Band `d01` contains
the reference mask defined for the grassland example.

<details>
<summary>Command reference for tile caching, spatial sampling, masks, model fitting and inference</summary>

### Cache Earth Engine raster tiles for an AOI

Fetch an analysis-defined raster stack directly from Earth Engine without retaining a
complete AOI-sized export. Authenticate the Earth Engine Python client once, then
pass the complete analysis definition:

```powershell
earthengine authenticate

python -m scripts.fetch_gee_raster_tiles `
  config\south_africa_reference_condition_analysis.toml
```

`config/south_africa_reference_condition_analysis.toml` defines the project's
`d01-d39` multiband stack. The calculations originated in
`gee_apps/nhi_raster_export_app.js`, while the TOML now selects and orders the stack
used by the Python pipeline. It covers the configured AOI with globally aligned 128
by 128 pixel tiles in the NSIDC EASE-Grid 2.0 Global equal-area projection
(`EPSG:6933`) at 500 m resolution. Each tile is a 64 km square. Earth Engine's
`computePixels` endpoint computes only missing tiles, and overlapping AOI requests
reuse the same cache files. The default complete stack is available for 2015 through
2019.

TOML is a configuration format similar in purpose to YAML, with explicit sections,
key-value pairs, and repeated `[[bands]]` tables. One analysis file controls its
identity and display name, local AOI, year, Earth Engine project and cache, cache grid,
reference thresholds, sampling design, model settings and selected responses,
inference settings, Earth Engine datasets, and ordered bands. Local paths are resolved
relative to the TOML. Each band declares a stable ID, Python computation key, output
suffix, display name, pipeline role (`reference`, `response`, or `predictor`), data
type, and source aliases. Python still implements calculations such as phenology and
growing-season aggregation; TOML selects and orders those implementations.

The TOML-defined AOI may be a GeoJSON, GeoPackage, Shapefile, or another
GDAL-readable vector dataset. It must contain exactly one polygonal layer with a
defined CRS; the loader transforms that layer to WGS84. This AOI is the only project
boundary used to select cache tiles. Edge tiles are stored in full so later
overlapping AOIs can reuse them. The `d01` reference criteria are evaluated without a
possible-grassland ecoregion boundary, and no project boundary masks the
ecological-response or environmental bands in `d02-d39`. Exact AOI clipping can be
applied when cached tiles are assembled without changing the shared cache contents.

Cached GeoTIFFs are stored by year and reference-threshold configuration under
`data/gee_raster_cache/tiles`. `data/gee_raster_cache/manifest.json` records the
grid, source datasets, data year, exact band schema, thresholds, tile bounds and
transform, pixel size, fetch timestamp, file size, SHA-256 checksum, and AOI request
history, configuration path, full analysis SHA-256, and raster-effective SHA-256. A
tile is entered into the manifest only after its temporary download has passed CRS,
alignment,
dimensions, band-name, and checksum validation.

Repeating a request validates and reuses existing files. Use `--refresh` to replace
every intersecting tile. Reference thresholds are changed in the analysis TOML; each
distinct configuration receives a separate cache namespace.
The namespace includes the stack version and raster-effective hash, so changing a
source, grid, role, label, year, threshold, or band order cannot silently reuse older
tiles. Sampling, model, and inference changes update the full analysis hash without
redownloading identical source pixels.
The command reports AOI area, requested tiles, cache hits, downloads, transferred
bytes, failures, and manifest location. A cache-validation progress bar first checks
every intersecting grid. A second tqdm bar then reports processed, cached,
downloaded, and failed grid counts while Earth Engine requests run.

Each synchronous Earth Engine request uses the timeout and retry count in the
`[earth_engine]` TOML section. If all configured attempts fail, the command stops
immediately instead of trying every remaining tile during an outage. Every tile
validated before the error remains in the manifest and is reused when the same
analysis is run again. `computePixels` requests are interactive calls rather than
persistent Earth Engine batch tasks, so an in-flight request cannot be recovered
after the process restarts.

### Build a spatial sample from cached tiles

After fetching the analysis, build its model-ready sample directly from the validated
Earth Engine tile cache:

```powershell
python -m scripts.build_spatial_sample `
  config\south_africa_reference_condition_analysis.toml
```

The TOML is the only scientific input. It identifies the AOI, cache directory,
raster-effective stack, globally anchored grid, ordered band schema, reference band,
sampling-block size, per-class cap, and random seed. The sampler recomputes the AOI's
required tile addresses, verifies each manifest entry, checksum, grid, transform, and
band description, and stops with a fetch/resume command if the cache is incomplete.
An unrelated one-band mask therefore cannot be mistaken for the multiband stack.

Tiles are read one at a time. Edge tiles are clipped to pixel centers inside the
configured AOI, and no AOI-sized value or validity cube is allocated. A first pass
counts source populations and assigns every eligible pixel a deterministic seeded
priority. The lowest priorities are retained for each global sampling-block and
reference-class combination. This merge is global, so a 25 km sampling block crossing
one or more 64 km cache-tile boundaries still receives only one configured per-class
cap. A second pass rereads only tiles containing retained candidates and extracts
their raster values.

The sample uses the band assigned the TOML `reference` role as a binary class, with
`1` representing a reference site and every other eligible pixel representing
background. The table records globally stable grid coordinates, cache-tile and block
IDs, longitude, latitude, pixel area, sampling probabilities, sampling weights, area
weights, and every non-reference raster band. Missing values remain missing. The
compressed Parquet schema embeds the analysis hashes, stack identifier, cache
manifest, tile-set fingerprint, and sampling settings.

By default, the command writes
`outputs/samples/<analysis-name>_spatial_sample.parquet` and a 300 DPI AOI locator map
to `outputs/figures/<analysis-name>_world_location.png`. Output destinations remain
operational options:

```powershell
python -m scripts.build_spatial_sample `
  config\south_africa_reference_condition_analysis.toml `
  --sample-output outputs\samples\south_africa.parquet `
  --location-figure outputs\figures\south_africa.png
```

Validation, scanning, selected-pixel extraction, Parquet writing, and figure creation
have separate tqdm stages. Reports include cache size, the largest source-tile memory
allocation, AOI and band coverage, retained class counts, represented area, block
occupancy, weight reconstruction, missingness, and verified Parquet metadata. Use
`--no-band-report`, `--no-location-figure`, or `--no-progress` to suppress optional
output.

### Convert a numeric raster to a binary mask

Convert one byte, integer, or floating-point raster band into a single-band 0/1
GeoTIFF with the same width, height, CRS, transform, and pixel alignment as the
source:

```powershell
python scripts/utils/raster_to_binary_mask.py `
  data\continuous_value.tif `
  outputs\masks\value_at_least_80.tif `
  ">=80"
```

The comparison is required and must use one of `>`, `<`, `>=`, `<=`, or `==`
followed by a number. Signed values, decimals, and scientific notation are accepted,
for example `">-2.5"`, `"<=0.25"`, and `">=1e-3"`. Quote the expression so the
shell does not interpret `<` or `>` as redirection. Equality is exact, including for
floating-point inputs.

The output uses `uint8` values with one-bit storage, 512-pixel tiles, ZSTD
compression, and BigTIFF when needed. Source nodata, masked, NaN, and infinite pixels
become valid output zeros, so every output pixel is strictly `0` or `1`. Processing is
windowed and does not load the complete raster into memory.

Add `--cog` to copy the completed mask through GDAL's Cloud Optimized GeoTIFF driver
after classification finishes, also using ZSTD compression and nearest-neighbor mask
overviews:

```powershell
python scripts/utils/raster_to_binary_mask.py `
  data\nat_semi_grassland_p_2018.tif `
  outputs\masks\nat_semi_grassland_p_2018_80.tif `
  ">=80" `
  --cog
```

COG creation uses a temporary tiled GeoTIFF in the output directory, so that volume
must have room for the intermediate and final compressed files during conversion.
The `Creating COG` stage reports GDAL's completion percentage when its Python bindings
are installed. The portable Rasterio fallback reports bytes written instead. Use
`--band` for a band other than one, `--window-size-pixels` to tune memory and I/O,
`--overwrite` to replace an existing output only after validation succeeds, and
`--no-progress` to suppress both progress stages.

### Fit ecological-response reference conditions

Fit separate additive models for bands assigned the TOML `response` role. The workflow
trains only on supplied reference rows. Each model estimates the response expected at
a reference site using bands assigned the `predictor` role. HMI and HII are not fitted
predictors.

```powershell
python -m scripts.fit_grassland_integrity_parameters `
  config\south_africa_reference_condition_analysis.toml `
  outputs\samples\south_africa_reference_condition_2018_spatial_sample.parquet
```

The model-run metadata and each serialized model record the analysis identity, year,
stack name and version, and configuration hash.

The default run screens all configured response bands, using the earliest available
year when a sample contains repeated years. Bands with no reference observations, too
little represented-area coverage, no reference-site variation, or inadequate
spatial-fold support are listed with a reason and skipped. Set `model.responses` to
response-band aliases such as `["d02", "d03", "d11"]` to fit a smaller candidate
set; an empty list selects every configured response.

Each continuous response receives its own regularized additive ridge regression.
Configured continuous predictors enter as independent cubic splines, the configured
categorical predictor enters as one-hot categories, and no interactions are included.
The validation design combines each 4 by 4 group of 25 km sampling blocks into a 100
km validation block. Whole validation blocks are assigned to one of five folds. Each
model is trained on reference rows outside one grouped block fold, then predicts
expected reference condition for every usable row inside that fold.

Predictors covering less than 80% of represented sample area are removed. Rows missing
more than 20% of retained predictors are flagged and excluded from fitting. For every
held-out fold, continuous missing values are replaced with area-weighted training
medians and missing landforms with the area-weighted training mode. These values are
learned from training rows only.

Outputs under `outputs/integrity_parameters/<sample stem>` include:

- A ZSTD Parquet table with out-of-fold expected responses, signed
  observed-minus-expected deviations, and standardized deviations. Standardization
  divides by the held-out reference RMSE for that response.
- Response coverage, fold metrics, response-level metrics, predictor coverage, and an
  area-weighted deviation-correlation table.
- One portable Joblib model bundle per fitted response.
- A standalone Markdown model-selection report and publication-resolution figures for
  spatial folds, held-out fit, observed versus expected values, reference residuals,
  response redundancy, and final-model partial responses.

Area-weighted held-out R2 measures how much spatially held-out reference variation the
environmental model explains. Rank correlation measures whether observed and expected
responses have similar ordering. Fold ranges expose geographic instability. These
diagnostics help choose response parameters; they do not turn a response into an
integrity score by themselves.

A positive standardized deviation means observed is above expected, not necessarily
that ecological integrity is higher. Bare ground, vegetation cover, phenology, and
productivity need explicit ecological direction and weighting before combination. The
sampled zero class is background rather than a verified current-grassland mask, so use
a defensible current-grassland layer before interpreting deviations as present-day
grassland condition. Use `--no-partial-response-figures` for a faster screening run and
`--help` for output and progress controls. Model tuning, response selection, and the
display name live only in the analysis TOML rather than being repeated as CLI options.

Shared reference-condition preparation lives in
`scripts/reference_condition_utils.py`. It is an imported library module rather than a
runnable command. The cache-backed sampler and response-model script use it for
consistent analysis naming, equal-area spatial configuration, predictor screening, fold
assignment, training-only imputation, weighted quantiles, and spatial-fold figures.

### Apply reference-condition models to cached rasters

Apply every final ecological-response model from one completed model run to its
analysis AOI using the validated Earth Engine tiles selected by the TOML:

```text
python -m scripts.apply_reference_condition_models config\south_africa_reference_condition_analysis.toml outputs\integrity_parameters\south_africa_reference_condition_2018_spatial_sample
```

The command validates the configured cache manifest, processes each source tile in
fixed windows, and writes directly into stitched GeoTIFFs without loading the AOI or
outputs into memory. The output grid is the smallest cache-aligned rectangle around
the AOI; pixels outside the exact AOI are nodata. A fingerprinted checkpoint records
a tile only after all five raster products are written, so rerunning after an
interruption skips compatible completed tiles. Changing raster-effective TOML values,
covariance shrinkage, the AOI or mask, source-tile bytes, models, or reference
calibration invalidates that checkpoint. Operational changes to
`inference.worker_count` or `inference.window_size_pixels` retain compatible completed
tiles because they do not change pixel values.

When `inference.worker_count` is greater than one, tile calculations use a bounded
process pool. Each worker process loads the reusable model context once, reads source
and application-mask data, and calculates model outputs independently. The parent
serializes the context once to a temporary Joblib artifact, and workers memory-map
that shared artifact instead of receiving a separate serialized model copy during
Windows process startup. Workers synchronize after loading so the first initialized
process cannot drain queued tiles while the rest are still starting. Numerical
libraries are limited to one internal thread per worker so tile-level parallelism does
not oversubscribe the CPU. A worker count of one calculates in the parent process and
avoids process-startup overhead.
The scheduler assigns a replacement tile as soon as a worker result arrives, before
the parent writes that result, so serialized output cannot leave the corresponding
worker idle. Stitched GeoTIFF writes and checkpoint updates stay in the parent process
for file safety. Completed results are flushed and checkpointed in fixed batches of
four tiles, independently of the active worker count. This amortizes reopening the
five rasters while preventing a larger worker pool from also creating a larger parent
write buffer. Each worker still needs private memory for its active model calculation,
so choose `worker_count` according to available system commit as well as CPU cores.
On Windows, committed memory can be nearly exhausted while Task Manager still shows
substantial available physical RAM. If a worker allocation fails, inference preserves
completed checkpoints and retries the remaining tiles with half as many workers. The
stitched outputs use tiled GeoTIFF storage with blocks aligned to the cache-tile size,
up to 256 by 256 pixels.

For each fitted response the command writes the final model's expected reference
value, observed-minus-expected deviation, and standardized deviation. Standardized
deviation divides by the pooled out-of-fold reference RMSE stored with that response
model. It also converts each complete standardized-departure vector into a
covariance-aware Mahalanobis distance and an area-weighted reference percentile. No
models are retrained during inference.

Outputs under `outputs/reference_condition_inference/<analysis_name>` include:

- `<analysis_name>_expected_reference.tif`
- `<analysis_name>_observed_minus_expected.tif`
- `<analysis_name>_standardized_deviation.tif`
- `<analysis_name>_reference_departure_percentile.tif`
- `<analysis_name>_inference_status.tif`
- `<analysis_name>_mean_absolute_standardized_deviation.png`
- `<analysis_name>_reference_similarity.png`
- `<analysis_name>_inference_report.md`
- `<analysis_name>_inference_metadata.json`
- `<analysis_name>_inference_checkpoint.json`

The expected, raw-deviation, and standardized-deviation GeoTIFFs contain one aligned
band per fitted response. The percentile GeoTIFF contains one aligned band. The
status GeoTIFF contains an inference-status band and a missing-predictor-count band.
Outside-AOI pixels are nodata. Within the AOI, status 0 is outside the inference
target, status 1 exceeds the training missingness threshold, and status 2 received
model predictions. Pixels within the threshold use the final reference-training
imputation values stored in each model.

The mean-absolute-deviation PNG provides a response-count-independent diagnostic.
For each source pixel with every modeled response defined, it calculates
`mean(abs(z_j))` across responses. It then reduces the result to at most 700 display
cells along the longest raster dimension by taking the mean among non-reference
pixels in each display cell. A fixed linear scale keeps values through about 1 in
green shades, transitions through amber between 1 and 2, and maps values of 2 or
more to red. A value of 1 means the average absolute difference is about the size
normally observed between predictions and reference sites. The figure title and
subtitle describe this as the difference between observed vegetation and modeled
reference condition rather than as an ecological-integrity score.

The reference-departure percentile uses only complete reference rows from
`ecological_response_predictions.parquet`. It calculates their area-weighted mean
standardized-departure vector and covariance matrix from out-of-fold predictions,
then shrinks the configured fraction of covariance toward its diagonal before
inversion. The shrinkage retains each response's variance while reducing instability
from strongly correlated responses such as NPP and GPP. Change
`inference.covariance_shrinkage` in the analysis TOML to change the fraction.

For every complete non-reference raster pixel, the script calculates a Mahalanobis
distance from the reference center and writes `P_i`: the represented-area fraction of
complete reference rows with an equal or smaller distance. Thus, `P_i=0.95` means the
pixel is farther from the reference center than 95% of represented calibration area.
The aligned single-band GeoTIFF uses the fixed 0 to 1 `P_i` scale. Reference pixels
and pixels missing any fitted response are nodata. The primary PNG maps reference
similarity `S_i = 1 - P_i`, so larger values identify pixels whose combined response
departures more closely resemble reference observations. Five fixed classes separate
the central 50% of represented reference departures from the 50th-90th, 90th-95th,
95th-99th, and beyond-99th percentile ranges. The figure defines `S_i` directly as
the represented reference-site area with a larger combined observed-versus-expected
vegetation difference than the mapped pixel; the report retains the `P_i` derivation.
The figure footer also identifies the five machine-readable GeoTIFF outputs by their
complete filenames and roles in the inference workflow.

Both PNGs show reference calibration pixels in pale blue and exclude them from the
colored assessment surface. Pale gray identifies pixels outside the configured
inference target, dark gray identifies target pixels with insufficient predictors,
and pale lavender identifies pixels where one or more observed biotic measurements
are unavailable. The report records complete-reference coverage, covariance
conditioning, reference distance quantiles, raster coverage, and upper-percentile
frequencies.

`P_i` is a multivariate reference-condition departure percentile, not proof of
degradation or an ecological integrity score. Keep the individual standardized
response rasters to identify the variables and directions responsible for a large
departure.

`analysis.aoi_path` and `inference.application_mask_path` have separate purposes.
The vector AOI determines which Earth Engine data are fetched. The application mask
determines which pixels in the cached raster stack receive predictions, so it
belongs to the inference section even though the complete TOML defines one analysis.
Changing the mask does not redefine reference sites or require refetching or
refitting.

Set `inference.application_mask_path` to a raster whose defined first-band pixels
equal to `1` identify the inference target. The mask may have a different CRS,
resolution, transform, or global extent; it is aligned to each raster window with
nearest-neighbor resampling without loading the complete mask into memory. Zeros,
other values, nodata, and pixels outside the mask extent are excluded. Set the
required `inference.application_mask_label` to a concise description such as
`"2018 grassland extent"`; figures use it to label excluded pixels without exposing
the implementation-oriented phrase "application mask":

```text
python -m scripts.apply_reference_condition_models config\south_africa_reference_condition_analysis.toml outputs\integrity_parameters\south_africa_reference_condition_2018_spatial_sample
```

Without `inference.application_mask_path`, the script infers across the usable
AOI predictor footprint and marks the report accordingly. Unmasked outputs are
diagnostic reference-condition deviations, not grassland integrity maps. Positive
standardized deviation means observed is above expected. The percentile combines
multivariate departure without assigning ecological direction, so integrity
interpretation remains a separate modeling decision.

</details>
