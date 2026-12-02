# NHI Terrestrial Integrity Modeling

This model identifies where ecological conditions across a region are consistent with those observed at reference sites within the same region, accounting for differences in the local environment. Ecological conditions can be characterized by any number of measurable variables. For example, we might consider how leaf area index (LAI) and vegetation greenness vary with rainfall, temperature, and landform.

We first build models that describe the relationships between these ecological response variables and environmental predictors using data from reference sites. To characterize how well these models predict ecological conditions within reference sites, we divide the reference areas into spatial blocks and iteratively hold out groups of blocks from model fitting. For each held-out pixel, we use its local environmental conditions, including landform when selected, to predict each response variable. We then subtract the predicted value from the observed value to calculate a residual. Repeating this process across all groups of blocks gives us a distribution of residuals that characterizes the magnitude and covariance of prediction errors within reference sites. We then use Mahalanobis distance to evaluate how closely the residuals at any new pixel resemble those observed within the reference sites. Mahalanobis distance helps us account for both the typical magnitude of residuals for each response variable and how residuals across different variables tend to vary together.

For example, suppose that within reference sites, pixels with higher-than-predicted leaf area also tend to have higher-than-predicted vegetation greenness. Now consider two new pixels with the same amount of higher-than-predicted leaf area. One is greener than predicted, while the other is less green than predicted by an equivalent amount. Although the magnitude of their residuals is identical, the second pixel has a larger Mahalanobis distance (assuming reference residuals are centered around zero) because its combination of residuals is less characteristic of the ecological conditions observed within reference sites.

The resulting distance therefore reflects not simply how much ecological conditions deviate from expectations, but how unusual those deviations are relative to the patterns of ecological variability observed within reference sites. It is then not unreasonable to say areas with the lower deviation of ecological conditions from expected appear "similar" to those in the base reference areas.

### Reading the three map outputs

| Output | What it tells you |
| --- | --- |
| **Reference similarity score** | How closely observed vegetation matches the model’s expectation for the pixel’s conditions. Scores range from 0 to 1. Higher means a closer match. |
| **Predictor distance to nearest reference (in standard deviations)** | Distance to the reference pixel with the closest predictor values. Each varying predictor is scaled by its reference standard deviation. Zero means an exact match. |
| **Predictor distance within 95th-percentile cutoff?** | Whether the pixel has a reference match within the cutoff derived from held-out reference distances. The flag is **Yes**, **No**, or **Unknown** and is reported independently of the similarity score. |

### Example of mapping ecological similarity in Sabah, Malaysian Borneo

In this example we arbitrarily choose some protected areas as our reference sites in Sabah. In practice these sites should be chosen based on well known classifications and expert opinion. [Map ecosystem similarity to reference conditions in EOLabs](https://resilience.wwfus.science/) · [Run the model directly](#run-the-model-directly)

![Map of Sabah. Dark outlines enclose the pale yellow reference sites, including Maliau Basin. An orange line bounds the study area. A and B mark two scored pixels outside the reference sites.](docs/images/sabah-annotated-map.jpg)

The pale yellow polygons with dark outlines are the reference sites. The outer
orange outline marks the area of interest. Outside the reference sites,
scores rise from purple through green to bright yellow. A higher score means
the pixel's prediction errors are more typical of those at the reference sites.

The map labels two 500 m pixels, A and B. The similarity score is the
fraction of the area represented by held-out reference pixels with a larger
Mahalanobis distance than the labeled pixel.

| Area | What the score means | Similarity score |
| --- | --- | ---: |
| <img src="docs/images/sabah-pixel-a.png" width="132" alt="Close-up around A, beside a pale yellow reference polygon. The circle marks the scored pixel."><br>A · Southern Sabah | About 75% of the represented reference area had a larger distance than A. | 0.749 |
| <img src="docs/images/sabah-pixel-b.png" width="132" alt="Close-up around B, with the sampled pixel circled in a mostly purple area."><br>B · Western Sabah | Only 0.34% of the represented reference area had a larger distance than B. | 0.0034 |

<details>
<summary>Sabah reference sites and EOLabs setup</summary>

![EOLabs setup on satellite imagery. The orange outline is the Sabah area of interest and the pale yellow, dark-edged polygons are the protected areas selected as reference sites.](docs/images/sabah-reference-sites.jpg)

The reference boundaries come from the September 2026 edition of the
protected-area layer in EOLabs (`Terrestrial_PA_Ia.gpkg`), filtered to
Malaysia. Reference pixels had to fall inside both a selected polygon and
the Sabah boundary. The map and close-ups use the CARTO basemap with
© OpenStreetMap contributors. [Protected Planet data](https://www.protectedplanet.net/en/data/wdpca) · [EOLabs result with its score histogram](docs/images/sabah-reference-similarity.jpg)

</details>

### How the model measures similarity

We fit a separate model for each ecological response using data from the
reference sites. The default ridge model is additive, with a cubic spline for each
continuous predictor. When landform is included, the spline functions are
shared across classes and each class has its own offset.

```math
\hat{y}_{ij} = \hat{b}_j +
\boldsymbol{\phi}_j(\mathbf{x}_i,c_i)^\top
\hat{\boldsymbol{\beta}}_j
```

where $\hat{y}_{ij}$ is the predicted value of response $j$ at pixel $i$,
$\mathbf{x}_i$ is the vector of continuous predictors, and $c_i$ is the
landform class. The feature vector $\boldsymbol{\phi}_j$ contains the
spline basis terms and any selected landform indicators, with fitted coefficients
$\hat{\boldsymbol{\beta}}_j$ and intercept $\hat{b}_j$.

To fit the ridge model, we choose the intercept and coefficients that minimize the
area-weighted sum of squared prediction errors at the reference pixels plus
a ridge penalty on the coefficients.

```math
(\hat b_j,\hat{\boldsymbol{\beta}}_j)
= \underset{b,\,\boldsymbol{\beta}}{\arg\min}
\left\{
\sum_{r\in R_j} w_r
\left[y_{rj}-b-
\boldsymbol{\phi}_j(\mathbf{x}_r,c_r)^\top
\boldsymbol{\beta}\right]^2
+\lambda\lVert\boldsymbol{\beta}\rVert_2^2
\right\}
```

where $R_j$ is the set of usable reference pixels for response $j$,
$y_{rj}$ is the observed response, $a_r$ is the area represented by
pixel $r$, $w_r$ is the corresponding area weight normalized to have
a mean of one within each fit, and $\lambda$ controls the strength
of regularization.

To characterize predictive performance while accounting for spatial
dependence, we group reference pixels into spatial blocks and assign
entire blocks to cross-validation folds. For each fold, models are
fitted on the remaining folds and used to predict responses in the
held-out blocks.

For each response, we calculate the cross-validated residuals and their
area-weighted root mean squared error (RMSE):

```math
e_{rj}^{\mathrm{cv}} = y_{rj} - \hat{y}_{rj}^{\mathrm{cv}}
```

```math
s_j = \sqrt{
\frac{\sum_{r\in R_j}a_r(e_{rj}^{\mathrm{cv}})^2}
{\sum_{r\in R_j}a_r}
}
```

where $\hat{y}_{rj}^{\mathrm{cv}}$ is the prediction obtained from the
model fitted without the fold containing pixel $r$.

Each response model is then refitted using all its usable reference pixels
and applied to each eligible pixel across the region. Residuals are
standardized using the cross-validated RMSE for each response:

```math
z_{ij} = \frac{y_{ij}-\hat{y}_{ij}}{s_j}
```

For $m$ ecological responses, the standardized residual vector at
pixel $i$ is:

```math
\mathbf{z}_i = (z_{i1},\ldots,z_{im})^\top
```

This standardization expresses residuals in units of typical prediction
error at reference sites, providing a common scale for interpreting
residuals across responses.

We calculate the mean and covariance of standardized cross-validated
residuals to characterize their variability within reference sites,
including which responses tend to be overpredicted or underpredicted
together.

Let $R$ be the set of reference pixels with cross-validated residuals
for all $m$ responses, and let $`\mathbf{z}_r^{\mathrm{cv}}`$ be the
corresponding standardized residual vector, with elements
$`e_{rj}^{\mathrm{cv}}/s_j`$.

The normalized area weights, weighted mean, and weighted covariance are:

```math
\begin{aligned}
q_r &= \frac{a_r}{\sum_{t\in R}a_t} \\[6pt]
\boldsymbol{\mu} &= \sum_{r\in R}q_r\mathbf{z}_r^{\mathrm{cv}} \\[6pt]
C &= \sum_{r\in R}q_r
(\mathbf{z}_r^{\mathrm{cv}}-\boldsymbol{\mu})
(\mathbf{z}_r^{\mathrm{cv}}-\boldsymbol{\mu})^\top
\end{aligned}
```

To improve the numerical stability of the covariance inverse, we
apply shrinkage toward a diagonal covariance matrix:

```math
C_\rho = (1-\rho)C +
\rho\,\mathrm{diag}(C_{11},\ldots,C_{mm})
```

The shrinkage parameter $\rho$ reduces the influence of estimated
covariances while preserving individual response variances.

We calculate the Mahalanobis distance between the standardized residual
vector at each pixel and the mean of the reference residual distribution:

```math
D_i = \sqrt{
(\mathbf{z}_i-\boldsymbol{\mu})^\top
C_\rho^{-1}
(\mathbf{z}_i-\boldsymbol{\mu})
}
```

This distance accounts for both the magnitude of residuals and the
extent to which their combination is characteristic of reference sites.

Although residuals are standardized by their cross-validated RMSE,
this standardization does not affect the resulting Mahalanobis distance
for a fixed $\rho$. Mahalanobis distance is invariant to rescaling
individual responses when the covariance matrix and its diagonal
shrinkage target are rescaled accordingly. The covariance matrix
itself accounts for differences in the magnitude and units of
residuals across responses.

#### Measure relative ecological similarity

To express distance as a relative measure of ecological similarity,
we compare each pixel's distance with the empirical distribution of
cross-validated reference distances:

```math
P_i = \sum_{r\in R}q_r\,\mathbf{1}
\left[D_r^{\mathrm{cv}}\leq D_i\right]
```

```math
S_i = 1-P_i
```

where $D_r^{\mathrm{cv}}$ is calculated using the standardized
cross-validated residual vector at reference pixel $r$.

The resulting similarity score $S_i$ represents the proportion of
reference area with a greater Mahalanobis distance than pixel $i$.
Higher values indicate that the combination of residuals at a pixel
is more typical of those observed at reference sites, given its
local environmental conditions.

It's worth noting that similarity is a relative measure of ecological conditions rather than
an absolute measure of ecosystem integrity. By construction,
approximately half of the represented reference area will itself have
cross-validated similarity scores below 0.5, assuming negligible ties
and sufficiently small individual area weights.

A similarity score of 0.3, for example, means that 30% of the reference
area exhibits a more unusual combination of residuals than the pixel
being evaluated. It does not mean that the pixel retains 30% of its
expected ecological condition.

Low similarity indicates that ecological conditions are atypical
relative to the reference sites, but does not necessarily indicate
ecological degradation. Differences may also reflect natural
variability not adequately represented by the reference sites or
environmental predictors. The ecological interpretation of similarity
therefore depends on the selection of reference sites, response
variables, and environmental predictors.

The model scores pixels outside the reference sites that have sufficient
predictor coverage and observations for every fitted response. To interpret
a low score, the signed error for each response tells you which observations
were above or below expectation. Identifying the ecological cause requires
local evidence. [Model fitting and validation](scripts/habitat_training.py) · [Distance and raster prediction](scripts/habitat_condition.py)

### How predictor distance and its cutoff are calculated

The two predictor outputs show how closely the reference sites represent
a pixel's combination of environmental conditions. A site
can have well-represented climate and soils while its vegetation differs from
what the model expects there. These two outputs adapt Meyer and Pebesma’s
area-of-applicability method, which measures distance to the nearest training
observation in predictor space and uses cross-validation to set a cutoff.
The authors weight predictors by model importance and set their cutoff at the
largest cross-validated distance after removing outliers.
[Meyer & Pebesma (2021), *Predicting into unknown space? Estimating the area of applicability of spatial prediction models*](https://besjournals.onlinelibrary.wiley.com/doi/10.1111/2041-210X.13650)

The model uses the reference sample behind the combined similarity score,
keeping measured values for every retained predictor. It finds the nearest
reference environment within the same landform when a landform was selected.
Distance is the root mean square difference across varying continuous
predictors, each divided by its represented-area-weighted reference standard
deviation. To calibrate the map, every held-out reference pixel is compared
with reference pixels in the other spatial folds, using their scales. The
cutoff is the area-weighted 95th percentile of the finite held-out distances.
The full reference sample supplies the lookup for mapping.

`environmental_applicability.tif` has two Float32 bands, accessible from the
Python runner as `result.environmental_applicability`. The CLI prefixes this
filename with the analysis name.

| Band | Values |
| --- | --- |
| 2 · Predictor distance to nearest reference (in standard deviations) | Zero is an exact match. Larger distances mean greater differences in the retained predictors. NoData means a distance could not be measured. |
| 1 · Predictor distance within 95th-percentile cutoff? | **1 = Yes** at or below the cutoff, **0 = No** above it, **2 = Unknown** for missing inputs. An unseen landform or a change in a predictor that was constant during training gives **No**. The raster tag `distance_cutoff_95` records the fitted cutoff. |

Both bands use −9999 for NoData outside the assessment and on reference
pixels. Both predictor outputs need only the retained predictors at the assessment
pixel. If no held-out distance could be measured, comparable pixels retain their
measured distance and receive an **Unknown** flag. Older compact fits without
predictor distance calibration also produce **Unknown** when reapplied.

The 95th percentile describes environmental coverage. For evidence about
accuracy, the calibration also reports area-weighted mean absolute prediction
error for each vegetation response, in its original units, by quarter of
held-out distance. See `result.fitted.environmental_applicability.validation`
or the `environmental_applicability.validation` entry in the CLI inference
metadata. The CLI similarity PNG hatches cells where a majority of scored
source pixels have a **No** cutoff flag.

### Google Earth Engine datasets

The supplied Earth Engine configuration defines 20 candidate environmental
predictors and 18 candidate responses that describe vegetation. Coverage varies
by region. For example, gridMET drought covers the contiguous United States.
[Dataset IDs and variable definitions](config/south_africa_reference_condition_analysis.toml) · [Earth Engine calculations](scripts/earth_engine_stack.py)

| Model role | Measurement | Earth Engine dataset or provider |
| --- | --- | --- |
| Predictor | Temperature, precipitation, growing-season climate, rainfall variability and drought | [ERA5 daily][era5d], [ERA5 monthly][era5m], [MODIS growing-season dates][phenology], [gridMET drought][drought] |
| Predictor | Burned months, variation in surface water and distance to streams | [VIIRS burned area (VNP64A1)][fire], [JRC monthly water history][water], [MERIT Hydro][hydro] |
| Predictor | Soil organic carbon (5–15 cm), soil moisture (10–40 cm) and snow depth when present | [ISRIC SoilGrids][soil], [GLDAS Noah 2.1][gldas], [SMAP L4 (SPL4SMGP v8)][smap] |
| Predictor | Landform class (categorical), topographic diversity (continuous) and annual evapotranspiration | [ERGo SRTM landforms][srtm], [ERGo ALOS topographic diversity][alos], [MODIS evapotranspiration (MOD16A2GF)][et] |
| Response | Median and 95th-percentile vegetation greenness (NDVI) | [Landsat 8-day NDVI][landsat] |
| Response | Green-up timing, length and number of growing seasons | [MODIS land cover dynamics (MCD12Q2)][phenology] |
| Response | Short vegetation height, tree cover, non-tree vegetation cover and bare ground | [Global Pasture Watch short vegetation height][height], [MODIS vegetation continuous fields (MOD44B)][cover] |
| Response | Leaf area, fraction of photosynthetically active radiation absorbed by vegetation, and net and gross primary productivity | [MODIS LAI/FPAR (MOD15A2H)][lai], [MODIS annual productivity (MOD17A3HGF)][productivity] |
| Reference site selection | Persistent grassland with low human pressure, used to select reference sites in the South Africa example | [Global Pasture Watch grassland probability][grassland], [Global Human Modification 2022][hm], [WCS Human Footprint (HII)][hii] |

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

## Run the model directly

EOLabs has this workflow built in for predefined regions, including the Sabah
example above. For your own area of interest, you can run the model from the
command line with the scripts included in this repository. The South Africa
example below prepares the Earth Engine data and selects grassland reference
sites. If you already have aligned predictor, response and reference rasters,
you can pass them to the Python library.
[Python library and inputs](#install-the-habitat-condition-library)

### Run the South Africa example

Run the commands below from the repository root with Python 3.11 or newer. In
the example TOML, set `earth_engine.project` to a registered Earth Engine
project you can use. The South Africa boundary is included. For another
grassland region, copy the configuration and change `analysis.aoi_path`.

To restrict predictions to grassland, supply `data/grassland_mask_2018.tif`
with target pixels equal to 1. To score the full eligible AOI, remove both
`application_mask_path` and `application_mask_label` from `[inference]`. Paths
in the TOML are relative to the configuration file. [Example configuration](config/south_africa_reference_condition_analysis.toml)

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

Open `*_reference_similarity.png` in the analysis subfolder of
`outputs/reference_condition_inference/`. The command-line workflow writes
the departure percentile to `*_reference_departure_percentile.tif` and maps
its complement, reference similarity. The Python runner writes the similarity
directly to `reference_similarity.tif`.

### Install the Habitat condition library

Install the runner from a checkout with Python 3.11 or newer.

```shell
python -m pip install .
```

To pin the dependency, use the following entry in your application's requirements
file, replacing `<full-commit-sha>` with the chosen Git commit.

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
AOI in that CRS, the fitting settings and a new output directory. If a predictor
is categorical, pass its name as `categorical_predictor_name`. Omit that argument
for continuous-only models. An optional assessment mask
limits which pixels get predictions. The result includes paths to the
similarity score, predictor distance and cutoff flag, expected-response, raw-deviation, standardized-deviation and status
GeoTIFFs. [Parameters and return values](scripts/prepared_runner.py) · [Runnable examples](tests/test_prepared_runner.py)

Pass `allow_local_validation=True` when the reference sites may support fewer than the configured number of regional holdouts. For separated sites the runner tries fewer groups of whole regional blocks. It can also hold out smaller square patches within the reference area. The fitted block summary records the groups used. For smaller patches, `result.fitted.prepared_data.local_validation_block_pixels` gives the width in raster cells. These checks measure predictive accuracy within the sampled sites.

Each of the six output GeoTIFFs uses one compression thread by default. Set
`output_compression_threads=2` to use two threads per output when two CPUs are
available. This setting overrides GDAL's global thread count for these files.
Allow for the total CPU demand when running simultaneous jobs.

Prediction windows run serially by default. For a job allocated two CPUs, set
`prediction_workers=2` on `run_habitat_condition` or `apply_habitat_condition`
and limit BLAS to one thread. The caller reads and writes rasters in window
order while up to two numerical predictions run concurrently. The [window
benchmark](benchmarks/prediction_windows.py) compares full runs and isolated
prediction on a 760 × 760 grid of 500 m pixels, with 20 predictors and 18
responses or five predictors and two responses. Each trial reopens all five
rasters to verify their pixels and masks. Two workers trade additional memory
and first-window latency for lower total prediction time on these stacks.

When only the assessment mask changes, use the fit from a completed run to
produce all six maps for the new mask. The calibration holds the learned
predictor transformations, response regressions, held-out error scales,
reference distribution and missingness cutoff.

```python
from nhi_terrestrial_integrity_modeling.prepared_runner import (
    CalibratedHabitatFit, apply_habitat_condition,
)

calibration = CalibratedHabitatFit.from_fitted(run.fitted)
maps = apply_habitat_condition(
    calibration, predictor_bands, response_bands, reference_mask, aoi,
    new_output_directory, assessment_mask=new_mask, window_size_pixels=256,
)
```

Pass the original band selections in the same order, including screened-out
bands. The caller matches the input revisions, reference sites, AOI, grid,
sampling settings and scientific revision to the fit. It also owns retention
and access to the calibration.

The packaging test also needs the build dependencies declared in
[pyproject.toml](pyproject.toml) installed in the test environment. Run the tests
with `python -m unittest discover -s tests`.

### Build the original Earth Engine image

Install the optional client with `python -m pip install ".[earth-engine]"`.
The builder returns an Earth Engine image. The calling application initializes
Earth Engine and handles downloads and caching.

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

On the 500 m grid, stack version 4 uses bilinear interpolation for ERA5 climate,
gridMET drought, GLDAS soil moisture and snow depth, and SMAP snow depth.
Annual statistics are computed on each source grid before interpolation. For
growing-season climate, the stack interpolates daily ERA5 values before applying
each pixel's MODIS season dates. Landform classes and binary masks use nearest
neighbor. If you maintain a copy of the version 3 TOML, increment `stack.version`
before fetching tiles so the cache uses a new directory for the updated values.

To choose interpolation per dataset, add an `[interpolation]` table to the TOML.
Use `nearest`, `bilinear`, or `bicubic` for each continuous source you want to
override. For example, these settings change daily ERA5 predictors and Landsat
NDVI responses independently.

```toml
[interpolation]
era5_daily = "nearest"
landsat_ndvi = "bicubic"
```

The Python API accepts the same aliases with
`load_raster_stack_configuration(path, year=2018, interpolation={"era5_daily": "nearest"})`.
Programmatic choices override the TOML. Explicit defaults reuse the default v4
cache. Other choices get their own cache, so prepare tiles for the chosen methods.
MODIS phenology interpolation applies to season length and timing responses.
Season-date masks, counts, landform classes, and the reference mask retain their
discrete values. In either standalone Earth Engine script, edit `INTERPOLATION`
before running it.

One TOML file defines the analysis name, AOI, year, Earth Engine project, cache
and grid, reference thresholds, sampling, model settings, inference settings and
datasets. Local paths are relative to the TOML. Each `[[bands]]` entry selects
a Python calculation and gives its ID, output suffix, display name, role
(`reference`, `response` or `predictor`), data type and sources. The order of
these entries sets the order of the raster bands.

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

Fit separate models for bands assigned the TOML `response` role. The workflow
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

Set `family` in the existing `[model]` section of the analysis TOML, or pass
`family` to `IntegrityConfiguration` in Python. One family fits all selected responses.

| `family` | Expected-response model |
| --- | --- |
| `ridge` (default) | Additive cubic splines and an optional landform offset, with an L2 penalty set by `ridge_alpha`. |
| `lasso` | The same spline and landform terms, with an L1 penalty set by `lasso_alpha` (default 0.001). The strength of this penalty depends on the response units. |
| `random_forest` | A random forest of 100 trees using continuous predictors directly and indicators for any selected landform classes. |
| `xgboost` | 100 rounds of gradient-boosted trees using the same inputs as the random forest. For a library install, use `python -m pip install ".[xgboost]"`. The CLI requirements include XGBoost. |

Each family uses spatially held-out reference samples and represented-area weights.
Each fit computes its own held-out reference RMSE and residual covariance for scoring.
To compare families, reuse the same sample Parquet and give each fit and inference
command a separate `--output-directory`.

For the South Africa example, each group of 4 × 4 sampling blocks (25 km each) forms a
100 km validation block. Blocks are assigned to five folds. Each model trains
on reference samples in four folds and predicts the usable pixels in the fifth.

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
a tile only after all six raster products are written, so rerunning after an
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
six rasters while preventing a larger worker pool from also creating a larger parent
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
- `<analysis_name>_environmental_applicability.tif`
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

Both the cached-tile CLI and the prepared-raster runner choose the status TIFF
type from the number of fitted predictors. For up to 254 predictors, both
bands use `uint8` with NoData 255. Wider stacks use `uint16` or `uint32` with
the largest value of that type reserved for NoData. Counts that can fill a
`uint32` use `int64` with NoData −1. Read the raster's NoData metadata or its
mask to distinguish a valid count of 255 from a pixel outside assessment.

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
The figure footer also identifies the six machine-readable GeoTIFF outputs by their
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
