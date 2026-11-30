# Reusing response fits after changing a selection

On a 760 × 760 grid at 500 m resolution, reusing 17 or 18 unchanged responses saved 1.1–1.9 seconds per rerun. Keeping the original fitted result and settings cost 55.67 MiB serialized. Sampling and producing the five output maps still took about eight seconds. These measurements support reuse for repeated edits when the caller already retains the original fit. They leave the cost and benefit of persistent storage across jobs open.

## What can be reused

The experiment retains one initial fit in memory. Each run resamples and screens its requested bands. Before reusing a response, the candidate compares the ordered retained predictors, their roles and values, sampled row and column positions, area weights, reference membership, usability, validation folds, fit settings, and all observations of that response. Equality includes missing-value positions. Grid, area, sources, sampling settings, and scientific revision are fixed within the experiment.

A match reuses the fitted preprocessing, regression, spatially held-out predictions, residuals and fold metrics. The candidate rebuilds the training diagnostic table with the current columns. It recalibrates the joint departure distribution for the accepted responses in their requested order on every run.

## Measurements

Each timing cell gives **fresh / reuse** in seconds. Values are medians of two paired runs, with execution order reversed on the second trial. The solve count includes five validation folds and the final fit for each refitted response.

| Selection change | Reused / refitted responses | Ridge solves, fresh / reuse | Sample | Screen | Fit | Calibrate | Predict and write | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Drop a response | 17 / 0 | 102 / 0 | 1.69 / 1.75 | .070 / .070 | 1.32 / .04 | .008 / .009 | 6.16 / 6.26 | 9.25 / 8.13 |
| Restore it from the retained fit | 18 / 0 | 108 / 0 | 1.76 / 1.74 | .072 / .074 | 1.40 / .04 | .009 / .009 | 6.93 / 6.45 | 10.17 / 8.31 |
| Change one response’s observations under its original name | 17 / 1 | 108 / 6 | 1.76 / 1.80 | .072 / .075 | 1.42 / .37 | .009 / .008 | 6.48 / 6.59 | 9.74 / 8.85 |
| Add a response that covers the missing tile | 0 / 19 | 114 / 114 | 1.84 / 1.83 | .075 / .076 | 1.46 / 1.49 | .009 / .009 | 6.62 / 6.67 | 9.99 / 10.07 |
| Disable a retained predictor | 0 / 18 | 108 / 108 | 1.89 / 1.73 | .075 / .073 | 1.29 / 1.29 | .009 / .009 | 6.31 / 6.41 | 9.57 / 9.50 |

The original fit used 29,879 sampled rows. Adding coverage increased that to 30,121 and changed represented area. Disabling a retained predictor changed the design even though the sample locations and weights matched. For each pair, the harness compared sample tables and weights, screening, fold metrics, held-out arrays, calibration, and reopened values, masks and grid metadata in all five maps. Every comparison passed.

## Reproduce

The inputs are deterministic synthetic predictors and responses on an EPSG:6933 grid near Wisconsin. The measured run used Wisconsin State Natural Areas reference polygons. The default generates a reference mask for use without external data. The scientific runner used the 500 m recipe, 20 original predictors, 18 original responses, 128-pixel sampling tiles, 256-pixel prediction windows and one numerical thread. The initial run warmed the local inputs. Times span the scientific call through closing its TIFFs. Generating data, transferring or serializing the retained state, verification, queueing and publication are outside the timers.

Run from the repository root. Pass the path to the Wisconsin reference layer to reproduce the measured mask.

```sh
python -m benchmarks.response_fit_reuse --reference-vector inputs/SNA_BND_PUB.shp
```

For a quick check with generated references, run `python -m benchmarks.response_fit_reuse --size 80 --repeats 1`. The regional timings used scientific revision `e075333`, Windows on one logical CPU, Python 3.11.15, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.6.1 and Rasterio 1.4.4. [Benchmark source](response_fit_reuse.py) · [Scientific issue #85](https://github.com/springinnovate/nhi-terrestrial-integrity-modeling/issues/85)
