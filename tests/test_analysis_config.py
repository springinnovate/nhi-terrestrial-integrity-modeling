"""Tests for shared TOML analysis configuration."""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import fields
from pathlib import Path

from scripts.analysis_config import (
    RasterStackConfiguration,
    load_analysis_configuration,
    load_raster_stack_configuration,
)


MINIMAL_ANALYSIS_TOML = """
[analysis]
name = "test_analysis_2019"
display_name = "Test analysis"
aoi_path = "aoi.geojson"
year = 2019

[earth_engine]
project = "example-project"
cache_directory = "cache"
request_timeout_seconds = 45.5
request_retry_count = 2

[stack]
name = "test_stack"
version = 3
minimum_year = 2017
maximum_year = 2020
reference_start_year = 2001
reference_end_year = 2020
era5_start_year = 1979
interannual_rainfall_window_years = 10
stream_upstream_area_threshold_km2 = 25

[grid]
crs = "EPSG:6933"
pixel_size_meters = 1000
tile_size_pixels = 64
origin_x = 0
origin_y = 0

[reference]
grassland_probability = 75
human_modification = 0.2
human_influence = 0.1

[sampling]
block_size_meters = 25000
samples_per_class_per_block = 100
random_seed = 42

[model]
fold_count = 5
validation_block_size_meters = 100000
minimum_predictor_coverage = 0.8
maximum_row_missing_fraction = 0.2
spline_knot_count = 6
minimum_response_coverage = 0.5
ridge_alpha = 1.0
responses = ["d02"]

[inference]
application_mask_path = "application_mask.tif"
application_mask_label = "Test habitat extent"
worker_count = 3
window_size_pixels = 256
covariance_shrinkage = 0.1

[datasets]
reference = "projects/example/reference"
landform = "projects/example/landform"
ndvi = "projects/example/ndvi"
precipitation = "projects/example/precipitation"

[[bands]]
id = "d01"
computation = "grassland_reference_sites"
suffix = "reference"
display_name = "Reference"
role = "reference"
data_type = "binary"
sources = ["reference"]

[[bands]]
id = "d35"
computation = "landform_type"
suffix = "landform"
display_name = "Landform"
role = "predictor"
data_type = "categorical"
sources = ["landform"]

[[bands]]
id = "d02"
computation = "ndvi_median"
suffix = "ndvi"
display_name = "NDVI"
role = "response"
data_type = "continuous"
sources = ["ndvi"]

[[bands]]
id = "d24"
computation = "annual_precipitation"
suffix = "precipitation"
display_name = "Precipitation"
role = "predictor"
data_type = "continuous"
sources = ["precipitation"]
"""


class AnalysisConfigurationTest(unittest.TestCase):
    """Verify schema loading, role selection, and stable identity."""

    def setUp(self) -> None:
        """Create an isolated directory for modified TOML definitions."""

        self.temporary_directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary_directory.cleanup)
        self.temporary_path = Path(self.temporary_directory.name)
        (self.temporary_path / "aoi.geojson").write_text(
            '{"type":"Polygon","coordinates":[[[0,0],[1,0],[1,1],[0,0]]]}',
            encoding="utf-8",
        )

    def test_stack_loader_matches_full_analysis_and_existing_cache_identity(self) -> None:
        """Read the same scientific fields without changing existing tile identity."""
        configuration_path = self.temporary_path / "analysis.toml"
        configuration_path.write_text(MINIMAL_ANALYSIS_TOML, encoding="utf-8")

        analysis = load_analysis_configuration(configuration_path)
        stack = load_raster_stack_configuration(configuration_path)

        for field in fields(RasterStackConfiguration):
            with self.subTest(field=field.name):
                self.assertEqual(
                    getattr(analysis, field.name), getattr(stack, field.name)
                )
        self.assertEqual(analysis.band_names(), stack.band_names())
        self.assertEqual(
            "103b3b34e98dad53887e6d8bfa8f52f5e927a62cc69332256a80f682c81574f0",
            stack.raster_configuration_sha256,
        )

    def test_stack_loader_needs_no_local_aoi_or_operational_sections(self) -> None:
        """Load scientific settings alone without resolving command-line input paths."""
        full_path = self.temporary_path / "full.toml"
        full_path.write_text(MINIMAL_ANALYSIS_TOML, encoding="utf-8")
        stack_path = self.temporary_path / "stack.toml"
        stack_path.write_text(
            "[analysis]\nyear = 2019\n[stack]"
            + MINIMAL_ANALYSIS_TOML.split("[stack]", 1)[1].split("[sampling]", 1)[0]
            + "[datasets]"
            + MINIMAL_ANALYSIS_TOML.split("[datasets]", 1)[1],
            encoding="utf-8",
        )
        (self.temporary_path / "aoi.geojson").unlink()

        self.assertEqual(
            load_raster_stack_configuration(full_path),
            load_raster_stack_configuration(stack_path),
        )
        with self.assertRaisesRegex(ValueError, "Analysis AOI does not exist"):
            load_analysis_configuration(full_path)

    def test_stack_year_override_updates_names_and_cache_identity(self) -> None:
        """Apply a supported caller-selected year to the scientific stack."""
        configuration_path = self.temporary_path / "analysis.toml"
        configuration_path.write_text(MINIMAL_ANALYSIS_TOML, encoding="utf-8")
        original = load_raster_stack_configuration(configuration_path)
        changed = load_raster_stack_configuration(configuration_path, year=2018)

        self.assertEqual(2018, changed.year)
        self.assertEqual(original.band_names(2018), changed.band_names())
        self.assertNotEqual(
            original.raster_configuration_sha256, changed.raster_configuration_sha256
        )
        configuration_path.write_text(
            "[earth_engine]"
            + MINIMAL_ANALYSIS_TOML.split("[earth_engine]", 1)[1],
            encoding="utf-8",
        )
        self.assertEqual(
            changed, load_raster_stack_configuration(configuration_path, year=2018)
        )
        with self.assertRaisesRegex(ValueError, "between 2017 and 2020"):
            load_raster_stack_configuration(configuration_path, year=2016)

    def test_interpolation_settings_and_cache_identity(self) -> None:
        default = load_analysis_configuration()
        explicit = load_raster_stack_configuration(
            default.path, interpolation=dict(default.interpolation)
        )
        self.assertEqual(default.raster_configuration_sha256, explicit.raster_configuration_sha256)
        choices = {"landsat_ndvi": "bicubic", "era5_daily": "nearest"}
        overridden = load_raster_stack_configuration(default.path, interpolation=choices)
        self.assertNotEqual(default.raster_configuration_sha256, overridden.raster_configuration_sha256)
        config = self.temporary_path / "interpolation.toml"
        config.write_text(default.path.read_text(encoding="utf-8") + (
            '\n[interpolation]\nera5_daily = "nearest"\nlandsat_ndvi = "bicubic"\n'
        ), encoding="utf-8")
        self.assertEqual(overridden, load_raster_stack_configuration(config))
        self.assertEqual(explicit, load_raster_stack_configuration(
            config, interpolation={"era5_daily": "bilinear", "landsat_ndvi": "nearest"}
        ))
        for invalid in ({"gldas": "cubic"}, {"srtm_landforms": "bilinear"}, {"unknown": "nearest"}):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "[Ii]nterpolation"):
                load_raster_stack_configuration(default.path, interpolation=invalid)

    def test_loads_default_39_band_pipeline_contract(self) -> None:
        """Expose the existing stack through configured names and roles."""

        configuration = load_analysis_configuration()

        self.assertEqual(
            "south_africa_reference_condition_2018",
            configuration.analysis_name,
        )
        self.assertEqual("nhi_reference_condition", configuration.stack_name)
        self.assertEqual(4, configuration.stack_version)
        self.assertEqual(2018, configuration.year)
        self.assertEqual("South Africa", configuration.display_name)
        self.assertTrue(configuration.aoi_path.is_file())
        self.assertEqual(360, configuration.earth_engine.request_timeout_seconds)
        self.assertEqual(1, configuration.earth_engine.request_retry_count)
        self.assertGreater(configuration.inference.worker_count, 0)
        self.assertEqual(
            "grassland_mask_2018.tif",
            configuration.inference.application_mask_path.name,
        )
        self.assertEqual(
            "2018 grassland extent",
            configuration.inference.application_mask_label,
        )
        self.assertNotIn("maybe_grassland_ecoregions", configuration.datasets)
        self.assertEqual(39, len(configuration.bands))
        role_counts = {
            role: sum(band.role == role for band in configuration.bands)
            for role in ("reference", "response", "predictor")
        }
        self.assertEqual(
            {"reference": 1, "response": 18, "predictor": 20},
            role_counts,
        )
        self.assertEqual(
            "y2018_d01_grassland_reference_sites",
            configuration.band_names(2018)[0],
        )
        self.assertEqual(
            "y2018_d39_average_snow_depth_when_pres",
            configuration.band_names(2018)[-1],
        )

    def test_accepts_a_stack_with_only_continuous_predictors(self) -> None:
        """Admit a scientific stack with continuous predictors alone."""
        sections = MINIMAL_ANALYSIS_TOML.split("[[bands]]")
        text = "[[bands]]".join(section for section in sections if 'id = "d35"' not in section)
        path = self.temporary_path / "continuous.toml"
        path.write_text(text, encoding="utf-8")
        configuration = load_analysis_configuration(path)
        self.assertTrue(all(band.data_type == "continuous" for band in configuration.bands if band.role == "predictor"))

    def test_uses_configured_order_and_earliest_available_year(self) -> None:
        """Honor a reduced order and select one column per configured role band."""

        configuration_path = self.temporary_path / "reduced.toml"
        configuration_path.write_text(MINIMAL_ANALYSIS_TOML, encoding="utf-8")
        configuration = load_analysis_configuration(configuration_path)

        self.assertEqual(
            self.temporary_path / "application_mask.tif",
            configuration.inference.application_mask_path,
        )
        self.assertEqual(
            "Test habitat extent",
            configuration.inference.application_mask_label,
        )
        self.assertEqual(3, configuration.inference.worker_count)

        self.assertEqual(
            (
                "y2019_d01_reference",
                "y2019_d35_landform",
                "y2019_d02_ndvi",
                "y2019_d24_precipitation",
            ),
            configuration.band_names(2019),
        )
        predictor_columns = configuration.columns_with_role(
            (
                "y2019_d24_precipitation",
                "y2018_d35_landform",
                "y2018_d24_precipitation",
                "y2019_d35_landform",
            ),
            "predictor",
        )
        self.assertEqual(
            {
                "d35": "y2018_d35_landform",
                "d24": "y2018_d24_precipitation",
            },
            predictor_columns,
        )

    def test_requires_application_mask_path_and_label_together(self) -> None:
        """Reject a target mask whose publication-facing meaning is undefined."""

        configuration_path = self.temporary_path / "missing_mask_label.toml"
        configuration_path.write_text(
            MINIMAL_ANALYSIS_TOML.replace(
                'application_mask_label = "Test habitat extent"\n',
                "",
            ),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "must be configured together"):
            load_analysis_configuration(configuration_path)

    def test_effective_configuration_change_changes_hash(self) -> None:
        """Change cache identity when effective TOML content changes."""

        first_path = self.temporary_path / "first.toml"
        second_path = self.temporary_path / "second.toml"
        first_path.write_text(MINIMAL_ANALYSIS_TOML, encoding="utf-8")
        second_path.write_text(
            MINIMAL_ANALYSIS_TOML.replace(
                'display_name = "Precipitation"',
                'display_name = "Annual precipitation"',
            ),
            encoding="utf-8",
        )

        first = load_analysis_configuration(first_path)
        second = load_analysis_configuration(second_path)

        self.assertNotEqual(first.configuration_sha256, second.configuration_sha256)
        self.assertNotEqual(
            first.raster_configuration_sha256,
            second.raster_configuration_sha256,
        )

    def test_model_change_preserves_raster_cache_identity(self) -> None:
        """Do not redownload pixels when only a model setting changes."""

        first_path = self.temporary_path / "first.toml"
        second_path = self.temporary_path / "second.toml"
        first_path.write_text(MINIMAL_ANALYSIS_TOML, encoding="utf-8")
        second_path.write_text(
            MINIMAL_ANALYSIS_TOML.replace("ridge_alpha = 1.0", "ridge_alpha = 2.0"),
            encoding="utf-8",
        )

        first = load_analysis_configuration(first_path)
        second = load_analysis_configuration(second_path)
        self.assertEqual(first.model.family, "ridge")

        self.assertNotEqual(first.configuration_sha256, second.configuration_sha256)
        self.assertEqual(
            first.raster_configuration_sha256,
            second.raster_configuration_sha256,
        )

    def test_reads_and_validates_estimator_settings(self) -> None:
        path = self.temporary_path / "family.toml"
        for family in ("lasso", "random_forest", "xgboost", "unknown"):
            with self.subTest(family=family):
                path.write_text(MINIMAL_ANALYSIS_TOML.replace(
                    "[model]", f'[model]\nfamily = "{family}"\nlasso_alpha = 0.025'
                ), encoding="utf-8")
                if family == "unknown":
                    with self.assertRaisesRegex(ValueError, "Model family"):
                        load_analysis_configuration(path)
                else:
                    settings = load_analysis_configuration(path).model
                    self.assertEqual((settings.family, settings.lasso_alpha), (family, 0.025))

    def test_request_policy_change_preserves_raster_cache_identity(self) -> None:
        """Do not redownload pixels when only request transport policy changes."""

        first_path = self.temporary_path / "first.toml"
        second_path = self.temporary_path / "second.toml"
        first_path.write_text(MINIMAL_ANALYSIS_TOML, encoding="utf-8")
        second_path.write_text(
            MINIMAL_ANALYSIS_TOML.replace(
                "request_timeout_seconds = 45.5",
                "request_timeout_seconds = 90",
            ),
            encoding="utf-8",
        )

        first = load_analysis_configuration(first_path)
        second = load_analysis_configuration(second_path)

        self.assertNotEqual(first.configuration_sha256, second.configuration_sha256)
        self.assertEqual(
            first.raster_configuration_sha256,
            second.raster_configuration_sha256,
        )


if __name__ == "__main__":
    unittest.main()
