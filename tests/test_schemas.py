import json

import geopandas as gpd
import pandas as pd
import pytest
from pydantic import ValidationError
from shapely.geometry import LineString, Point, Polygon

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.schemas import (
    ALLOWED_COUNTRIES,
    CANONICAL_CATEGORIES,
    CANONICAL_COLUMNS,
    build_external_source_id,
    validate_receptor_frame,
)


def test_pipeline_config_defaults_and_validation():
    cfg = PipelineConfig(
        raw_s3_prefix="s3://bluesky-playground-dev-artifacts-545607068190/reference/raw",
        output_s3_uri="s3://bluesky-playground-dev-artifacts-545607068190/reference/receptors.parquet",
    )
    assert cfg.countries == ["US", "MX", "CA"]
    assert cfg.sources is None
    assert cfg.simplify_tolerance_deg == pytest.approx(0.0005)
    assert cfg.http_timeout_s == pytest.approx(60.0)
    assert cfg.max_download_bytes == 2_000_000_000

    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(
            {
                "raw_s3_prefix": "s3://bucket/raw",
                "output_s3_uri": "s3://bucket/out.parquet",
                "countries": ["FR"],
            }
        )


def test_build_external_source_id_caps_at_128_chars_deterministically():
    long_key = "FACILITY_" + ("X" * 200)
    id1 = build_external_source_id("US", "WA", "HIFLD", long_key)
    id2 = build_external_source_id("US", "WA", "HIFLD", long_key)
    id_other = build_external_source_id("US", "WA", "HIFLD", long_key + "_2")
    assert len(id1) <= 128
    assert id1 == id2
    assert id1 != id_other
    assert id1.startswith("US_WA_HIFLD_")


def test_validate_receptor_frame_enforces_schema_and_truncates_names():
    gdf = gpd.GeoDataFrame(
        [
            {
                "external_source_id": "CA_BC_STATCAN_001",
                "country_code": "ca",
                "state_code": "bc",
                "category": "school",
                "name": "A" * 300,
                "name_es": None,
                "source_agency": "STATCAN_ODEF",
                "geometry": Point(-123.1, 49.2),
                "metadata_json": '{"level": "secondary"}',
            }
        ],
        crs="EPSG:4326",
    )
    out = validate_receptor_frame(gdf)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert out.crs is not None
    assert out.crs.to_epsg() == 4326
    assert out.iloc[0]["country_code"] == "CA"
    assert out.iloc[0]["state_code"] == "BC"
    assert len(out.iloc[0]["name"]) == 255
    assert out.iloc[0]["latitude"] == pytest.approx(49.2)
    assert out.iloc[0]["longitude"] == pytest.approx(-123.1)


def test_validate_receptor_frame_rejects_legacy_highway_category():
    gdf = gpd.GeoDataFrame(
        [
            {
                "external_source_id": "US_WA_TIGER_I90",
                "country_code": "US",
                "state_code": "WA",
                "category": "highway",
                "name": "I-90",
                "name_es": None,
                "source_agency": "TIGER",
                "geometry": Point(-122.3, 47.6),
                "metadata_json": "{}",
            }
        ],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="category"):
        validate_receptor_frame(gdf)


def test_validate_receptor_frame_rejects_invalid_country_code():
    gdf = gpd.GeoDataFrame(
        [
            {
                "external_source_id": "FR_IDF_TEST_001",
                "country_code": "FR",
                "state_code": "IDF",
                "category": "school",
                "name": "Lycee",
                "name_es": None,
                "source_agency": "TEST",
                "geometry": Point(2.35, 48.85),
                "metadata_json": "{}",
            }
        ],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="country_code"):
        validate_receptor_frame(gdf)


def test_validate_receptor_frame_reprojects_drops_invalid_and_deduplicates():
    # Self-intersecting bowtie polygon (invalid geometry)
    invalid_poly = Polygon([(0, 0), (2, 2), (2, 0), (0, 2), (0, 0)])
    # Valid point in EPSG:3857 (~(-122.33, 47.61) in WGS84)
    p_3857 = gpd.GeoSeries([Point(-122.33, 47.61)], crs="EPSG:4326").to_crs("EPSG:3857").iloc[0]
    line_3857 = (
        gpd.GeoSeries([LineString([(-122.4, 47.6), (-122.2, 47.6)])], crs="EPSG:4326")
        .to_crs("EPSG:3857")
        .iloc[0]
    )

    gdf = gpd.GeoDataFrame(
        [
            {
                "external_source_id": "US_WA_HIFLD_1",
                "country_code": "US",
                "state_code": "WA",
                "category": "hospital",
                "name": "First Hospital",
                "name_es": "E" * 300,
                "source_agency": "HIFLD",
                "geometry": p_3857,
                "metadata_json": '{"beds": 100}',
            },
            {
                "external_source_id": "US_WA_HIFLD_1",
                "country_code": "US",
                "state_code": "WA",
                "category": "hospital",
                "name": "Duplicate Hospital",
                "name_es": None,
                "source_agency": "HIFLD",
                "geometry": p_3857,
                "metadata_json": '{"beds": 999}',
            },
            {
                "external_source_id": "US_WA_TIGER_I90",
                "country_code": "US",
                "state_code": "WA",
                "category": "interstate",
                "name": "I-90",
                "name_es": None,
                "source_agency": "TIGER",
                "geometry": line_3857,
                "metadata_json": "{}",
            },
            {
                "external_source_id": "US_WA_EMPTY",
                "country_code": "US",
                "state_code": "WA",
                "category": "community",
                "name": "Empty",
                "name_es": None,
                "source_agency": "USGS_GNIS",
                "geometry": Point(),
                "metadata_json": "{}",
            },
            {
                "external_source_id": "US_WA_INVALID",
                "country_code": "US",
                "state_code": "WA",
                "category": "protected_area",
                "name": "Bowtie",
                "name_es": None,
                "source_agency": "USFS_CLASS_I",
                "geometry": invalid_poly,
                "metadata_json": "{}",
            },
        ],
        crs="EPSG:3857",
    )
    out = validate_receptor_frame(gdf)
    assert out.crs is not None
    assert out.crs.to_epsg() == 4326
    assert len(out) == 2
    assert list(out["external_source_id"]) == ["US_WA_HIFLD_1", "US_WA_TIGER_I90"]
    assert out.iloc[0]["name"] == "First Hospital"
    assert len(out.iloc[0]["name_es"]) == 255
    assert out.iloc[0]["latitude"] == pytest.approx(47.61, abs=1e-4)
    assert out.iloc[0]["longitude"] == pytest.approx(-122.33, abs=1e-4)
    assert out.iloc[1]["latitude"] == pytest.approx(47.6, abs=1e-4)
    assert out.iloc[1]["longitude"] == pytest.approx(-122.3, abs=1e-4)


def test_validate_receptor_frame_validates_metadata_json_and_empty_frame():
    assert set(CANONICAL_CATEGORIES) == {
        "interstate",
        "state_highway",
        "school",
        "hospital",
        "airport",
        "community",
        "protected_area",
    }
    assert set(ALLOWED_COUNTRIES) == {"US", "MX", "CA"}

    bad_json_gdf = gpd.GeoDataFrame(
        [
            {
                "external_source_id": "MX_MEX_SSA_1",
                "country_code": "MX",
                "state_code": "MEX",
                "category": "hospital",
                "name": "Hospital General",
                "name_es": "Hospital General",
                "source_agency": "SSA_CLUES",
                "geometry": Point(-99.1, 19.4),
                "metadata_json": "not-json",
            }
        ],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="metadata_json"):
        validate_receptor_frame(bad_json_gdf)

    empty_gdf = gpd.GeoDataFrame(
        columns=list(CANONICAL_COLUMNS), geometry="geometry", crs="EPSG:4326"
    )
    out_empty = validate_receptor_frame(empty_gdf)
    assert len(out_empty) == 0
    assert list(out_empty.columns) == list(CANONICAL_COLUMNS)
    assert json.loads('{"ok": true}') == {"ok": True}


def test_validate_receptor_frame_rejects_pd_na_required_string():
    gdf = gpd.GeoDataFrame(
        [
            {
                "external_source_id": "US_WA_HIFLD_1",
                "country_code": "US",
                "state_code": "WA",
                "category": "hospital",
                "name": pd.NA,
                "name_es": None,
                "source_agency": "HIFLD",
                "geometry": Point(-122.3, 47.6),
                "metadata_json": "{}",
            }
        ],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="name"):
        validate_receptor_frame(gdf)
