"""Unit tests for the baseline-preserving GeoParquet builder and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import boto3
import geopandas as gpd
import pyarrow.parquet as pq
import pytest
from moto import mock_aws
from shapely.geometry import Point

from receptor_geoparquet.builder import BuildResult, build_receptor_geoparquet
from receptor_geoparquet.cli import main
from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.schemas import validate_receptor_frame


def _make_frame(rows: list[dict[str, Any]]) -> gpd.GeoDataFrame:
    raw = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    return validate_receptor_frame(raw)


def _seed_baseline_parquet(s3_client: Any, bucket: str, key: str, tmp_path: Path) -> None:
    baseline = _make_frame(
        [
            {
                "external_source_id": "US_WA_HIFLD_OLD_1",
                "country_code": "US",
                "state_code": "WA",
                "category": "school",
                "name": "Baseline HIFLD School",
                "name_es": None,
                "source_agency": "HIFLD",
                "geometry": Point(-122.33, 47.61),
                "metadata_json": "{}",
            },
            {
                "external_source_id": "US_OR_USGS_GNIS_OLD_1",
                "country_code": "US",
                "state_code": "OR",
                "category": "community",
                "name": "Baseline Old Town",
                "name_es": None,
                "source_agency": "USGS_GNIS",
                "geometry": Point(-122.68, 45.52),
                "metadata_json": "{}",
            },
        ]
    )
    local_path = tmp_path / "baseline.parquet"
    baseline.to_parquet(local_path, index=False)
    s3_client.put_object(Bucket=bucket, Key=key, Body=local_path.read_bytes())


@mock_aws
def test_build_retains_baseline_on_partial_failure_and_writes_geoparquet(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket = "test-receptors"
    output_key = "receptors/receptors_latest.parquet"
    s3 = boto3.client("s3", region_name="us-west-2")
    s3.create_bucket(
        Bucket=bucket,
        CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
    )
    _seed_baseline_parquet(s3, bucket, output_key, tmp_path)

    new_gnis = _make_frame(
        [
            {
                "external_source_id": "US_WA_USGS_GNIS_NEW_1",
                "country_code": "US",
                "state_code": "WA",
                "category": "community",
                "name": "Seattle",
                "name_es": None,
                "source_agency": "USGS_GNIS",
                "geometry": Point(-122.3321, 47.6062),
                "metadata_json": "{}",
            },
            {
                "external_source_id": "US_WA_USGS_GNIS_NEW_2",
                "country_code": "US",
                "state_code": "WA",
                "category": "community",
                "name": "Spokane",
                "name_es": None,
                "source_agency": "USGS_GNIS",
                "geometry": Point(-117.4260, 47.6588),
                "metadata_json": "{}",
            },
        ]
    )

    def _failing_hifld(config: PipelineConfig, work_dir: Path) -> gpd.GeoDataFrame:
        raise FileNotFoundError("HIFLD raw file missing")

    def _succeeding_gnis(config: PipelineConfig, work_dir: Path) -> gpd.GeoDataFrame:
        return new_gnis

    monkeypatch.setattr(
        "receptor_geoparquet.builder.SOURCE_REGISTRY",
        {
            "hifld": _failing_hifld,
            "usgs_gnis": _succeeding_gnis,
        },
    )

    config = PipelineConfig(
        raw_s3_prefix=f"s3://{bucket}/raw",
        output_s3_uri=f"s3://{bucket}/{output_key}",
        sources=["hifld", "usgs_gnis"],
    )
    result = build_receptor_geoparquet(config, s3_client=s3)

    assert isinstance(result, BuildResult)
    assert result.output_s3_uri == f"s3://{bucket}/{output_key}"
    assert result.total_rows == 3
    assert result.source_statuses == {
        "hifld": "retained_baseline",
        "usgs_gnis": "updated",
    }

    # Verify GeoParquet 1.0+ metadata and contents in S3
    downloaded_path = tmp_path / "downloaded.parquet"
    downloaded_path.write_bytes(s3.get_object(Bucket=bucket, Key=output_key)["Body"].read())

    table = pq.read_table(downloaded_path)
    assert table.schema.metadata is not None
    assert b"geo" in table.schema.metadata
    geo_meta = json.loads(table.schema.metadata[b"geo"].decode("utf-8"))
    assert str(geo_meta["version"]).startswith("1.")
    assert "geometry" in geo_meta["columns"]

    roundtrip = gpd.read_parquet(downloaded_path)
    ids = set(roundtrip["external_source_id"].tolist())
    assert ids == {
        "US_WA_HIFLD_OLD_1",
        "US_WA_USGS_GNIS_NEW_1",
        "US_WA_USGS_GNIS_NEW_2",
    }
    assert "US_OR_USGS_GNIS_OLD_1" not in ids

    # Verify telemetry manifest was published
    telemetry_obj = s3.get_object(
        Bucket=bucket,
        Key="receptors/telemetry/receptors_inventory_latest.json",
    )
    manifest = json.loads(telemetry_obj["Body"].read().decode("utf-8"))
    assert manifest["total_rows"] == 3
    assert manifest["retained_baseline_sources"] == ["hifld"]
    assert manifest["has_partial_failures"] is True


@mock_aws
def test_build_aborts_on_zero_rows_without_baseline_and_leaves_s3_untouched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bucket = "test-receptors-empty"
    output_key = "receptors/receptors_latest.parquet"
    s3 = boto3.client("s3", region_name="us-west-2")
    s3.create_bucket(
        Bucket=bucket,
        CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
    )

    def _failing_source(config: PipelineConfig, work_dir: Path) -> gpd.GeoDataFrame:
        raise FileNotFoundError("source unavailable")

    monkeypatch.setattr(
        "receptor_geoparquet.builder.SOURCE_REGISTRY",
        {"hifld": _failing_source, "usgs_gnis": _failing_source},
    )

    config = PipelineConfig(
        raw_s3_prefix=f"s3://{bucket}/raw",
        output_s3_uri=f"s3://{bucket}/{output_key}",
        sources=["hifld", "usgs_gnis"],
    )

    with pytest.raises(RuntimeError, match="0"):
        build_receptor_geoparquet(config, s3_client=s3)

    listed = s3.list_objects_v2(Bucket=bucket)
    assert listed.get("KeyCount", 0) == 0


@mock_aws
def test_build_dry_run_skips_s3_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    bucket = "test-receptors-dry-run"
    output_key = "receptors/receptors_latest.parquet"
    s3 = boto3.client("s3", region_name="us-west-2")
    s3.create_bucket(
        Bucket=bucket,
        CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
    )

    sample = _make_frame(
        [
            {
                "external_source_id": "US_WA_USGS_GNIS_1",
                "country_code": "US",
                "state_code": "WA",
                "category": "community",
                "name": "Olympia",
                "name_es": None,
                "source_agency": "USGS_GNIS",
                "geometry": Point(-122.9007, 47.0379),
                "metadata_json": "{}",
            }
        ]
    )

    monkeypatch.setattr(
        "receptor_geoparquet.builder.SOURCE_REGISTRY",
        {"usgs_gnis": lambda config, work_dir: sample},
    )

    config = PipelineConfig(
        raw_s3_prefix=f"s3://{bucket}/raw",
        output_s3_uri=f"s3://{bucket}/{output_key}",
        sources=["usgs_gnis"],
    )
    result = build_receptor_geoparquet(config, dry_run=True, s3_client=s3)

    assert result.total_rows == 1
    assert result.source_statuses == {"usgs_gnis": "updated"}
    listed = s3.list_objects_v2(Bucket=bucket)
    assert listed.get("KeyCount", 0) == 0


def test_cli_main_parses_arguments_and_invokes_builder(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, Any] = {}

    def _fake_build(
        config: PipelineConfig,
        *,
        dry_run: bool = False,
        s3_client: Any | None = None,
    ) -> BuildResult:
        captured["config"] = config
        captured["dry_run"] = dry_run
        return BuildResult(
            output_s3_uri=config.output_s3_uri,
            total_rows=42,
            source_statuses={"usgs_gnis": "updated"},
            manifest={"total_rows": 42, "source_statuses": {"usgs_gnis": "updated"}},
        )

    monkeypatch.setattr("receptor_geoparquet.cli.build_receptor_geoparquet", _fake_build)

    exit_code = main(
        [
            "--raw-s3-prefix",
            "s3://airfire-raw/receptors",
            "--output-s3-uri",
            "s3://airfire-out/receptors_latest.parquet",
            "--countries",
            "US",
            "CA",
            "--sources",
            "usgs_gnis",
            "--dry-run",
        ]
    )

    assert exit_code == 0
    assert captured["dry_run"] is True
    cfg: PipelineConfig = captured["config"]
    assert cfg.raw_s3_prefix == "s3://airfire-raw/receptors"
    assert cfg.output_s3_uri == "s3://airfire-out/receptors_latest.parquet"
    assert cfg.countries == ["US", "CA"]
    assert cfg.sources == ["usgs_gnis"]

    stdout = capsys.readouterr().out
    assert "42" in stdout


def test_cli_main_requires_s3_uris() -> None:
    with pytest.raises(SystemExit):
        main([])
