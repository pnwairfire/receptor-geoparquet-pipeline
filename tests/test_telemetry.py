"""Unit tests for OpenTelemetry instrumentation and S3/CloudWatch inventory manifest."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import boto3
import geopandas as gpd
import pytest
from moto import mock_aws
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from shapely.geometry import LineString, Point

from receptor_geoparquet.schemas import validate_receptor_frame
from receptor_geoparquet.telemetry import (
    CLOUDWATCH_NAMESPACE,
    TelemetryRecorder,
    build_inventory_manifest,
    publish_inventory_and_metrics,
)


def _sample_receptor_frame() -> gpd.GeoDataFrame:
    raw = gpd.GeoDataFrame(
        [
            {
                "external_source_id": "US_WA_HIFLD_SCH_1",
                "country_code": "US",
                "state_code": "WA",
                "category": "school",
                "name": "Garfield High School",
                "name_es": None,
                "source_agency": "HIFLD",
                "geometry": Point(-122.3016, 47.6085),
                "metadata_json": "{}",
            },
            {
                "external_source_id": "US_WA_HIFLD_SCH_2",
                "country_code": "US",
                "state_code": "WA",
                "category": "school",
                "name": "Roosevelt High School",
                "name_es": None,
                "source_agency": "HIFLD",
                "geometry": Point(-122.3170, 47.6765),
                "metadata_json": "{}",
            },
            {
                "external_source_id": "MX_MEX_SSA_CLUES_1",
                "country_code": "MX",
                "state_code": "MEX",
                "category": "hospital",
                "name": "Hospital General de Toluca",
                "name_es": "Hospital General de Toluca",
                "source_agency": "SSA_CLUES",
                "geometry": Point(-99.6557, 19.2826),
                "metadata_json": "{}",
            },
            {
                "external_source_id": "CA_ON_NRCAN_NRN_401",
                "country_code": "CA",
                "state_code": "ON",
                "category": "interstate",
                "name": "Highway 401",
                "name_es": None,
                "source_agency": "NRCAN_NRN",
                "geometry": LineString([(-79.5, 43.7), (-79.3, 43.75)]),
                "metadata_json": "{}",
            },
        ],
        crs="EPSG:4326",
    )
    return validate_receptor_frame(raw)


def test_telemetry_recorder_noops_without_otlp_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    rec = TelemetryRecorder.from_env(environment="test")
    assert rec.enabled is False

    with rec.span("receptors.build"):
        rec.record_source_rows("US", "school", "HIFLD", 10, status="updated")
        rec.record_build_duration(1.5)
        rec.record_output_bytes(4096)
        rec.record_partial_failure("HIFLD")

    rec.shutdown()


def test_telemetry_recorder_emits_spans_and_metrics_with_sdk_providers() -> None:
    span_exporter = InMemorySpanExporter()
    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))

    metric_reader = InMemoryMetricReader()
    meter_provider = MeterProvider(metric_readers=[metric_reader])

    with TelemetryRecorder(
        environment="test",
        enabled=True,
        tracer_provider=tracer_provider,
        meter_provider=meter_provider,
    ) as rec:
        with rec.span("receptors.build", attributes={"environment": "test"}):
            with rec.span("receptors.source.HIFLD"):
                rec.record_source_rows("US", "school", "HIFLD", 12, status="updated")
            rec.record_partial_failure("CONANP", reason="FileNotFoundError")
            rec.record_output_bytes(8192)
            rec.record_build_duration(2.25)

    spans = span_exporter.get_finished_spans()
    span_names = {s.name for s in spans}
    assert {"receptors.build", "receptors.source.HIFLD"}.issubset(span_names)

    metrics_data = metric_reader.get_metrics_data()
    assert metrics_data is not None
    metric_names: set[str] = set()
    for resource_metrics in metrics_data.resource_metrics:
        for scope_metrics in resource_metrics.scope_metrics:
            for metric in scope_metrics.metrics:
                metric_names.add(metric.name)

    assert {
        "receptors.build.duration_seconds",
        "receptors.source.rows",
        "receptors.output.bytes",
        "receptors.build.partial_failures_total",
    }.issubset(metric_names)


def test_telemetry_recorder_from_env_configures_otlp_when_endpoint_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:4318")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    rec = TelemetryRecorder.from_env(environment="dev")
    assert rec.enabled is True
    assert rec.environment == "dev"

    with rec.span("receptors.build"):
        rec.record_source_rows("US", "school", "HIFLD", 5, status="updated")
        rec.record_build_duration(0.5)
        rec.record_output_bytes(1024)
        rec.record_partial_failure("TIGER")

    rec.shutdown()


def test_build_inventory_manifest_structure() -> None:
    gdf = _sample_receptor_frame()
    statuses = {
        "hifld": "updated",
        "ssa_clues": "updated",
        "nrcan_nrn": "updated",
        "tiger_roads": "retained_baseline",
        "conanp": "failed",
    }
    manifest = build_inventory_manifest(
        gdf=gdf,
        source_statuses=statuses,
        output_s3_uri="s3://test-bucket/reference/receptors_na_us_mx_2026.parquet",
        output_bytes=123456,
        sha256_hex="deadbeef" * 8,
    )

    assert manifest["output_s3_uri"] == "s3://test-bucket/reference/receptors_na_us_mx_2026.parquet"
    assert manifest["output_bytes"] == 123456
    assert manifest["sha256_hex"] == "deadbeef" * 8
    assert manifest["total_rows"] == 4
    assert manifest["source_statuses"] == dict(sorted(statuses.items()))
    assert manifest["partial_failure_count"] == 2
    assert manifest["failed_sources"] == ["conanp"]
    assert manifest["retained_baseline_sources"] == ["tiger_roads"]
    assert manifest["has_partial_failures"] is True

    datetime.fromisoformat(manifest["generated_at"])

    counts = manifest["counts"]
    assert counts["by_country"] == {"CA": 1, "MX": 1, "US": 2}
    assert counts["by_category"] == {"hospital": 1, "interstate": 1, "school": 2}
    assert counts["by_source_agency"] == {"HIFLD": 2, "NRCAN_NRN": 1, "SSA_CLUES": 1}
    assert counts["breakdown"] == [
        {
            "country_code": "CA",
            "category": "interstate",
            "source_agency": "NRCAN_NRN",
            "row_count": 1,
        },
        {
            "country_code": "MX",
            "category": "hospital",
            "source_agency": "SSA_CLUES",
            "row_count": 1,
        },
        {
            "country_code": "US",
            "category": "school",
            "source_agency": "HIFLD",
            "row_count": 2,
        },
    ]


def test_build_inventory_manifest_empty_frame() -> None:
    empty_gdf = validate_receptor_frame(
        gpd.GeoDataFrame(
            {
                "external_source_id": [],
                "country_code": [],
                "state_code": [],
                "category": [],
                "name": [],
                "source_agency": [],
                "geometry": [],
            },
            geometry="geometry",
            crs="EPSG:4326",
        )
    )
    manifest = build_inventory_manifest(
        gdf=empty_gdf,
        source_statuses={"hifld": "failed"},
        output_s3_uri="s3://test-bucket/reference/receptors.parquet",
        output_bytes=0,
        sha256_hex="0" * 64,
    )

    assert manifest["total_rows"] == 0
    assert manifest["counts"]["by_country"] == {}
    assert manifest["counts"]["by_category"] == {}
    assert manifest["counts"]["by_source_agency"] == {}
    assert manifest["counts"]["breakdown"] == []
    assert manifest["partial_failure_count"] == 1
    assert manifest["has_partial_failures"] is True


def test_publish_inventory_and_metrics_with_moto_s3_and_cloudwatch() -> None:
    gdf = _sample_receptor_frame()
    manifest = build_inventory_manifest(
        gdf=gdf,
        source_statuses={"hifld": "updated", "ssa_clues": "updated", "nrcan_nrn": "updated"},
        output_s3_uri="s3://test-bucket/reference/receptors.parquet",
        output_bytes=4096,
        sha256_hex="a" * 64,
    )
    telemetry_uri = "s3://test-bucket/reference/telemetry/receptors_inventory_latest.json"

    with mock_aws():
        s3 = boto3.client("s3", region_name="us-west-2")
        cw = boto3.client("cloudwatch", region_name="us-west-2")
        s3.create_bucket(
            Bucket="test-bucket",
            CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
        )

        # Ensure no ACL kwarg is passed by checking put_object calls
        original_put_object = s3.put_object
        put_kwargs_seen: list[dict[str, Any]] = []

        def _spy_put_object(**kwargs: Any) -> Any:
            put_kwargs_seen.append(kwargs)
            return original_put_object(**kwargs)

        s3.put_object = _spy_put_object  # type: ignore[method-assign]

        publish_inventory_and_metrics(
            manifest,
            telemetry_uri,
            s3_client=s3,
            cw_client=cw,
        )

        assert len(put_kwargs_seen) == 1
        assert "ACL" not in put_kwargs_seen[0]

        obj = s3.get_object(
            Bucket="test-bucket",
            Key="reference/telemetry/receptors_inventory_latest.json",
        )
        uploaded = json.loads(obj["Body"].read().decode("utf-8"))
        assert uploaded == manifest
        assert obj["ContentType"] == "application/json"

        metrics_resp = cw.list_metrics(Namespace=CLOUDWATCH_NAMESPACE)
        metric_names = {m["MetricName"] for m in metrics_resp.get("Metrics", [])}
        assert {"TotalRows", "OutputBytes", "PartialFailures", "SourceRows"}.issubset(metric_names)


def test_publish_inventory_and_metrics_skips_cloudwatch_when_client_is_none() -> None:
    gdf = _sample_receptor_frame()
    manifest = build_inventory_manifest(
        gdf=gdf,
        source_statuses={"hifld": "updated"},
        output_s3_uri="s3://test-bucket/reference/receptors.parquet",
        output_bytes=2048,
        sha256_hex="b" * 64,
    )
    telemetry_uri = "s3://test-bucket/reference/telemetry/receptors_inventory_latest.json"

    with mock_aws():
        s3 = boto3.client("s3", region_name="us-west-2")
        s3.create_bucket(
            Bucket="test-bucket",
            CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
        )
        publish_inventory_and_metrics(manifest, telemetry_uri, s3_client=s3)

        obj = s3.get_object(
            Bucket="test-bucket",
            Key="reference/telemetry/receptors_inventory_latest.json",
        )
        assert json.loads(obj["Body"].read().decode("utf-8")) == manifest


@pytest.mark.parametrize(
    "bad_uri",
    [
        "https://example.com/telemetry.json",
        "s3://bucket-only",
        "s3://bucket-only/",
        "not-a-uri",
    ],
)
def test_publish_inventory_and_metrics_rejects_invalid_s3_uri(bad_uri: str) -> None:
    with pytest.raises(ValueError, match="s3://"):
        publish_inventory_and_metrics({}, bad_uri, s3_client=object())
