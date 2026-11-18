"""OpenTelemetry instrumentation, JSON inventory manifest, and S3/CloudWatch publishing."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import boto3
import geopandas as gpd
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.metrics import (
    Counter,
    Histogram,
    Meter,
    MeterProvider,
    NoOpMeterProvider,
    _Gauge,
)
from opentelemetry.sdk.metrics import MeterProvider as SDKMeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider as SDKTracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import NoOpTracerProvider, Span, Tracer, TracerProvider
from opentelemetry.util.types import AttributeValue

logger = logging.getLogger(__name__)

CLOUDWATCH_NAMESPACE = "AirFire/Receptors"
DEFAULT_SERVICE_NAME = "receptor-geoparquet-pipeline"
DEFAULT_SERVICE_NAMESPACE = "airfire"
_INSTRUMENTATION_SCOPE = "receptor_geoparquet.telemetry"
_CLOUDWATCH_BATCH_SIZE = 20
_PARTIAL_FAILURE_STATUSES = frozenset({"failed", "retained_baseline"})


def _parse_s3_object_uri(s3_uri: str) -> tuple[str, str]:
    parsed = urlsplit(s3_uri.strip())
    key = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not key:
        raise ValueError(f"Expected a valid s3://<bucket>/<key> URI, got {s3_uri!r}")
    return parsed.netloc, key


def default_telemetry_s3_uri(output_s3_uri: str) -> str:
    """Derive the sibling telemetry manifest S3 URI for an output GeoParquet S3 URI."""
    bucket, key = _parse_s3_object_uri(output_s3_uri)
    parent = PurePosixPath(key).parent
    if str(parent) in {"", "."}:
        telemetry_key = "telemetry/receptors_inventory_latest.json"
    else:
        telemetry_key = f"{parent.as_posix()}/telemetry/receptors_inventory_latest.json"
    return f"s3://{bucket}/{telemetry_key}"


class TelemetryRecorder:
    """Wrapper around OpenTelemetry Tracer and Meter that no-ops without an OTLP endpoint."""

    def __init__(
        self,
        *,
        environment: str = "local",
        enabled: bool = False,
        tracer_provider: TracerProvider | None = None,
        meter_provider: MeterProvider | None = None,
    ) -> None:
        self.environment = environment
        self.enabled = enabled
        self._tracer_provider: TracerProvider = (
            tracer_provider if tracer_provider is not None else NoOpTracerProvider()
        )
        self._meter_provider: MeterProvider = (
            meter_provider if meter_provider is not None else NoOpMeterProvider()
        )
        self._tracer: Tracer = self._tracer_provider.get_tracer(_INSTRUMENTATION_SCOPE)
        self._meter: Meter = self._meter_provider.get_meter(_INSTRUMENTATION_SCOPE)

        self._build_duration_hist: Histogram = self._meter.create_histogram(
            name="receptors.build.duration_seconds",
            unit="s",
            description="Duration of receptor GeoParquet build runs in seconds.",
        )
        self._source_rows_gauge: _Gauge = self._meter.create_gauge(
            name="receptors.source.rows",
            unit="{row}",
            description="Row count emitted per country, category, agency, and status.",
        )
        self._output_bytes_gauge: _Gauge = self._meter.create_gauge(
            name="receptors.output.bytes",
            unit="By",
            description="Total size in bytes of the generated GeoParquet artifact.",
        )
        self._partial_failures_counter: Counter = self._meter.create_counter(
            name="receptors.build.partial_failures_total",
            unit="{failure}",
            description="Number of source failures or baseline retentions during a build.",
        )

    @classmethod
    def from_env(
        cls,
        *,
        environment: str | None = None,
        service_name: str = DEFAULT_SERVICE_NAME,
        service_namespace: str = DEFAULT_SERVICE_NAMESPACE,
    ) -> TelemetryRecorder:
        """Construct a TelemetryRecorder configured from OTEL_* environment variables."""
        resolved_env = (
            environment
            or os.environ.get("OTEL_DEPLOYMENT_ENVIRONMENT")
            or os.environ.get("ENVIRONMENT")
            or "local"
        )
        endpoint = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        if not endpoint:
            return cls(environment=resolved_env, enabled=False)

        resource = Resource.create(
            {
                "service.name": service_name,
                "service.namespace": service_namespace,
                "deployment.environment": resolved_env,
            }
        )
        tracer_provider = SDKTracerProvider(resource=resource)
        tracer_provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))

        metric_reader = PeriodicExportingMetricReader(OTLPMetricExporter())
        meter_provider = SDKMeterProvider(resource=resource, metric_readers=[metric_reader])

        return cls(
            environment=resolved_env,
            enabled=True,
            tracer_provider=tracer_provider,
            meter_provider=meter_provider,
        )

    def __enter__(self) -> TelemetryRecorder:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()

    @contextmanager
    def span(
        self,
        name: str,
        attributes: Mapping[str, AttributeValue] | None = None,
    ) -> Generator[Span]:
        """Start an OpenTelemetry span as the current span."""
        with self._tracer.start_as_current_span(name, attributes=attributes) as active_span:
            yield active_span

    def record_source_rows(
        self,
        country_code: str,
        category: str,
        source_agency: str,
        rows: int,
        *,
        status: str = "updated",
    ) -> None:
        """Record row count for a country/category/source_agency slice."""
        self._source_rows_gauge.set(
            int(rows),
            attributes={
                "country_code": country_code,
                "category": category,
                "source_agency": source_agency,
                "status": status,
            },
        )

    def record_build_duration(self, duration_seconds: float, *, status: str = "success") -> None:
        """Record total build duration in seconds."""
        self._build_duration_hist.record(
            float(duration_seconds),
            attributes={"status": status, "environment": self.environment},
        )

    def record_output_bytes(self, output_bytes: int) -> None:
        """Record final output GeoParquet byte size."""
        self._output_bytes_gauge.set(
            int(output_bytes),
            attributes={"environment": self.environment},
        )

    def record_partial_failure(self, source_agency: str, *, reason: str = "error") -> None:
        """Increment the partial failure counter for a source agency."""
        self._partial_failures_counter.add(
            1,
            attributes={
                "source_agency": source_agency,
                "reason": reason,
                "environment": self.environment,
            },
        )

    def shutdown(self) -> None:
        """Flush and shut down configured OTel providers without raising on export failures."""
        for provider_name, provider in (
            ("tracer", self._tracer_provider),
            ("meter", self._meter_provider),
        ):
            force_flush = getattr(provider, "force_flush", None)
            if callable(force_flush):
                try:
                    force_flush()
                except Exception as exc:  # pragma: no cover - defensive flush guard
                    logger.warning("Failed to flush OTel %s provider: %s", provider_name, exc)

            shutdown_fn = getattr(provider, "shutdown", None)
            if callable(shutdown_fn):
                try:
                    shutdown_fn()
                except Exception as exc:  # pragma: no cover - defensive shutdown guard
                    logger.warning("Failed to shut down OTel %s provider: %s", provider_name, exc)


def build_inventory_manifest(
    gdf: gpd.GeoDataFrame,
    source_statuses: dict[str, str],
    output_s3_uri: str,
    output_bytes: int,
    sha256_hex: str,
) -> dict[str, Any]:
    """Build a structured JSON-serializable inventory manifest from the output GeoDataFrame."""
    by_country: dict[str, int] = {}
    by_category: dict[str, int] = {}
    by_source_agency: dict[str, int] = {}
    breakdown: list[dict[str, Any]] = []

    if not gdf.empty:
        grouped_counts: dict[tuple[str, str, str], int] = {}
        for country_raw, category_raw, agency_raw in zip(
            gdf["country_code"].tolist(),
            gdf["category"].tolist(),
            gdf["source_agency"].tolist(),
            strict=True,
        ):
            key = (str(country_raw), str(category_raw), str(agency_raw))
            grouped_counts[key] = grouped_counts.get(key, 0) + 1

        for (country, category, agency), count in sorted(grouped_counts.items()):
            by_country[country] = by_country.get(country, 0) + count
            by_category[category] = by_category.get(category, 0) + count
            by_source_agency[agency] = by_source_agency.get(agency, 0) + count
            breakdown.append(
                {
                    "country_code": country,
                    "category": category,
                    "source_agency": agency,
                    "row_count": count,
                }
            )

    sorted_statuses = dict(sorted(source_statuses.items()))
    failed_sources = sorted(k for k, v in sorted_statuses.items() if v == "failed")
    retained_baseline_sources = sorted(
        k for k, v in sorted_statuses.items() if v == "retained_baseline"
    )
    partial_failure_count = sum(
        1 for status in sorted_statuses.values() if status in _PARTIAL_FAILURE_STATUSES
    )

    return {
        "schema_version": "1.0",
        "generated_at": datetime.now(UTC).isoformat(),
        "output_s3_uri": output_s3_uri,
        "output_bytes": int(output_bytes),
        "sha256_hex": sha256_hex,
        "total_rows": int(len(gdf)),
        "counts": {
            "by_country": dict(sorted(by_country.items())),
            "by_category": dict(sorted(by_category.items())),
            "by_source_agency": dict(sorted(by_source_agency.items())),
            "breakdown": breakdown,
        },
        "source_statuses": sorted_statuses,
        "partial_failure_count": partial_failure_count,
        "failed_sources": failed_sources,
        "retained_baseline_sources": retained_baseline_sources,
        "has_partial_failures": partial_failure_count > 0,
    }


def _build_cloudwatch_metric_data(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    metric_data: list[dict[str, Any]] = [
        {
            "MetricName": "TotalRows",
            "Value": float(manifest.get("total_rows", 0)),
            "Unit": "Count",
        },
        {
            "MetricName": "OutputBytes",
            "Value": float(manifest.get("output_bytes", 0)),
            "Unit": "Bytes",
        },
        {
            "MetricName": "PartialFailures",
            "Value": float(manifest.get("partial_failure_count", 0)),
            "Unit": "Count",
        },
    ]

    counts = manifest.get("counts", {})
    by_source_agency = counts.get("by_source_agency", {})
    for agency, count in sorted(by_source_agency.items()):
        metric_data.append(
            {
                "MetricName": "SourceRows",
                "Dimensions": [{"Name": "SourceAgency", "Value": str(agency)}],
                "Value": float(count),
                "Unit": "Count",
            }
        )

    by_country = counts.get("by_country", {})
    for country, count in sorted(by_country.items()):
        metric_data.append(
            {
                "MetricName": "CountryRows",
                "Dimensions": [{"Name": "CountryCode", "Value": str(country)}],
                "Value": float(count),
                "Unit": "Count",
            }
        )

    return metric_data


def publish_inventory_and_metrics(
    manifest: dict[str, Any],
    telemetry_s3_uri: str,
    s3_client: Any | None = None,
    cw_client: Any | None = None,
) -> None:
    """Publish the JSON inventory manifest to S3 (no ACLs) and optionally CloudWatch metrics."""
    bucket, key = _parse_s3_object_uri(telemetry_s3_uri)
    s3 = s3_client if s3_client is not None else boto3.client("s3")

    payload = json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=payload,
        ContentType="application/json",
    )

    if cw_client is not None:
        metric_data = _build_cloudwatch_metric_data(manifest)
        for idx in range(0, len(metric_data), _CLOUDWATCH_BATCH_SIZE):
            batch = metric_data[idx : idx + _CLOUDWATCH_BATCH_SIZE]
            cw_client.put_metric_data(
                Namespace=CLOUDWATCH_NAMESPACE,
                MetricData=batch,
            )
