"""Baseline-preserving GeoParquet builder for trinational receptor datasets."""

from __future__ import annotations

import hashlib
import logging
import tempfile
import time
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import boto3
import geopandas as gpd
import pandas as pd
from botocore.exceptions import ClientError

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.schemas import validate_receptor_frame
from receptor_geoparquet.sources import SOURCE_REGISTRY, SourceLoader
from receptor_geoparquet.telemetry import (
    TelemetryRecorder,
    build_inventory_manifest,
    default_telemetry_s3_uri,
    publish_inventory_and_metrics,
)

logger = logging.getLogger(__name__)

SOURCE_AGENCY_BY_SOURCE: dict[str, str] = {
    "tiger_roads": "TIGER",
    "usgs_gnis": "USGS_GNIS",
    "usfs_class1": "USFS_CLASS_I",
    "ourairports": "OURAIRPORTS",
    "statcan_odef": "STATCAN_ODEF",
    "statcan_odhf": "STATCAN_ODHF",
    "nrcan_cgndb": "NRCAN_CGNDB",
    "hifld": "HIFLD",
    "ssa_clues": "SSA_CLUES",
    "sep_siged": "SEP_SIGED",
    "sict_rnc": "SICT_RNC",
    "inegi_localidades": "INEGI_LOCALIDADES",
    "conanp": "CONANP",
    "nrcan_nrn": "NRCAN_NRN",
    "eccc_cpcad": "ECCC_CPCAD",
}

_MISSING_S3_ERROR_CODES = frozenset({"NoSuchKey", "404", "NotFound"})
_HASH_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class BuildResult:
    """Result summary returned by :func:`build_receptor_geoparquet`."""

    output_s3_uri: str
    total_rows: int
    source_statuses: dict[str, str]
    manifest: dict[str, Any]


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    parsed = urlsplit(s3_uri.strip())
    key = parsed.path.lstrip("/")
    if parsed.scheme != "s3" or not parsed.netloc or not key:
        raise ValueError(f"Expected a valid s3://<bucket>/<key> URI, got {s3_uri!r}")
    return parsed.netloc, key


def _load_baseline_frame(
    s3_client: Any,
    bucket: str,
    key: str,
    work_dir: Path,
) -> gpd.GeoDataFrame | None:
    try:
        response = s3_client.get_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        error_code = str(exc.response.get("Error", {}).get("Code", ""))
        status_code = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if error_code in _MISSING_S3_ERROR_CODES or status_code == 404:
            logger.info("No existing baseline found at s3://%s/%s", bucket, key)
            return None
        raise

    baseline_path = work_dir / "baseline.parquet"
    baseline_path.write_bytes(response["Body"].read())
    baseline_gdf = gpd.read_parquet(baseline_path)
    logger.info(
        "Loaded baseline GeoParquet with %d rows from s3://%s/%s",
        len(baseline_gdf),
        bucket,
        key,
    )
    return baseline_gdf


def _retain_baseline_rows(
    baseline_df: gpd.GeoDataFrame | None,
    agency: str,
) -> gpd.GeoDataFrame | None:
    if baseline_df is None or baseline_df.empty or "source_agency" not in baseline_df.columns:
        return None
    subset = baseline_df.loc[baseline_df["source_agency"] == agency]
    if subset.empty:
        return None
    return subset.copy()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _record_breakdown_metrics(
    telemetry: TelemetryRecorder,
    manifest: dict[str, Any],
    agency_statuses: dict[str, str],
) -> None:
    breakdown = manifest.get("counts", {}).get("breakdown", [])
    for entry in breakdown:
        agency = str(entry["source_agency"])
        telemetry.record_source_rows(
            str(entry["country_code"]),
            str(entry["category"]),
            agency,
            int(entry["row_count"]),
            status=agency_statuses.get(agency, "updated"),
        )


def build_receptor_geoparquet(
    config: PipelineConfig,
    *,
    dry_run: bool = False,
    s3_client: Any | None = None,
    cw_client: Any | None = None,
    telemetry: TelemetryRecorder | None = None,
    source_registry: Mapping[str, SourceLoader] | None = None,
) -> BuildResult:
    """Build and atomically publish the unified receptor GeoParquet with baseline retention."""
    registry = source_registry if source_registry is not None else SOURCE_REGISTRY
    selected_sources = list(registry.keys()) if config.sources is None else list(config.sources)
    unknown_sources = [name for name in selected_sources if name not in registry]
    if unknown_sources:
        raise ValueError(f"Unknown receptor source(s): {unknown_sources}")

    bucket, key = _parse_s3_uri(config.output_s3_uri)
    s3 = s3_client if s3_client is not None else boto3.client("s3")

    owns_telemetry = telemetry is None
    active_telemetry = telemetry if telemetry is not None else TelemetryRecorder.from_env()
    telemetry_ctx = active_telemetry if owns_telemetry else nullcontext(active_telemetry)

    started = time.monotonic()
    with telemetry_ctx:
        with active_telemetry.span(
            "receptors.build",
            attributes={"environment": active_telemetry.environment, "dry_run": dry_run},
        ):
            with tempfile.TemporaryDirectory() as tmp_dir:
                work_root = Path(tmp_dir)
                baseline_df = _load_baseline_frame(s3, bucket, key, work_root)

                frames: list[gpd.GeoDataFrame] = []
                source_statuses: dict[str, str] = {}
                agency_statuses: dict[str, str] = {}
                handled_agencies: set[str] = set()

                for source_name in selected_sources:
                    loader = registry[source_name]
                    agency = SOURCE_AGENCY_BY_SOURCE.get(source_name, source_name.upper())
                    handled_agencies.add(agency)
                    source_work_dir = work_root / source_name
                    source_work_dir.mkdir(parents=True, exist_ok=True)

                    with active_telemetry.span(
                        "receptors.source.load",
                        attributes={"source_name": source_name, "source_agency": agency},
                    ):
                        try:
                            loaded = loader(config, source_work_dir)
                            validated = validate_receptor_frame(loaded)
                        except Exception as exc:
                            logger.warning(
                                "Source %s (%s) failed: %s",
                                source_name,
                                agency,
                                exc,
                            )
                            active_telemetry.record_partial_failure(
                                agency,
                                reason=type(exc).__name__,
                            )
                            retained = _retain_baseline_rows(baseline_df, agency)
                            if retained is not None:
                                frames.append(retained)
                                source_statuses[source_name] = "retained_baseline"
                                agency_statuses[agency] = "retained_baseline"
                            else:
                                source_statuses[source_name] = "failed"
                                agency_statuses[agency] = "failed"
                        else:
                            if not validated.empty:
                                frames.append(validated)
                            source_statuses[source_name] = "updated"
                            agency_statuses[agency] = "updated"

                if (
                    baseline_df is not None
                    and not baseline_df.empty
                    and "source_agency" in baseline_df.columns
                ):
                    untouched = baseline_df.loc[
                        ~baseline_df["source_agency"].isin(handled_agencies)
                    ]
                    if not untouched.empty:
                        frames.append(untouched.copy())

                if not frames:
                    active_telemetry.record_build_duration(
                        time.monotonic() - started,
                        status="failed",
                    )
                    raise RuntimeError(
                        "Receptor build produced 0 rows and no baseline data was retained"
                    )

                combined_df = pd.concat(frames, ignore_index=True)
                combined_gdf = validate_receptor_frame(
                    gpd.GeoDataFrame(combined_df, geometry="geometry", crs="EPSG:4326")
                )
                if combined_gdf.empty:
                    active_telemetry.record_build_duration(
                        time.monotonic() - started,
                        status="failed",
                    )
                    raise RuntimeError(
                        "Receptor build produced 0 valid rows after canonical validation"
                    )

                output_path = work_root / "receptors.parquet"
                combined_gdf.to_parquet(output_path, index=False, compression="zstd")
                output_bytes = output_path.stat().st_size
                sha256_hex = _sha256_file(output_path)

                manifest = build_inventory_manifest(
                    combined_gdf,
                    source_statuses,
                    config.output_s3_uri,
                    output_bytes,
                    sha256_hex,
                )

                _record_breakdown_metrics(active_telemetry, manifest, agency_statuses)
                active_telemetry.record_output_bytes(output_bytes)
                active_telemetry.record_build_duration(
                    time.monotonic() - started,
                    status="partial_failure" if manifest["has_partial_failures"] else "success",
                )

                if not dry_run:
                    s3.upload_file(
                        str(output_path),
                        bucket,
                        key,
                        ExtraArgs={"ContentType": "application/vnd.apache.parquet"},
                    )
                    telemetry_uri = default_telemetry_s3_uri(config.output_s3_uri)
                    publish_inventory_and_metrics(
                        manifest,
                        telemetry_uri,
                        s3_client=s3,
                        cw_client=cw_client,
                    )

                return BuildResult(
                    output_s3_uri=config.output_s3_uri,
                    total_rows=int(len(combined_gdf)),
                    source_statuses=source_statuses,
                    manifest=manifest,
                )
