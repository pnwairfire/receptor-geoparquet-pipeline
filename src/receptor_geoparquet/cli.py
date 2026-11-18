"""Command-line entrypoint for the receptor GeoParquet pipeline."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence

from receptor_geoparquet.builder import build_receptor_geoparquet
from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.schemas import ALLOWED_COUNTRIES, CountryCode
from receptor_geoparquet.sources import SOURCE_REGISTRY


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the ``receptor-geoparquet`` CLI."""
    parser = argparse.ArgumentParser(
        prog="receptor-geoparquet",
        description="Build and publish the trinational receptor GeoParquet archive.",
    )
    parser.add_argument(
        "--raw-s3-prefix",
        required=True,
        help="S3 prefix containing staged raw source inputs (e.g. s3://bucket/raw).",
    )
    parser.add_argument(
        "--output-s3-uri",
        required=True,
        help="Target S3 URI for the unified GeoParquet file (e.g. s3://bucket/receptors.parquet).",
    )
    parser.add_argument(
        "--countries",
        nargs="+",
        choices=list(ALLOWED_COUNTRIES),
        default=list(ALLOWED_COUNTRIES),
        help="Country codes to include (default: US MX CA).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        choices=sorted(SOURCE_REGISTRY.keys()),
        default=None,
        help="Optional subset of source names to run (default: all registered sources).",
    )
    parser.add_argument(
        "--simplify-tolerance-deg",
        type=float,
        default=0.0005,
        help="Geometry simplification tolerance in degrees (default: 0.0005).",
    )
    parser.add_argument(
        "--http-timeout-s",
        type=float,
        default=60.0,
        help="HTTP request timeout in seconds (default: 60.0).",
    )
    parser.add_argument(
        "--max-download-bytes",
        type=int,
        default=2_000_000_000,
        help="Maximum allowed download size per HTTP artifact in bytes.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build and validate locally without uploading GeoParquet or telemetry to S3.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level (default: INFO).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments, execute the receptor GeoParquet build, and print JSON summary."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    countries: list[CountryCode] = list(args.countries)
    config = PipelineConfig(
        raw_s3_prefix=args.raw_s3_prefix,
        output_s3_uri=args.output_s3_uri,
        countries=countries,
        sources=list(args.sources) if args.sources is not None else None,
        simplify_tolerance_deg=args.simplify_tolerance_deg,
        http_timeout_s=args.http_timeout_s,
        max_download_bytes=args.max_download_bytes,
    )

    result = build_receptor_geoparquet(config, dry_run=args.dry_run)
    print(json.dumps(result.manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
