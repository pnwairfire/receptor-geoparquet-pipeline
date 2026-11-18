"""Natural Resources Canada (NRCan) National Road Network (NRN) highway normalizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.sources._common import (
    VECTOR_SUFFIXES,
    build_metadata,
    clean_text,
    empty_receptor_frame,
    load_s3_files,
    normalize_ca_province,
    read_vector_or_zip,
    resolve_column,
)
from receptor_geoparquet.transforms.roads import (
    classify_road_category,
    dissolve_and_simplify_roads,
)

SOURCE_AGENCY = "NRCAN_NRN"
_EXCLUDED_ROAD_CLASS_TOKENS = (
    "local",
    "ramp",
    "alley",
    "laneway",
    "driveway",
    "service",
    "trail",
    "resource",
    "winter",
    "strata",
)


def _is_excluded_road_class(road_class: str | None) -> bool:
    if road_class is None:
        return False
    lower = road_class.strip().lower()
    return any(token in lower for token in _EXCLUDED_ROAD_CLASS_TOKENS)


def parse_nrcan_nrn_file(
    path: Path,
    *,
    tolerance_deg: float = 0.0005,
) -> gpd.GeoDataFrame:
    """Parse a local NRCan NRN vector file into dissolved Canadian highway receptors."""
    raw = read_vector_or_zip(path)
    if raw.empty:
        return empty_receptor_frame()

    route_col = resolve_column(
        raw.columns,
        "RTENAME1EN",
        "RTENAME1FR",
        "RTENUMBER1",
        "ROUTE_NAME",
        "ROAD_NAME",
        "L_STNAME_C",
        "FULLNAME",
        "NAME",
    )
    class_col = resolve_column(raw.columns, "ROADCLASS", "ROAD_CLASS", "CLASS")
    prov_col = resolve_column(
        raw.columns, "DATASET_NAME", "PROV_TERR", "PROVINCE", "PR", "STATE_CODE"
    )

    if route_col is None:
        raise ValueError("NRCan NRN dataset must contain a RTENAME1EN / ROUTE_NAME column")

    records: list[dict[str, Any]] = []
    for _, row in raw.iterrows():
        route_name = clean_text(row[route_col])
        if route_name is None or row.geometry is None or row.geometry.is_empty:
            continue

        road_class = clean_text(row[class_col]) if class_col is not None else None
        if _is_excluded_road_class(road_class):
            continue

        prov_raw = row[prov_col] if prov_col is not None else None
        state_code = normalize_ca_province(prov_raw) or "CA"

        records.append(
            {
                "country_code": "CA",
                "state_code": state_code,
                "route_name": route_name,
                "category": classify_road_category(route_name, road_class=road_class),
                "source_agency": SOURCE_AGENCY,
                "name_es": None,
                "geometry": row.geometry,
                "metadata_json": build_metadata(
                    {
                        "route": route_name,
                        "road_class": road_class,
                    }
                ),
            }
        )

    if not records:
        return empty_receptor_frame()

    prepared = gpd.GeoDataFrame(records, geometry="geometry", crs=raw.crs)
    return dissolve_and_simplify_roads(prepared, tolerance_deg=tolerance_deg)


def load_nrcan_nrn(
    config: PipelineConfig,
    work_dir: Path,
    s3_client: Any | None = None,
) -> gpd.GeoDataFrame:
    """Download S3-staged NRCan NRN files and normalize Canadian highway receptors."""
    return load_s3_files(
        config,
        work_dir,
        source_key="nrcan_nrn",
        country_code="CA",
        suffixes=VECTOR_SUFFIXES,
        parser=lambda path: parse_nrcan_nrn_file(
            path, tolerance_deg=config.simplify_tolerance_deg
        ),
        s3_client=s3_client,
    )
