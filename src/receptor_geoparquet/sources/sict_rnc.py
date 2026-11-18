"""Mexican SICT Red Nacional de Caminos (RNC) highway normalizer."""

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
    normalize_mx_state,
    read_vector_or_zip,
    resolve_column,
)
from receptor_geoparquet.transforms.roads import (
    classify_road_category,
    dissolve_and_simplify_roads,
)

SOURCE_AGENCY = "SICT_RNC"


def parse_sict_rnc_file(
    path: Path,
    *,
    tolerance_deg: float = 0.0005,
) -> gpd.GeoDataFrame:
    """Parse a local SICT RNC vector file into dissolved Mexican highway receptors."""
    raw = read_vector_or_zip(path)
    if raw.empty:
        return empty_receptor_frame()

    route_col = resolve_column(
        raw.columns,
        "CODIGO",
        "RUTA",
        "ROUTE_NAME",
        "FULLNAME",
        "NOMVIAL",
        "CARRETERA",
        "NOMBRE",
        "NAME",
    )
    class_col = resolve_column(
        raw.columns,
        "TIPO_VIAL",
        "ROAD_CLASS",
        "TIPO",
        "CLASE",
        "PEAJE",
        "CUOTA",
        "ADMIN",
    )
    state_col = resolve_column(raw.columns, "ENTIDAD", "CVE_ENT", "ESTADO", "STATE_CODE")
    name_es_col = resolve_column(raw.columns, "NAME_ES", "NOMBRE", "NOMVIAL")

    if route_col is None:
        raise ValueError("SICT RNC dataset must contain a CODIGO / RUTA / NOMBRE column")

    records: list[dict[str, Any]] = []
    for _, row in raw.iterrows():
        route_name = clean_text(row[route_col])
        if route_name is None or row.geometry is None or row.geometry.is_empty:
            continue

        road_class = clean_text(row[class_col]) if class_col is not None else None
        state_code = normalize_mx_state(row[state_col] if state_col is not None else None)
        name_es = clean_text(row[name_es_col]) if name_es_col is not None else None

        records.append(
            {
                "country_code": "MX",
                "state_code": state_code,
                "route_name": route_name,
                "category": classify_road_category(route_name, road_class=road_class),
                "source_agency": SOURCE_AGENCY,
                "name_es": name_es,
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


def load_sict_rnc(
    config: PipelineConfig,
    work_dir: Path,
    s3_client: Any | None = None,
) -> gpd.GeoDataFrame:
    """Download S3-staged SICT RNC files and normalize Mexican highway receptors."""
    return load_s3_files(
        config,
        work_dir,
        source_key="sict_rnc",
        country_code="MX",
        suffixes=VECTOR_SUFFIXES,
        parser=lambda path: parse_sict_rnc_file(
            path, tolerance_deg=config.simplify_tolerance_deg
        ),
        s3_client=s3_client,
    )
