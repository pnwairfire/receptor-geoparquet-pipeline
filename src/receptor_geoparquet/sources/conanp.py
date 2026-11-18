"""Mexican CONANP (Áreas Naturales Protegidas) protected-area normalizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.schemas import build_external_source_id, validate_receptor_frame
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

SOURCE_AGENCY = "CONANP"


def parse_conanp_file(path: Path) -> gpd.GeoDataFrame:
    """Parse a local CONANP vector file into MX protected_area receptors."""
    raw = read_vector_or_zip(path)
    if raw.empty:
        return empty_receptor_frame()

    id_col = resolve_column(raw.columns, "ID_ANP", "ANP_ID", "CLAVE", "OBJECTID", "ID")
    name_col = resolve_column(raw.columns, "NOMBRE", "NOM_ANP", "NAME")
    name_es_col = resolve_column(raw.columns, "NAME_ES", "NOMBRE", "NOM_ANP")
    state_col = resolve_column(
        raw.columns, "ESTADOS", "ESTADO", "ENTIDAD", "CVE_ENT", "STATE_CODE"
    )
    cat_col = resolve_column(raw.columns, "CAT_MANEJO", "CATEGORIA", "CATEGORY")
    region_col = resolve_column(raw.columns, "REGION")

    if name_col is None:
        raise ValueError("CONANP dataset must contain a NOMBRE / NAME column")

    records: list[dict[str, Any]] = []
    for idx, row in raw.iterrows():
        name = clean_text(row[name_col])
        if name is None or row.geometry is None or row.geometry.is_empty:
            continue

        state_code = normalize_mx_state(row[state_col] if state_col is not None else None)
        anp_id = clean_text(row[id_col]) if id_col is not None else None
        feature_key = anp_id or f"{name}_{idx}"
        name_es = clean_text(row[name_es_col]) if name_es_col is not None else name

        records.append(
            {
                "external_source_id": build_external_source_id(
                    "MX", state_code, SOURCE_AGENCY, feature_key
                ),
                "country_code": "MX",
                "state_code": state_code,
                "category": "protected_area",
                "name": name,
                "name_es": name_es or name,
                "source_agency": SOURCE_AGENCY,
                "geometry": row.geometry,
                "metadata_json": build_metadata(
                    {
                        "id_anp": anp_id,
                        "cat_manejo": clean_text(row[cat_col]) if cat_col is not None else None,
                        "region": clean_text(row[region_col]) if region_col is not None else None,
                    }
                ),
            }
        )

    if not records:
        return empty_receptor_frame()

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=raw.crs)
    return validate_receptor_frame(gdf)


def load_conanp(
    config: PipelineConfig,
    work_dir: Path,
    s3_client: Any | None = None,
) -> gpd.GeoDataFrame:
    """Download S3-staged CONANP files and normalize Mexican protected-area receptors."""
    return load_s3_files(
        config,
        work_dir,
        source_key="conanp",
        country_code="MX",
        suffixes=VECTOR_SUFFIXES,
        parser=parse_conanp_file,
        s3_client=s3_client,
    )
