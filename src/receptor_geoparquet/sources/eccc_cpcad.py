"""ECCC Canadian Protected and Conserved Areas Database (CPCAD) normalizer."""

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
    normalize_ca_province,
    read_vector_or_zip,
    resolve_column,
)

SOURCE_AGENCY = "ECCC_CPCAD"


def parse_eccc_cpcad_file(path: Path) -> gpd.GeoDataFrame:
    """Parse a local ECCC CPCAD vector file into Canadian protected_area receptors."""
    raw = read_vector_or_zip(path)
    if raw.empty:
        return empty_receptor_frame()

    id_col = resolve_column(
        raw.columns, "PARENT_ID", "CPCAD_ID", "BIOME_ID", "SITE_ID", "OBJECTID", "ID"
    )
    name_col = resolve_column(raw.columns, "NAME_E", "NAME_ENG", "NAME", "SITE_NAME", "NOM_F")
    prov_col = resolve_column(
        raw.columns, "LOC_E", "LOC", "PROVINCE", "PROV_TERR", "JURISDICTION", "PR", "STATE_CODE"
    )
    iucn_col = resolve_column(raw.columns, "IUCN_CAT", "IUCN")
    type_col = resolve_column(raw.columns, "TYPE_E", "DESIGNATION", "TYPE")

    if name_col is None:
        raise ValueError("ECCC CPCAD dataset must contain a NAME_E / NAME column")

    records: list[dict[str, Any]] = []
    for idx, row in raw.iterrows():
        name = clean_text(row[name_col])
        if name is None or row.geometry is None or row.geometry.is_empty:
            continue

        prov_raw = row[prov_col] if prov_col is not None else None
        state_code = normalize_ca_province(prov_raw) or "CA"
        cpcad_id = clean_text(row[id_col]) if id_col is not None else None
        feature_key = cpcad_id or f"{name}_{idx}"

        records.append(
            {
                "external_source_id": build_external_source_id(
                    "CA", state_code, SOURCE_AGENCY, feature_key
                ),
                "country_code": "CA",
                "state_code": state_code,
                "category": "protected_area",
                "name": name,
                "name_es": None,
                "source_agency": SOURCE_AGENCY,
                "geometry": row.geometry,
                "metadata_json": build_metadata(
                    {
                        "parent_id": cpcad_id,
                        "iucn_cat": clean_text(row[iucn_col]) if iucn_col is not None else None,
                        "type_e": clean_text(row[type_col]) if type_col is not None else None,
                    }
                ),
            }
        )

    if not records:
        return empty_receptor_frame()

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=raw.crs)
    return validate_receptor_frame(gdf)


def load_eccc_cpcad(
    config: PipelineConfig,
    work_dir: Path,
    s3_client: Any | None = None,
) -> gpd.GeoDataFrame:
    """Download S3-staged ECCC CPCAD files and normalize Canadian protected-area receptors."""
    return load_s3_files(
        config,
        work_dir,
        source_key="eccc_cpcad",
        country_code="CA",
        suffixes=VECTOR_SUFFIXES,
        parser=parse_eccc_cpcad_file,
        s3_client=s3_client,
    )
