"""USFS Class I Federal Areas protected-area normalizer."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import geopandas as gpd

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.fetchers.http import fetch_https_file
from receptor_geoparquet.schemas import build_external_source_id, validate_receptor_frame
from receptor_geoparquet.sources._common import (
    build_metadata,
    clean_text,
    empty_receptor_frame,
    resolve_column,
    resolve_input_file,
)

SOURCE_AGENCY = "USFS_CLASS_I"
DEFAULT_USFS_CLASS1_URL = (
    "https://services.arcgis.com/cJ9YHowT8TU7DUyn/arcgis/rest/services/"
    "Mandatory_Class1_Federal_Areas/FeatureServer/0/query"
    "?where=1%3D1&outFields=OBJECTID,NAME,STATE,AGENCY,ID,EPAREGION,Visibility,Area_acres&f=geojson"
)
_VECTOR_SUFFIXES = (".shp", ".gpkg", ".geojson", ".fgb")


def parse_usfs_class1_file(path: Path) -> gpd.GeoDataFrame:
    """Parse a local USFS Class I vector/zip dataset into protected_area receptors."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        vector_path = resolve_input_file(path, Path(tmp_dir), suffixes=_VECTOR_SUFFIXES)
        raw = gpd.read_file(vector_path)

    if raw.empty:
        return empty_receptor_frame()
    if raw.crs is None:
        raw = raw.set_crs("EPSG:4326")

    name_col = resolve_column(raw.columns, "NAME", "WILDERNESS", "AREA_NAME", "UNIT_NAME")
    id_col = resolve_column(raw.columns, "CLASS1_ID", "WILD_ID", "OBJECTID", "FID", "ID")
    state_col = resolve_column(raw.columns, "STATE", "STATE_ABBR", "STATE_ALPHA", "STATES")
    agency_col = resolve_column(raw.columns, "AGENCY", "ADMIN_AGENCY", "MANAGING_AGENCY")

    if name_col is None:
        raise ValueError("USFS Class I dataset must contain a NAME column")

    records: list[dict[str, Any]] = []
    for idx, row in raw.iterrows():
        name = clean_text(row[name_col])
        if name is None or row.geometry is None or row.geometry.is_empty:
            continue

        raw_state = clean_text(row[state_col]) if state_col is not None else None
        # Multi-state areas may be comma-delimited (e.g. "ID,MT"); take primary or fallback "US"
        if raw_state is not None:
            state_code = raw_state.split(",")[0].strip().upper()[:16] or "US"
        else:
            state_code = "US"

        feature_key = clean_text(row[id_col]) if id_col is not None else None
        if feature_key is None:
            feature_key = f"{name}_{idx}"

        managing_agency = clean_text(row[agency_col]) if agency_col is not None else None
        records.append(
            {
                "external_source_id": build_external_source_id(
                    "US", state_code, SOURCE_AGENCY, feature_key
                ),
                "country_code": "US",
                "state_code": state_code,
                "category": "protected_area",
                "name": name,
                "name_es": None,
                "source_agency": SOURCE_AGENCY,
                "geometry": row.geometry,
                "metadata_json": build_metadata(
                    {
                        "class1_id": feature_key,
                        "managing_agency": managing_agency,
                    }
                ),
            }
        )

    if not records:
        return empty_receptor_frame()

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=raw.crs)
    return validate_receptor_frame(gdf)


def load_usfs_class1(
    config: PipelineConfig,
    work_dir: Path,
    *,
    url: str = DEFAULT_USFS_CLASS1_URL,
) -> gpd.GeoDataFrame:
    """Fetch and normalize USFS Class I protected areas."""
    if "US" not in config.countries:
        return empty_receptor_frame()

    dest_path = work_dir / "usfs_class1" / "epa_oaqps_class1_areas.geojson"
    fetch_https_file(
        url,
        dest_path,
        timeout_s=config.http_timeout_s,
        max_bytes=config.max_download_bytes,
    )
    return parse_usfs_class1_file(dest_path)
