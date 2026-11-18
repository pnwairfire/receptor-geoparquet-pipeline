"""Statistics Canada Open Database of Healthcare Facilities (ODHF) normalizer."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.fetchers.http import fetch_https_file
from receptor_geoparquet.schemas import build_external_source_id
from receptor_geoparquet.sources._common import (
    build_metadata,
    clean_text,
    empty_receptor_frame,
    normalize_ca_province,
    parse_float,
    records_to_receptor_frame,
    resolve_column,
    resolve_input_file,
)

SOURCE_AGENCY = "STATCAN_ODHF"
DEFAULT_STATCAN_ODHF_URL = "https://www150.statcan.gc.ca/n1/pub/13-26-0002/2020001/ODHF_v1.1.zip"
_CSV_SUFFIXES = (".csv", ".txt")


def parse_statcan_odhf_file(path: Path) -> gpd.GeoDataFrame:
    """Parse a local StatCan ODHF CSV/zip file into hospital receptors."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = resolve_input_file(path, Path(tmp_dir), suffixes=_CSV_SUFFIXES)
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")

    if df.empty:
        return empty_receptor_frame()

    id_col = resolve_column(df.columns, "ODHF_ID", "index", "id", "source_facility_type_id")
    name_col = resolve_column(df.columns, "facility_name", "Facility_Name", "name")
    type_col = resolve_column(df.columns, "odhf_facility_type", "facility_type", "type")
    prov_col = resolve_column(df.columns, "province", "prov_terr", "Prov_Terr", "PR")
    city_col = resolve_column(df.columns, "city", "CSDname", "municipality")
    lat_col = resolve_column(df.columns, "latitude", "lat")
    lon_col = resolve_column(df.columns, "longitude", "lon", "long")

    if name_col is None or prov_col is None or lat_col is None or lon_col is None:
        raise ValueError(
            "StatCan ODHF dataset must contain facility_name, province, latitude, and longitude"
        )

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        name = clean_text(row[name_col])
        state_code = normalize_ca_province(row[prov_col])
        lat = parse_float(row[lat_col])
        lon = parse_float(row[lon_col])
        if (
            name is None
            or state_code is None
            or lat is None
            or lon is None
            or not (-90.0 <= lat <= 90.0)
            or not (-180.0 <= lon <= 180.0)
        ):
            continue

        odhf_id = clean_text(row[id_col]) if id_col is not None else None
        feature_key = odhf_id or f"{name}_{idx}"

        records.append(
            {
                "external_source_id": build_external_source_id(
                    "CA", state_code, SOURCE_AGENCY, feature_key
                ),
                "country_code": "CA",
                "state_code": state_code,
                "category": "hospital",
                "name": name,
                "name_es": None,
                "source_agency": SOURCE_AGENCY,
                "geometry": Point(lon, lat),
                "metadata_json": build_metadata(
                    {
                        "odhf_id": odhf_id,
                        "odhf_facility_type": (
                            clean_text(row[type_col]) if type_col is not None else None
                        ),
                        "city": clean_text(row[city_col]) if city_col is not None else None,
                    }
                ),
            }
        )

    return records_to_receptor_frame(records)


def load_statcan_odhf(
    config: PipelineConfig,
    work_dir: Path,
    *,
    url: str = DEFAULT_STATCAN_ODHF_URL,
) -> gpd.GeoDataFrame:
    """Fetch and normalize StatCan ODHF healthcare facilities."""
    if "CA" not in config.countries:
        return empty_receptor_frame()

    dest_path = work_dir / "statcan_odhf" / "ODHF.zip"
    fetch_https_file(
        url,
        dest_path,
        timeout_s=config.http_timeout_s,
        max_bytes=config.max_download_bytes,
    )
    return parse_statcan_odhf_file(dest_path)
