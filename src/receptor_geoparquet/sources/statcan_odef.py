"""Statistics Canada Open Database of Educational Facilities (ODEF) normalizer."""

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

SOURCE_AGENCY = "STATCAN_ODEF"
DEFAULT_STATCAN_ODEF_URL = "https://www150.statcan.gc.ca/n1/pub/13-26-0001/2020001/ODEF_v2.1.zip"
_CSV_SUFFIXES = (".csv", ".txt")


def parse_statcan_odef_file(path: Path) -> gpd.GeoDataFrame:
    """Parse a local StatCan ODEF CSV/zip file into school receptors."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = resolve_input_file(path, Path(tmp_dir), suffixes=_CSV_SUFFIXES)
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")

    if df.empty:
        return empty_receptor_frame()

    id_col = resolve_column(df.columns, "ODEF_ID", "Index", "ID", "Source_ID")
    name_col = resolve_column(df.columns, "Facility_Name", "Name", "School_Name")
    type_col = resolve_column(df.columns, "Facility_Type", "ISCED_Level", "School_Type")
    prov_col = resolve_column(df.columns, "Prov_Terr", "Province", "PR", "Prov")
    city_col = resolve_column(df.columns, "City", "CSDname", "Municipality")
    lat_col = resolve_column(df.columns, "Latitude", "Lat")
    lon_col = resolve_column(df.columns, "Longitude", "Lon", "Long")

    if name_col is None or prov_col is None or lat_col is None or lon_col is None:
        raise ValueError(
            "StatCan ODEF dataset must contain Facility_Name, Prov_Terr, Latitude, and Longitude"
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

        odef_id = clean_text(row[id_col]) if id_col is not None else None
        feature_key = odef_id or f"{name}_{idx}"

        records.append(
            {
                "external_source_id": build_external_source_id(
                    "CA", state_code, SOURCE_AGENCY, feature_key
                ),
                "country_code": "CA",
                "state_code": state_code,
                "category": "school",
                "name": name,
                "name_es": None,
                "source_agency": SOURCE_AGENCY,
                "geometry": Point(lon, lat),
                "metadata_json": build_metadata(
                    {
                        "odef_id": odef_id,
                        "facility_type": (
                            clean_text(row[type_col]) if type_col is not None else None
                        ),
                        "city": clean_text(row[city_col]) if city_col is not None else None,
                    }
                ),
            }
        )

    return records_to_receptor_frame(records)


def load_statcan_odef(
    config: PipelineConfig,
    work_dir: Path,
    *,
    url: str = DEFAULT_STATCAN_ODEF_URL,
) -> gpd.GeoDataFrame:
    """Fetch and normalize StatCan ODEF educational facilities."""
    if "CA" not in config.countries:
        return empty_receptor_frame()

    dest_path = work_dir / "statcan_odef" / "ODEF.zip"
    fetch_https_file(
        url,
        dest_path,
        timeout_s=config.http_timeout_s,
        max_bytes=config.max_download_bytes,
    )
    return parse_statcan_odef_file(dest_path)
