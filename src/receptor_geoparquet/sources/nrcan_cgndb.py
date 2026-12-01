"""Natural Resources Canada (NRCan) Canadian Geographical Names Database (CGNDB) normalizer."""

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

SOURCE_AGENCY = "NRCAN_CGNDB"
DEFAULT_NRCAN_CGNDB_URL = (
    "https://ftp.maps.canada.ca/pub/nrcan_rncan/vector/"
    "geobase_cgn_toponyme/prov_csv_eng/cgn_canada_csv_eng.zip"
)
_CSV_SUFFIXES = (".csv", ".txt")
_POPULATED_CONCISE_CODES = frozenset({"POP", "CITY", "TOWN", "VLG", "HAM", "MUN", "COM"})
_POPULATED_CATEGORIES = frozenset(
    {
        "CITY",
        "TOWN",
        "VILLAGE",
        "HAMLET",
        "COMMUNITY",
        "MUNICIPALITY",
        "POPULATED PLACE",
        "UNINCORPORATED AREA",
    }
)


def parse_nrcan_cgndb_file(path: Path) -> gpd.GeoDataFrame:
    """Parse a local NRCan CGNDB CSV/zip file into community receptors."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = resolve_input_file(path, Path(tmp_dir), suffixes=_CSV_SUFFIXES)
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")

    if df.empty:
        return empty_receptor_frame()

    key_col = resolve_column(df.columns, "CGNDB Key", "cgndb_key", "id")
    name_col = resolve_column(
        df.columns, "Geographical Name", "geographical_name", "geoname", "name"
    )
    cat_col = resolve_column(df.columns, "Generic Category", "generic_category", "generic_term")
    concise_col = resolve_column(df.columns, "Concise Code", "concise_code")
    prov_col = resolve_column(
        df.columns, "Province - Territory", "province", "prov_terr", "location"
    )
    lat_col = resolve_column(df.columns, "Latitude", "lat")
    lon_col = resolve_column(df.columns, "Longitude", "lon", "long")

    if name_col is None or prov_col is None or lat_col is None or lon_col is None:
        raise ValueError(
            "NRCan CGNDB dataset must contain Geographical Name, Province - Territory, "
            "Latitude, and Longitude"
        )

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        concise_val = clean_text(row[concise_col]) if concise_col is not None else None
        cat_val = clean_text(row[cat_col]) if cat_col is not None else None

        if concise_col is not None and concise_val is not None:
            if concise_val.upper() not in _POPULATED_CONCISE_CODES:
                continue
        elif cat_col is not None and cat_val is not None:
            if cat_val.upper() not in _POPULATED_CATEGORIES:
                continue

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

        cgndb_key = clean_text(row[key_col]) if key_col is not None else None
        feature_key = cgndb_key or f"{name}_{idx}"

        records.append(
            {
                "external_source_id": build_external_source_id(
                    "CA", state_code, SOURCE_AGENCY, feature_key
                ),
                "country_code": "CA",
                "state_code": state_code,
                "category": "community",
                "name": name,
                "name_es": None,
                "source_agency": SOURCE_AGENCY,
                "geometry": Point(lon, lat),
                "metadata_json": build_metadata(
                    {
                        "cgndb_key": cgndb_key,
                        "generic_category": cat_val,
                        "concise_code": concise_val,
                    }
                ),
            }
        )

    return records_to_receptor_frame(records)


def load_nrcan_cgndb(
    config: PipelineConfig,
    work_dir: Path,
    *,
    url: str = DEFAULT_NRCAN_CGNDB_URL,
) -> gpd.GeoDataFrame:
    """Fetch and normalize NRCan CGNDB populated places."""
    if "CA" not in config.countries:
        return empty_receptor_frame()

    dest_path = work_dir / "nrcan_cgndb" / "cgn_canada_csv_eng.zip"
    fetch_https_file(
        url,
        dest_path,
        timeout_s=config.http_timeout_s,
        max_bytes=config.max_download_bytes,
    )
    return parse_nrcan_cgndb_file(dest_path)
