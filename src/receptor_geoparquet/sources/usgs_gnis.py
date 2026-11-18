"""USGS Geographic Names Information System (GNIS) populated places normalizer."""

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
    parse_float,
    records_to_receptor_frame,
    resolve_column,
    resolve_input_file,
)

SOURCE_AGENCY = "USGS_GNIS"
DEFAULT_USGS_GNIS_URL = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/GeographicNames/DomesticNames/"
    "DomesticNames_National_Text.zip"
)
_TEXT_SUFFIXES = (".txt", ".csv", ".tsv", ".psv")
_ALLOWED_FEATURE_CLASSES = frozenset({"POPULATED PLACE"})


def _read_gnis_table(file_path: Path) -> pd.DataFrame:
    with file_path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        header_line = fh.readline()
    sep = "|" if "|" in header_line else ("\t" if "\t" in header_line else ",")
    return pd.read_csv(
        file_path,
        sep=sep,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig",
    )


def parse_usgs_gnis_file(path: Path) -> gpd.GeoDataFrame:
    """Parse a local USGS GNIS DomesticNames text/zip file into community receptors."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        table_path = resolve_input_file(path, Path(tmp_dir), suffixes=_TEXT_SUFFIXES)
        df = _read_gnis_table(table_path)

    if df.empty:
        return empty_receptor_frame()

    id_col = resolve_column(df.columns, "FEATURE_ID", "feature_id")
    name_col = resolve_column(df.columns, "FEATURE_NAME", "feature_name")
    class_col = resolve_column(df.columns, "FEATURE_CLASS", "feature_class")
    state_col = resolve_column(df.columns, "STATE_ALPHA", "state_alpha", "state_code")
    lat_col = resolve_column(df.columns, "PRIM_LAT_DEC", "prim_lat_dec", "latitude")
    lon_col = resolve_column(df.columns, "PRIM_LONG_DEC", "prim_long_dec", "longitude")
    county_col = resolve_column(df.columns, "COUNTY_NAME", "county_name")

    if (
        id_col is None
        or name_col is None
        or state_col is None
        or lat_col is None
        or lon_col is None
    ):
        raise ValueError(
            "USGS GNIS dataset must contain FEATURE_ID, FEATURE_NAME, STATE_ALPHA, "
            "PRIM_LAT_DEC, and PRIM_LONG_DEC columns"
        )

    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        feature_class = clean_text(row[class_col]) if class_col is not None else "Populated Place"
        if feature_class is None or feature_class.upper() not in _ALLOWED_FEATURE_CLASSES:
            continue

        feature_id = clean_text(row[id_col])
        name = clean_text(row[name_col])
        state_code = clean_text(row[state_col])
        lat = parse_float(row[lat_col])
        lon = parse_float(row[lon_col])
        if (
            feature_id is None
            or name is None
            or state_code is None
            or lat is None
            or lon is None
            or not (-90.0 <= lat <= 90.0)
            or not (-180.0 <= lon <= 180.0)
            or (lat == 0.0 and lon == 0.0)
        ):
            continue

        state_upper = state_code.upper()
        county_name = clean_text(row[county_col]) if county_col is not None else None
        records.append(
            {
                "external_source_id": build_external_source_id(
                    "US", state_upper, SOURCE_AGENCY, feature_id
                ),
                "country_code": "US",
                "state_code": state_upper,
                "category": "community",
                "name": name,
                "name_es": None,
                "source_agency": SOURCE_AGENCY,
                "geometry": Point(lon, lat),
                "metadata_json": build_metadata(
                    {
                        "feature_id": feature_id,
                        "feature_class": feature_class,
                        "county_name": county_name,
                    }
                ),
            }
        )

    return records_to_receptor_frame(records)


def load_usgs_gnis(
    config: PipelineConfig,
    work_dir: Path,
    *,
    url: str = DEFAULT_USGS_GNIS_URL,
) -> gpd.GeoDataFrame:
    """Fetch and normalize USGS GNIS populated places."""
    if "US" not in config.countries:
        return empty_receptor_frame()

    dest_path = work_dir / "usgs_gnis" / "DomesticNames_National_Text.zip"
    fetch_https_file(
        url,
        dest_path,
        timeout_s=config.http_timeout_s,
        max_bytes=config.max_download_bytes,
    )
    return parse_usgs_gnis_file(dest_path)
