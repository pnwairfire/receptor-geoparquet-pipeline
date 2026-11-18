"""OurAirports normalizer for Mexico and Canada airports."""

from __future__ import annotations

from collections.abc import Iterable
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
)

SOURCE_AGENCY = "OURAIRPORTS"
DEFAULT_OURAIRPORTS_URL = "https://davidmegginson.github.io/ourairports-data/airports.csv"
DEFAULT_COUNTRIES: tuple[str, ...] = ("MX", "CA")
ALLOWED_AIRPORT_TYPES = frozenset({"large_airport", "medium_airport", "small_airport"})


def _extract_state_code(iso_region: str | None, country_code: str) -> str:
    if iso_region is None:
        return country_code
    text = iso_region.strip().upper()
    if "-" in text:
        _, suffix = text.split("-", 1)
        cleaned = suffix.strip()
        if cleaned:
            return cleaned[:16]
    return text[:16] or country_code


def parse_ourairports_file(
    path: Path,
    *,
    countries: Iterable[str] = DEFAULT_COUNTRIES,
) -> gpd.GeoDataFrame:
    """Parse a local OurAirports `airports.csv` into normalized airport receptors."""
    allowed_countries = {c.strip().upper() for c in countries if clean_text(c)}
    if not allowed_countries:
        return empty_receptor_frame()

    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if df.empty:
        return empty_receptor_frame()

    id_col = resolve_column(df.columns, "id")
    ident_col = resolve_column(df.columns, "ident")
    type_col = resolve_column(df.columns, "type")
    name_col = resolve_column(df.columns, "name")
    lat_col = resolve_column(df.columns, "latitude_deg", "latitude")
    lon_col = resolve_column(df.columns, "longitude_deg", "longitude")
    country_col = resolve_column(df.columns, "iso_country", "country_code")
    region_col = resolve_column(df.columns, "iso_region", "state_code")
    municipality_col = resolve_column(df.columns, "municipality")
    iata_col = resolve_column(df.columns, "iata_code")
    gps_col = resolve_column(df.columns, "gps_code")
    elev_col = resolve_column(df.columns, "elevation_ft")

    if (
        type_col is None
        or name_col is None
        or lat_col is None
        or lon_col is None
        or country_col is None
    ):
        raise ValueError(
            "OurAirports CSV must contain type, name, latitude_deg, longitude_deg, and iso_country"
        )

    records: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        country = clean_text(row[country_col])
        if country is None:
            continue
        country_upper = country.upper()
        if country_upper not in allowed_countries:
            continue

        airport_type = clean_text(row[type_col])
        if airport_type is None or airport_type.lower() not in ALLOWED_AIRPORT_TYPES:
            continue

        name = clean_text(row[name_col])
        lat = parse_float(row[lat_col])
        lon = parse_float(row[lon_col])
        if (
            name is None
            or lat is None
            or lon is None
            or not (-90.0 <= lat <= 90.0)
            or not (-180.0 <= lon <= 180.0)
        ):
            continue

        iso_region = clean_text(row[region_col]) if region_col is not None else None
        state_code = _extract_state_code(iso_region, country_upper)

        ident = clean_text(row[ident_col]) if ident_col is not None else None
        airport_id = clean_text(row[id_col]) if id_col is not None else None
        feature_key = ident or airport_id or f"{name}_{idx}"

        records.append(
            {
                "external_source_id": build_external_source_id(
                    country_upper, state_code, SOURCE_AGENCY, feature_key
                ),
                "country_code": country_upper,
                "state_code": state_code,
                "category": "airport",
                "name": name,
                "name_es": None,
                "source_agency": SOURCE_AGENCY,
                "geometry": Point(lon, lat),
                "metadata_json": build_metadata(
                    {
                        "airport_type": airport_type.lower(),
                        "ident": ident,
                        "iata_code": clean_text(row[iata_col]) if iata_col is not None else None,
                        "gps_code": clean_text(row[gps_col]) if gps_col is not None else None,
                        "municipality": (
                            clean_text(row[municipality_col])
                            if municipality_col is not None
                            else None
                        ),
                        "elevation_ft": (
                            parse_float(row[elev_col]) if elev_col is not None else None
                        ),
                    }
                ),
            }
        )

    return records_to_receptor_frame(records)


def load_ourairports(
    config: PipelineConfig,
    work_dir: Path,
    *,
    url: str = DEFAULT_OURAIRPORTS_URL,
) -> gpd.GeoDataFrame:
    """Fetch and normalize OurAirports data for configured countries (MX and CA by default)."""
    target_countries = tuple(c for c in DEFAULT_COUNTRIES if c in config.countries)
    if not target_countries:
        return empty_receptor_frame()

    dest_path = work_dir / "ourairports" / "airports.csv"
    fetch_https_file(
        url,
        dest_path,
        timeout_s=config.http_timeout_s,
        max_bytes=config.max_download_bytes,
    )
    return parse_ourairports_file(dest_path, countries=target_countries)
