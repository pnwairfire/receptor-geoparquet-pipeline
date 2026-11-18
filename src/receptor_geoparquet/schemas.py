"""Canonical schema definitions, ID builders, and frame validation."""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Literal

import geopandas as gpd
import pandas as pd

ReceptorCategory = Literal[
    "interstate",
    "state_highway",
    "school",
    "hospital",
    "airport",
    "community",
    "protected_area",
]

CountryCode = Literal["US", "MX", "CA"]

CANONICAL_CATEGORIES: tuple[ReceptorCategory, ...] = (
    "interstate",
    "state_highway",
    "school",
    "hospital",
    "airport",
    "community",
    "protected_area",
)

ALLOWED_COUNTRIES: tuple[CountryCode, ...] = ("US", "MX", "CA")

CANONICAL_COLUMNS: tuple[str, ...] = (
    "external_source_id",
    "country_code",
    "state_code",
    "category",
    "name",
    "name_es",
    "source_agency",
    "latitude",
    "longitude",
    "geometry",
    "metadata_json",
)

REQUIRED_INPUT_COLUMNS: tuple[str, ...] = (
    "external_source_id",
    "country_code",
    "state_code",
    "category",
    "name",
    "source_agency",
    "geometry",
)

MAX_EXTERNAL_SOURCE_ID_LEN = 128
MAX_STATE_CODE_LEN = 16
MAX_NAME_LEN = 255
MAX_NAME_ES_LEN = 255
MAX_SOURCE_AGENCY_LEN = 64
_HASH_SUFFIX_LEN = 12


def _cap_identifier(raw_id: str, max_len: int = MAX_EXTERNAL_SOURCE_ID_LEN) -> str:
    """Truncate an identifier deterministically with a SHA-256 suffix when exceeding max_len."""
    if len(raw_id) <= max_len:
        return raw_id
    digest = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:_HASH_SUFFIX_LEN]
    prefix_len = max_len - 1 - _HASH_SUFFIX_LEN
    return f"{raw_id[:prefix_len]}_{digest}"


def build_external_source_id(
    country_code: str,
    state_code: str,
    agency: str,
    feature_key: str,
) -> str:
    """Build a deterministic, <=128-char composite external_source_id."""
    country = country_code.strip().upper()
    state = state_code.strip().upper()[:MAX_STATE_CODE_LEN]
    ag = agency.strip().upper()[:MAX_SOURCE_AGENCY_LEN]
    clean_key = re.sub(r"\s+", "_", feature_key.strip())
    if not country or not state or not ag or not clean_key:
        raise ValueError("country_code, state_code, agency, and feature_key must be non-empty")
    return _cap_identifier(f"{country}_{state}_{ag}_{clean_key}")


def _require_non_empty_strings(series: pd.Series, field_name: str) -> list[str]:
    values: list[str] = []
    for item in series.tolist():
        if isinstance(item, (list, tuple, dict, set)):
            raise ValueError(f"{field_name} must contain scalar string values")
        if item is None or bool(pd.isna(item)):
            raise ValueError(f"{field_name} must be non-null and non-empty")
        text = str(item).strip()
        if not text:
            raise ValueError(f"{field_name} must be non-null and non-empty")
        values.append(text)
    return values


def _normalize_optional_name(value: Any) -> str | None:
    if value is None or (not isinstance(value, (list, tuple, dict, set)) and bool(pd.isna(value))):
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:MAX_NAME_ES_LEN]


def _validate_metadata_json(value: Any) -> str:
    if isinstance(value, dict):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    if value is None or (not isinstance(value, (list, tuple, set)) and bool(pd.isna(value))):
        return "{}"
    text = str(value).strip()
    if not text:
        return "{}"
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid metadata_json value: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("metadata_json must decode to a JSON object")
    return text


def _empty_canonical_frame() -> gpd.GeoDataFrame:
    empty_data: dict[str, list[Any]] = {col: [] for col in CANONICAL_COLUMNS}
    gdf = gpd.GeoDataFrame(empty_data, geometry="geometry", crs="EPSG:4326")
    gdf["latitude"] = gdf["latitude"].astype("float64")
    gdf["longitude"] = gdf["longitude"].astype("float64")
    return gdf


def validate_receptor_frame(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Validate and normalize a receptor GeoDataFrame to the canonical EPSG:4326 schema."""
    missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in gdf.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if gdf.crs is None:
        raise ValueError("Input GeoDataFrame must have a defined CRS")

    if gdf.empty:
        return _empty_canonical_frame()

    work = gdf.copy()
    if work.crs.to_epsg() != 4326:
        work = work.to_crs("EPSG:4326")

    geom_series = work.geometry
    valid_mask = (~geom_series.isna()) & (~geom_series.is_empty) & geom_series.is_valid
    work = work.loc[valid_mask].copy()
    if work.empty:
        return _empty_canonical_frame()

    work = work.reset_index(drop=True)

    external_ids = [
        _cap_identifier(val)
        for val in _require_non_empty_strings(work["external_source_id"], "external_source_id")
    ]

    countries = [
        val.upper() for val in _require_non_empty_strings(work["country_code"], "country_code")
    ]
    bad_countries = sorted({c for c in countries if c not in ALLOWED_COUNTRIES})
    if bad_countries:
        raise ValueError(
            f"Invalid country_code value(s): {bad_countries}; expected one of {ALLOWED_COUNTRIES}"
        )

    states = [
        val.upper()[:MAX_STATE_CODE_LEN]
        for val in _require_non_empty_strings(work["state_code"], "state_code")
    ]

    categories = _require_non_empty_strings(work["category"], "category")
    bad_categories = sorted({cat for cat in categories if cat not in CANONICAL_CATEGORIES})
    if bad_categories:
        raise ValueError(
            f"Invalid category value(s): {bad_categories}; expected one of {CANONICAL_CATEGORIES}"
        )

    names = [val[:MAX_NAME_LEN] for val in _require_non_empty_strings(work["name"], "name")]

    if "name_es" in work.columns:
        names_es = [_normalize_optional_name(val) for val in work["name_es"].tolist()]
    else:
        names_es = [None] * len(work)

    agencies = [
        val[:MAX_SOURCE_AGENCY_LEN]
        for val in _require_non_empty_strings(work["source_agency"], "source_agency")
    ]

    if "metadata_json" in work.columns:
        metadata_values = [_validate_metadata_json(val) for val in work["metadata_json"].tolist()]
    else:
        metadata_values = ["{}"] * len(work)

    latitudes: list[float] = []
    longitudes: list[float] = []
    for geom in work.geometry.tolist():
        centroid = geom.centroid
        lat = float(centroid.y)
        lon = float(centroid.x)
        if not (math.isfinite(lat) and -90.0 <= lat <= 90.0):
            raise ValueError(f"Centroid latitude {lat} is outside [-90.0, 90.0]")
        if not (math.isfinite(lon) and -180.0 <= lon <= 180.0):
            raise ValueError(f"Centroid longitude {lon} is outside [-180.0, 180.0]")
        latitudes.append(lat)
        longitudes.append(lon)

    normalized = gpd.GeoDataFrame(
        {
            "external_source_id": external_ids,
            "country_code": countries,
            "state_code": states,
            "category": categories,
            "name": names,
            "name_es": names_es,
            "source_agency": agencies,
            "latitude": pd.Series(latitudes, dtype="float64"),
            "longitude": pd.Series(longitudes, dtype="float64"),
            "geometry": work.geometry.tolist(),
            "metadata_json": metadata_values,
        },
        geometry="geometry",
        crs="EPSG:4326",
    )

    normalized = normalized.drop_duplicates(
        subset=["external_source_id"], keep="first"
    ).reset_index(drop=True)
    return normalized[list(CANONICAL_COLUMNS)]
