"""Road classification, MultiLineString dissolve, and geometry simplification transforms."""

from __future__ import annotations

import re
from typing import Any, Literal

import geopandas as gpd
import pandas as pd
from shapely import line_merge
from shapely.geometry import GeometryCollection, LineString, MultiLineString
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from receptor_geoparquet.schemas import (
    REQUIRED_INPUT_COLUMNS,
    build_external_source_id,
    validate_receptor_frame,
)

RoadCategory = Literal["interstate", "state_highway"]

_US_INTERSTATE_RE = re.compile(r"^(?:i[-\s]?\d+|interstate\s+\d+)\b", re.IGNORECASE)
_MX_CUOTA_RE = re.compile(r"\b(?:mex|mx)[-\s]?\d+d\b", re.IGNORECASE)
_CA_FREEWAY_RE = re.compile(
    r"\b(?:trans[-\s]?canada|autoroute|on[-\s]?4\d{2})\b",
    re.IGNORECASE,
)

_INTERSTATE_CLASSES = frozenset(
    {
        "interstate",
        "freeway",
        "motorway",
        "autoroute",
        "autopista",
        "cuota",
        "trans-canada",
        "trans_canada",
    }
)

_REQUIRED_ROAD_COLUMNS: tuple[str, ...] = (
    "country_code",
    "state_code",
    "route_name",
    "category",
    "source_agency",
    "geometry",
)


def classify_road_category(
    route_name: str,
    *,
    rttyp: str | None = None,
    road_class: str | None = None,
) -> RoadCategory:
    """Classify a US, Mexican, or Canadian highway route into interstate or state_highway."""
    if rttyp is not None and rttyp.strip().upper() == "I":
        return "interstate"

    if road_class is not None:
        normalized_class = road_class.strip().lower()
        if normalized_class in _INTERSTATE_CLASSES or any(
            token in normalized_class
            for token in (
                "freeway",
                "interstate",
                "autoroute",
                "autopista",
                "trans-canada",
                "trans canada",
            )
        ):
            return "interstate"

    route = route_name.strip()
    if (
        _US_INTERSTATE_RE.search(route)
        or _MX_CUOTA_RE.search(route)
        or _CA_FREEWAY_RE.search(route)
    ):
        return "interstate"

    return "state_highway"


def _to_multilinestring(geom: BaseGeometry | None) -> MultiLineString | None:
    """Normalize a linear or collection geometry into a non-empty MultiLineString."""
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, LineString):
        return MultiLineString([geom])
    if isinstance(geom, MultiLineString):
        parts = [part for part in geom.geoms if not part.is_empty]
        return MultiLineString(parts) if parts else None
    if isinstance(geom, GeometryCollection):
        parts: list[LineString] = []
        for member in geom.geoms:
            if isinstance(member, LineString) and not member.is_empty:
                parts.append(member)
            elif isinstance(member, MultiLineString):
                parts.extend(part for part in member.geoms if not part.is_empty)
        return MultiLineString(parts) if parts else None
    return None


def _clean_optional_text(value: Any) -> str | None:
    if value is None or (not isinstance(value, (list, tuple, dict, set)) and bool(pd.isna(value))):
        return None
    text = str(value).strip()
    return text or None


def _require_group_texts(
    series: pd.Series,
    field_name: str,
    *,
    upper: bool = False,
) -> list[str]:
    values: list[str] = []
    for item in series.tolist():
        if isinstance(item, (list, tuple, dict, set)):
            raise ValueError(f"{field_name} must contain scalar string values")
        cleaned = _clean_optional_text(item)
        if cleaned is None:
            raise ValueError(f"{field_name} must be non-null and non-empty")
        values.append(cleaned.upper() if upper else cleaned)
    return values


def _first_non_empty(series: pd.Series) -> str | None:
    for item in series.tolist():
        cleaned = _clean_optional_text(item)
        if cleaned is not None:
            return cleaned
    return None


def _empty_roads_frame() -> gpd.GeoDataFrame:
    empty_data: dict[str, list[Any]] = {col: [] for col in REQUIRED_INPUT_COLUMNS}
    empty_gdf = gpd.GeoDataFrame(empty_data, geometry="geometry", crs="EPSG:4326")
    return validate_receptor_frame(empty_gdf)


def dissolve_and_simplify_roads(
    gdf: gpd.GeoDataFrame,
    *,
    tolerance_deg: float = 0.0005,
) -> gpd.GeoDataFrame:
    """Dissolve road segments into simplified MultiLineString corridors and validate schema."""
    if tolerance_deg < 0.0:
        raise ValueError("tolerance_deg must be non-negative")

    missing = [col for col in _REQUIRED_ROAD_COLUMNS if col not in gdf.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if gdf.crs is None:
        raise ValueError("Input GeoDataFrame must have a defined CRS")

    if gdf.empty:
        return _empty_roads_frame()

    work = gdf.copy()
    if work.crs is not None and work.crs.to_epsg() != 4326:
        work = work.to_crs("EPSG:4326")

    geom_series = work.geometry
    valid_geom = (~geom_series.isna()) & (~geom_series.is_empty) & geom_series.is_valid
    work = work.loc[valid_geom].copy()
    if work.empty:
        return _empty_roads_frame()

    cleaned_routes = [_clean_optional_text(val) for val in work["route_name"].tolist()]
    work["_route_name"] = cleaned_routes
    work = work.loc[work["_route_name"].notna()].copy()
    if work.empty:
        return _empty_roads_frame()

    work["_country_code"] = _require_group_texts(work["country_code"], "country_code", upper=True)
    work["_state_code"] = _require_group_texts(work["state_code"], "state_code", upper=True)
    work["_category"] = _require_group_texts(work["category"], "category")
    work["_source_agency"] = _require_group_texts(work["source_agency"], "source_agency")

    has_name_es = "name_es" in work.columns
    has_metadata = "metadata_json" in work.columns

    records: list[dict[str, Any]] = []
    group_cols = [
        "_country_code",
        "_state_code",
        "_route_name",
        "_category",
        "_source_agency",
    ]
    for keys, group in work.groupby(group_cols, sort=False):
        country_code, state_code, route_name, category, source_agency = (
            str(keys[0]),
            str(keys[1]),
            str(keys[2]),
            str(keys[3]),
            str(keys[4]),
        )
        merged = unary_union(group.geometry.tolist())
        merged = line_merge(merged)
        multiline = _to_multilinestring(merged)
        if multiline is None:
            continue

        if tolerance_deg > 0.0:
            simplified = multiline.simplify(tolerance_deg, preserve_topology=True)
            multiline = _to_multilinestring(simplified)
            if multiline is None:
                continue

        metadata_val = _first_non_empty(group["metadata_json"]) if has_metadata else None
        records.append(
            {
                "external_source_id": build_external_source_id(
                    country_code, state_code, source_agency, route_name
                ),
                "country_code": country_code,
                "state_code": state_code,
                "category": category,
                "name": route_name,
                "name_es": _first_non_empty(group["name_es"]) if has_name_es else None,
                "source_agency": source_agency,
                "geometry": multiline,
                "metadata_json": metadata_val if metadata_val is not None else "{}",
            }
        )

    if not records:
        return _empty_roads_frame()

    dissolved = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    return validate_receptor_frame(dissolved)
