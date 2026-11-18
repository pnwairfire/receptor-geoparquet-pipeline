"""HIFLD (Homeland Infrastructure Foundation-Level Data) US facilities normalizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.geometry import Point

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.schemas import (
    ReceptorCategory,
    build_external_source_id,
    validate_receptor_frame,
)
from receptor_geoparquet.sources._common import (
    ALL_DATA_SUFFIXES,
    US_STATE_FIPS,
    build_metadata,
    clean_text,
    empty_receptor_frame,
    load_s3_files,
    parse_float,
    read_tabular_or_vector,
    resolve_column,
)

SOURCE_AGENCY = "HIFLD"
_ALLOWED_CATEGORY_MAP: dict[str, ReceptorCategory] = {
    "hospital": "hospital",
    "school": "school",
    "airport": "airport",
}


def _infer_category_from_filename(path: Path) -> ReceptorCategory | None:
    stem = path.stem.lower()
    if "hospital" in stem or "health" in stem:
        return "hospital"
    if "school" in stem or "educ" in stem:
        return "school"
    if "airport" in stem or "heliport" in stem or "runway" in stem:
        return "airport"
    return None


def _normalize_hifld_category(raw_value: str | None) -> ReceptorCategory | None:
    if raw_value is None:
        return None
    lower = raw_value.lower()
    if lower in _ALLOWED_CATEGORY_MAP:
        return _ALLOWED_CATEGORY_MAP[lower]
    if "hospital" in lower or "medical" in lower or "clinic" in lower:
        return "hospital"
    if "school" in lower or "college" in lower or "university" in lower:
        return "school"
    if "airport" in lower or "airfield" in lower:
        return "airport"
    return None


def _resolve_us_state(raw_state: str | None, raw_fips: str | None) -> str:
    if raw_state is not None:
        cleaned = raw_state.strip().upper()
        if cleaned.startswith("US-") and len(cleaned) > 3:
            cleaned = cleaned[3:]
        if cleaned.isdigit():
            mapped = US_STATE_FIPS.get(cleaned.zfill(2))
            if mapped is not None:
                return mapped
        if cleaned:
            return cleaned[:16]
    if raw_fips is not None:
        mapped = US_STATE_FIPS.get(raw_fips.strip().zfill(2))
        if mapped is not None:
            return mapped
    return "US"


def parse_hifld_file(
    path: Path,
    *,
    category: ReceptorCategory | None = None,
) -> gpd.GeoDataFrame:
    """Parse a local HIFLD CSV or vector file into hospital, school, or airport receptors."""
    raw = read_tabular_or_vector(path)
    if raw.empty:
        return empty_receptor_frame()

    is_vector = isinstance(raw, gpd.GeoDataFrame)
    id_col = resolve_column(
        raw.columns,
        "ID",
        "OBJECTID",
        "FACILITY_ID",
        "NCESSCH",
        "LOCID",
        "FAA_ID",
        "GLOBALID",
    )
    name_col = resolve_column(
        raw.columns,
        "NAME",
        "FACILITY_NAME",
        "SCH_NAME",
        "AIRPORT_NAME",
        "FAC_NAME",
    )
    state_col = resolve_column(raw.columns, "STATE", "STATE_ABBR", "ST_ABBR", "ST")
    fips_col = resolve_column(raw.columns, "STATEFP", "STATE_FIPS", "STFIPS")
    cat_col = resolve_column(raw.columns, "category", "FACILITY_TYPE", "NAICS_DESC", "TYPE")
    city_col = resolve_column(raw.columns, "CITY", "MCITY", "MUNICIPALITY")
    lat_col = resolve_column(raw.columns, "LATITUDE", "LAT", "Y")
    lon_col = resolve_column(raw.columns, "LONGITUDE", "LON", "LONG", "X")

    if name_col is None:
        raise ValueError("HIFLD dataset must contain a NAME column")
    if not is_vector and (lat_col is None or lon_col is None):
        raise ValueError("HIFLD tabular dataset must contain LATITUDE and LONGITUDE columns")

    file_category = category if category is not None else _infer_category_from_filename(path)
    records: list[dict[str, Any]] = []

    for idx, row in raw.iterrows():
        name = clean_text(row[name_col])
        if name is None:
            continue

        row_cat_raw = clean_text(row[cat_col]) if cat_col is not None else None
        resolved_cat = category or _normalize_hifld_category(row_cat_raw) or file_category
        if resolved_cat is None:
            continue

        if is_vector:
            geom = row.geometry
            if geom is None or geom.is_empty:
                continue
        else:
            lat = parse_float(row[lat_col]) if lat_col is not None else None
            lon = parse_float(row[lon_col]) if lon_col is not None else None
            if (
                lat is None
                or lon is None
                or not (-90.0 <= lat <= 90.0)
                or not (-180.0 <= lon <= 180.0)
            ):
                continue
            geom = Point(lon, lat)

        state_code = _resolve_us_state(
            clean_text(row[state_col]) if state_col is not None else None,
            clean_text(row[fips_col]) if fips_col is not None else None,
        )
        raw_id = clean_text(row[id_col]) if id_col is not None else None
        feature_key = raw_id or f"{name}_{idx}"

        records.append(
            {
                "external_source_id": build_external_source_id(
                    "US", state_code, SOURCE_AGENCY, feature_key
                ),
                "country_code": "US",
                "state_code": state_code,
                "category": resolved_cat,
                "name": name,
                "name_es": None,
                "source_agency": SOURCE_AGENCY,
                "geometry": geom,
                "metadata_json": build_metadata(
                    {
                        "hifld_id": raw_id,
                        "facility_type": row_cat_raw,
                        "city": clean_text(row[city_col]) if city_col is not None else None,
                    }
                ),
            }
        )

    if not records:
        return empty_receptor_frame()

    crs = raw.crs if isinstance(raw, gpd.GeoDataFrame) and raw.crs is not None else "EPSG:4326"
    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    return validate_receptor_frame(gdf)


def load_hifld(
    config: PipelineConfig,
    work_dir: Path,
    s3_client: Any | None = None,
) -> gpd.GeoDataFrame:
    """Download S3-staged HIFLD datasets and normalize US hospital/school/airport receptors."""
    return load_s3_files(
        config,
        work_dir,
        source_key="hifld",
        country_code="US",
        suffixes=ALL_DATA_SUFFIXES,
        parser=parse_hifld_file,
        s3_client=s3_client,
    )
