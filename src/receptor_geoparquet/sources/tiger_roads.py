"""U.S. Census TIGER/Line primary and secondary roads normalizer."""

from __future__ import annotations

import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.fetchers.http import fetch_https_file
from receptor_geoparquet.schemas import validate_receptor_frame
from receptor_geoparquet.sources._common import (
    US_STATE_FIPS,
    build_metadata,
    clean_text,
    empty_receptor_frame,
    resolve_column,
    resolve_input_file,
)
from receptor_geoparquet.transforms.roads import (
    classify_road_category,
    dissolve_and_simplify_roads,
)

SOURCE_AGENCY = "TIGER"
DEFAULT_TIGER_YEAR = 2024
_ALLOWED_RTTYPS = frozenset({"I", "U", "S"})
_VECTOR_SUFFIXES = (".shp", ".gpkg", ".geojson", ".fgb")


def tiger_prisecroads_url(state_fips: str, year: int = DEFAULT_TIGER_YEAR) -> str:
    """Build the HTTPS URL for a state-level TIGER/Line primary & secondary roads zip."""
    fips = state_fips.strip().zfill(2)
    return (
        f"https://www2.census.gov/geo/tiger/TIGER{year}/PRISECROADS/"
        f"tl_{year}_{fips}_prisecroads.zip"
    )


def parse_tiger_roads_file(
    path: Path,
    *,
    state_code: str | None = None,
    tolerance_deg: float = 0.0005,
) -> gpd.GeoDataFrame:
    """Parse a local TIGER/Line prisecroads shapefile/zip into dissolved road receptors."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        vector_path = resolve_input_file(path, Path(tmp_dir), suffixes=_VECTOR_SUFFIXES)
        raw = gpd.read_file(vector_path)

    if raw.empty:
        return empty_receptor_frame()
    if raw.crs is None:
        raw = raw.set_crs("EPSG:4326")

    rttyp_col = resolve_column(raw.columns, "RTTYP")
    fullname_col = resolve_column(raw.columns, "FULLNAME")
    statefp_col = resolve_column(raw.columns, "STATEFP")
    mtfcc_col = resolve_column(raw.columns, "MTFCC")

    if rttyp_col is None or fullname_col is None:
        raise ValueError("TIGER roads dataset must contain RTTYP and FULLNAME columns")

    records: list[dict[str, Any]] = []
    fallback_state = clean_text(state_code)

    for _, row in raw.iterrows():
        rttyp = clean_text(row[rttyp_col])
        if rttyp is None or rttyp.upper() not in _ALLOWED_RTTYPS:
            continue

        route_name = clean_text(row[fullname_col])
        if route_name is None:
            continue

        resolved_state = fallback_state
        if resolved_state is None and statefp_col is not None:
            fips_raw = clean_text(row[statefp_col])
            if fips_raw is not None:
                resolved_state = US_STATE_FIPS.get(fips_raw.zfill(2))
        if resolved_state is None:
            resolved_state = "US"

        rttyp_upper = rttyp.upper()
        mtfcc = clean_text(row[mtfcc_col]) if mtfcc_col is not None else None
        records.append(
            {
                "country_code": "US",
                "state_code": resolved_state.upper(),
                "route_name": route_name,
                "category": classify_road_category(route_name, rttyp=rttyp_upper),
                "source_agency": SOURCE_AGENCY,
                "name_es": None,
                "geometry": row.geometry,
                "metadata_json": build_metadata(
                    {
                        "route": route_name,
                        "rttyp": rttyp_upper,
                        "mtfcc": mtfcc,
                    }
                ),
            }
        )

    if not records:
        return empty_receptor_frame()

    prepared = gpd.GeoDataFrame(records, geometry="geometry", crs=raw.crs)
    return dissolve_and_simplify_roads(prepared, tolerance_deg=tolerance_deg)


def load_tiger_roads(
    config: PipelineConfig,
    work_dir: Path,
    *,
    state_fips_list: Iterable[str] | None = None,
) -> gpd.GeoDataFrame:
    """Fetch and normalize U.S. Census TIGER/Line primary and secondary roads."""
    if "US" not in config.countries:
        return empty_receptor_frame()

    source_dir = work_dir / "tiger_roads"
    source_dir.mkdir(parents=True, exist_ok=True)
    fips_codes = list(state_fips_list) if state_fips_list is not None else sorted(US_STATE_FIPS)

    frames: list[gpd.GeoDataFrame] = []
    for fips in fips_codes:
        url = tiger_prisecroads_url(fips)
        dest_zip = source_dir / f"tl_{DEFAULT_TIGER_YEAR}_{fips.zfill(2)}_prisecroads.zip"
        fetch_https_file(
            url,
            dest_zip,
            timeout_s=config.http_timeout_s,
            max_bytes=config.max_download_bytes,
        )
        parsed = parse_tiger_roads_file(
            dest_zip,
            state_code=US_STATE_FIPS.get(fips.zfill(2)),
            tolerance_deg=config.simplify_tolerance_deg,
        )
        if not parsed.empty:
            frames.append(parsed)

    if not frames:
        return empty_receptor_frame()

    combined = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True),
        geometry="geometry",
        crs="EPSG:4326",
    )
    return validate_receptor_frame(combined)
