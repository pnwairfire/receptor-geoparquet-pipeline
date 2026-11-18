"""Mexican Ministry of Health (SSA) CLUES healthcare facilities normalizer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.geometry import Point

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.schemas import build_external_source_id, validate_receptor_frame
from receptor_geoparquet.sources._common import (
    ALL_DATA_SUFFIXES,
    build_metadata,
    clean_text,
    empty_receptor_frame,
    load_s3_files,
    normalize_mx_state,
    parse_float,
    read_tabular_or_vector,
    resolve_column,
)

SOURCE_AGENCY = "SSA_CLUES"


def parse_ssa_clues_file(path: Path) -> gpd.GeoDataFrame:
    """Parse a local SSA CLUES CSV or vector file into MX hospital receptors."""
    raw = read_tabular_or_vector(path)
    if raw.empty:
        return empty_receptor_frame()

    is_vector = isinstance(raw, gpd.GeoDataFrame)
    id_col = resolve_column(raw.columns, "CLUES", "CLAVE_CLUES", "CLUES_ID", "ID")
    name_col = resolve_column(
        raw.columns,
        "NOMBRE_DE_LA_UNIDAD",
        "NOMBRE_UNIDAD",
        "NOMBRE",
        "NAME",
    )
    name_es_col = resolve_column(
        raw.columns,
        "NAME_ES",
        "NOMBRE_DE_LA_UNIDAD",
        "NOMBRE_UNIDAD",
        "NOMBRE",
    )
    state_col = resolve_column(
        raw.columns,
        "CLAVE_DE_LA_ENTIDAD",
        "CLAVE_ENTIDAD",
        "ENTIDAD",
        "CVE_ENT",
        "ESTADO",
        "STATE_CODE",
    )
    type_col = resolve_column(
        raw.columns,
        "TIPOLOGIA",
        "NOMBRE_DE_TIPOLOGIA",
        "TIPO_ESTABLECIMIENTO",
        "INSTITUCION",
    )
    muni_col = resolve_column(raw.columns, "MUNICIPIO", "NOMBRE_DEL_MUNICIPIO", "NOM_MUN")
    lat_col = resolve_column(raw.columns, "LATITUD", "LATITUDE", "LAT")
    lon_col = resolve_column(raw.columns, "LONGITUD", "LONGITUDE", "LON", "LONG")

    if name_col is None:
        raise ValueError("SSA CLUES dataset must contain a NOMBRE_DE_LA_UNIDAD / NOMBRE column")
    if not is_vector and (lat_col is None or lon_col is None):
        raise ValueError("SSA CLUES tabular dataset must contain LATITUD and LONGITUD columns")

    records: list[dict[str, Any]] = []
    for idx, row in raw.iterrows():
        name = clean_text(row[name_col])
        if name is None:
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

        state_code = normalize_mx_state(row[state_col] if state_col is not None else None)
        clues_id = clean_text(row[id_col]) if id_col is not None else None
        feature_key = clues_id or f"{name}_{idx}"
        name_es = clean_text(row[name_es_col]) if name_es_col is not None else name

        records.append(
            {
                "external_source_id": build_external_source_id(
                    "MX", state_code, SOURCE_AGENCY, feature_key
                ),
                "country_code": "MX",
                "state_code": state_code,
                "category": "hospital",
                "name": name,
                "name_es": name_es or name,
                "source_agency": SOURCE_AGENCY,
                "geometry": geom,
                "metadata_json": build_metadata(
                    {
                        "clues_id": clues_id,
                        "tipologia": clean_text(row[type_col]) if type_col is not None else None,
                        "municipio": clean_text(row[muni_col]) if muni_col is not None else None,
                    }
                ),
            }
        )

    if not records:
        return empty_receptor_frame()

    crs = raw.crs if isinstance(raw, gpd.GeoDataFrame) and raw.crs is not None else "EPSG:4326"
    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    return validate_receptor_frame(gdf)


def load_ssa_clues(
    config: PipelineConfig,
    work_dir: Path,
    s3_client: Any | None = None,
) -> gpd.GeoDataFrame:
    """Download S3-staged SSA CLUES files and normalize Mexican hospital receptors."""
    return load_s3_files(
        config,
        work_dir,
        source_key="ssa_clues",
        country_code="MX",
        suffixes=ALL_DATA_SUFFIXES,
        parser=parse_ssa_clues_file,
        s3_client=s3_client,
    )
