"""Shared normalization, lookup, and archive helpers for HTTP receptor sources."""

from __future__ import annotations

import json
import math
import tempfile
import unicodedata
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.fetchers.http import safe_extract_zip
from receptor_geoparquet.fetchers.s3_raw import download_s3_raw_prefix
from receptor_geoparquet.schemas import (
    REQUIRED_INPUT_COLUMNS,
    CountryCode,
    validate_receptor_frame,
)

US_STATE_FIPS: dict[str, str] = {
    "01": "AL",
    "02": "AK",
    "04": "AZ",
    "05": "AR",
    "06": "CA",
    "08": "CO",
    "09": "CT",
    "10": "DE",
    "11": "DC",
    "12": "FL",
    "13": "GA",
    "15": "HI",
    "16": "ID",
    "17": "IL",
    "18": "IN",
    "19": "IA",
    "20": "KS",
    "21": "KY",
    "22": "LA",
    "23": "ME",
    "24": "MD",
    "25": "MA",
    "26": "MI",
    "27": "MN",
    "28": "MS",
    "29": "MO",
    "30": "MT",
    "31": "NE",
    "32": "NV",
    "33": "NH",
    "34": "NJ",
    "35": "NM",
    "36": "NY",
    "37": "NC",
    "38": "ND",
    "39": "OH",
    "40": "OK",
    "41": "OR",
    "42": "PA",
    "44": "RI",
    "45": "SC",
    "46": "SD",
    "47": "TN",
    "48": "TX",
    "49": "UT",
    "50": "VT",
    "51": "VA",
    "53": "WA",
    "54": "WV",
    "55": "WI",
    "56": "WY",
    "60": "AS",
    "66": "GU",
    "69": "MP",
    "72": "PR",
    "78": "VI",
}

_CA_PROVINCE_MAP: dict[str, str] = {
    # Standard 2-letter codes
    "AB": "AB",
    "BC": "BC",
    "MB": "MB",
    "NB": "NB",
    "NL": "NL",
    "NS": "NS",
    "NT": "NT",
    "NU": "NU",
    "ON": "ON",
    "PE": "PE",
    "QC": "QC",
    "SK": "SK",
    "YT": "YT",
    # Legacy / alternate abbreviations
    "NF": "NL",
    "PEI": "PE",
    "PQ": "QC",
    "YK": "YT",
    "NWT": "NT",
    # SGC 2-digit codes
    "10": "NL",
    "11": "PE",
    "12": "NS",
    "13": "NB",
    "24": "QC",
    "35": "ON",
    "46": "MB",
    "47": "SK",
    "48": "AB",
    "59": "BC",
    "60": "YT",
    "61": "NT",
    "62": "NU",
    # English & French full names (accent-stripped, uppercase)
    "ALBERTA": "AB",
    "BRITISH COLUMBIA": "BC",
    "COLOMBIE-BRITANNIQUE": "BC",
    "COLOMBIE BRITANNIQUE": "BC",
    "MANITOBA": "MB",
    "NEW BRUNSWICK": "NB",
    "NOUVEAU-BRUNSWICK": "NB",
    "NOUVEAU BRUNSWICK": "NB",
    "NEWFOUNDLAND AND LABRADOR": "NL",
    "NEWFOUNDLAND": "NL",
    "TERRE-NEUVE-ET-LABRADOR": "NL",
    "NOVA SCOTIA": "NS",
    "NOUVELLE-ECOSSE": "NS",
    "NOUVELLE ECOSSE": "NS",
    "NORTHWEST TERRITORIES": "NT",
    "TERRITOIRES DU NORD-OUEST": "NT",
    "NUNAVUT": "NU",
    "ONTARIO": "ON",
    "PRINCE EDWARD ISLAND": "PE",
    "ILE-DU-PRINCE-EDOUARD": "PE",
    "ILE DU PRINCE EDOUARD": "PE",
    "QUEBEC": "QC",
    "SASKATCHEWAN": "SK",
    "YUKON": "YT",
    "YUKON TERRITORY": "YT",
}


def empty_receptor_frame() -> gpd.GeoDataFrame:
    """Return an empty GeoDataFrame conforming to the canonical receptor schema."""
    empty_data: dict[str, list[Any]] = {col: [] for col in REQUIRED_INPUT_COLUMNS}
    gdf = gpd.GeoDataFrame(empty_data, geometry="geometry", crs="EPSG:4326")
    return validate_receptor_frame(gdf)


def clean_text(value: Any) -> str | None:
    """Return stripped text for scalar non-null values, or None if blank/null."""
    if value is None or (not isinstance(value, (list, tuple, dict, set)) and bool(pd.isna(value))):
        return None
    text = str(value).strip()
    return text or None


def parse_float(value: Any) -> float | None:
    """Parse a finite float value, returning None on null or invalid input."""
    cleaned = clean_text(value)
    if cleaned is None:
        return None
    try:
        parsed = float(cleaned)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def build_metadata(fields: dict[str, Any]) -> str:
    """Serialize non-empty metadata fields into a deterministic JSON object string."""
    cleaned: dict[str, Any] = {}
    for key, value in fields.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(float(value)):
                cleaned[key] = value
            continue
        text = clean_text(value)
        if text is not None:
            cleaned[key] = text
    return json.dumps(cleaned, separators=(",", ":"), sort_keys=True)


def _normalize_col_key(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def resolve_column(columns: Iterable[str], *candidates: str) -> str | None:
    """Find the first matching column name using case- and separator-insensitive matching."""
    lookup = {_normalize_col_key(str(col)): str(col) for col in columns}
    for candidate in candidates:
        match = lookup.get(_normalize_col_key(candidate))
        if match is not None:
            return match
    return None


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_ca_province(value: Any) -> str | None:
    """Normalize a Canadian province/territory name, SGC code, or abbreviation to 2-letter code."""
    text = clean_text(value)
    if text is None:
        return None
    ascii_upper = _strip_accents(text).upper().strip()
    if ascii_upper.startswith("CA-") and len(ascii_upper) > 3:
        ascii_upper = ascii_upper[3:]
    if ascii_upper in _CA_PROVINCE_MAP:
        return _CA_PROVINCE_MAP[ascii_upper]
    # Handle zero-padded or float-formatted SGC strings like "24.0"
    if ascii_upper.endswith(".0"):
        int_part = ascii_upper[:-2]
        if int_part in _CA_PROVINCE_MAP:
            return _CA_PROVINCE_MAP[int_part]
    return None


def resolve_input_file(path: Path, extract_dir: Path, *, suffixes: tuple[str, ...]) -> Path:
    """Return `path` directly or extract a `.zip` safely and locate the first matching file."""
    if path.suffix.lower() != ".zip":
        return path

    extracted = sorted(safe_extract_zip(path, extract_dir))
    lower_suffixes = tuple(s.lower() for s in suffixes)
    for suffix in lower_suffixes:
        for candidate in extracted:
            if candidate.suffix.lower() == suffix:
                return candidate
    raise FileNotFoundError(f"No file with suffix {suffixes} found inside archive {path.name}")


def records_to_receptor_frame(records: list[dict[str, Any]]) -> gpd.GeoDataFrame:
    """Convert normalized receptor dicts into a validated EPSG:4326 GeoDataFrame."""
    if not records:
        return empty_receptor_frame()
    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs="EPSG:4326")
    return validate_receptor_frame(gdf)


VECTOR_SUFFIXES: tuple[str, ...] = (".gpkg", ".geojson", ".fgb", ".shp")
TABULAR_SUFFIXES: tuple[str, ...] = (".csv", ".txt")
ALL_DATA_SUFFIXES: tuple[str, ...] = VECTOR_SUFFIXES + TABULAR_SUFFIXES

_MX_STATE_MAP: dict[str, str] = {
    "01": "AGU",
    "02": "BCN",
    "03": "BCS",
    "04": "CAM",
    "05": "COA",
    "06": "COL",
    "07": "CHP",
    "08": "CHH",
    "09": "CMX",
    "10": "DUR",
    "11": "GUA",
    "12": "GRO",
    "13": "HID",
    "14": "JAL",
    "15": "MEX",
    "16": "MIC",
    "17": "MOR",
    "18": "NAY",
    "19": "NLE",
    "20": "OAX",
    "21": "PUE",
    "22": "QUE",
    "23": "ROO",
    "24": "SLP",
    "25": "SIN",
    "26": "SON",
    "27": "TAB",
    "28": "TAM",
    "29": "TLA",
    "30": "VER",
    "31": "YUC",
    "32": "ZAC",
    "AGU": "AGU",
    "BCN": "BCN",
    "BCS": "BCS",
    "CAM": "CAM",
    "COA": "COA",
    "COL": "COL",
    "CHP": "CHP",
    "CHH": "CHH",
    "CMX": "CMX",
    "CDMX": "CMX",
    "DIF": "DIF",
    "DF": "CMX",
    "DUR": "DUR",
    "GUA": "GUA",
    "GRO": "GRO",
    "HID": "HID",
    "JAL": "JAL",
    "MEX": "MEX",
    "MIC": "MIC",
    "MOR": "MOR",
    "NAY": "NAY",
    "NLE": "NLE",
    "OAX": "OAX",
    "PUE": "PUE",
    "QUE": "QUE",
    "ROO": "ROO",
    "SLP": "SLP",
    "SIN": "SIN",
    "SON": "SON",
    "TAB": "TAB",
    "TAM": "TAM",
    "TLA": "TLA",
    "VER": "VER",
    "YUC": "YUC",
    "ZAC": "ZAC",
    "AGUASCALIENTES": "AGU",
    "BAJA CALIFORNIA": "BCN",
    "BAJA CALIFORNIA SUR": "BCS",
    "CAMPECHE": "CAM",
    "COAHUILA": "COA",
    "COAHUILA DE ZARAGOZA": "COA",
    "COLIMA": "COL",
    "CHIAPAS": "CHP",
    "CHIHUAHUA": "CHH",
    "CIUDAD DE MEXICO": "CMX",
    "DISTRITO FEDERAL": "CMX",
    "MEXICO CITY": "CMX",
    "DURANGO": "DUR",
    "GUANAJUATO": "GUA",
    "GUERRERO": "GRO",
    "HIDALGO": "HID",
    "JALISCO": "JAL",
    "MEXICO": "MEX",
    "ESTADO DE MEXICO": "MEX",
    "MICHOACAN": "MIC",
    "MICHOACAN DE OCAMPO": "MIC",
    "MORELOS": "MOR",
    "NAYARIT": "NAY",
    "NUEVO LEON": "NLE",
    "OAXACA": "OAX",
    "PUEBLA": "PUE",
    "QUERETARO": "QUE",
    "QUERETARO ARTEAGA": "QUE",
    "QUINTANA ROO": "ROO",
    "SAN LUIS POTOSI": "SLP",
    "SINALOA": "SIN",
    "SONORA": "SON",
    "TABASCO": "TAB",
    "TAMAULIPAS": "TAM",
    "TLAXCALA": "TLA",
    "VERACRUZ": "VER",
    "VERACRUZ DE IGNACIO DE LA LLAVE": "VER",
    "YUCATAN": "YUC",
    "ZACATECAS": "ZAC",
}


def normalize_mx_state(value: Any, *, fallback: str = "MX") -> str:
    """Normalize a Mexican entity code or state name to a canonical uppercase code."""
    text = clean_text(value)
    if text is None:
        return fallback
    primary = text.split(",")[0].split(";")[0].strip()
    ascii_upper = _strip_accents(primary).upper()
    if ascii_upper.startswith("MX-") and len(ascii_upper) > 3:
        ascii_upper = ascii_upper[3:]
    if ascii_upper.endswith(".0"):
        ascii_upper = ascii_upper[:-2]
    if ascii_upper.isdigit() and len(ascii_upper) == 1:
        ascii_upper = ascii_upper.zfill(2)
    if ascii_upper in _MX_STATE_MAP:
        return _MX_STATE_MAP[ascii_upper]
    if ascii_upper.isalpha() and 2 <= len(ascii_upper) <= 4:
        return ascii_upper
    return fallback


def select_primary_data_files(
    paths: Iterable[Path],
    *,
    suffixes: tuple[str, ...],
) -> list[Path]:
    """Select primary data or zip files from downloaded objects, skipping shapefile sidecars."""
    allowed = {s.lower() for s in suffixes} | {".zip"}
    return sorted(path for path in paths if path.suffix.lower() in allowed)


def combine_receptor_frames(frames: list[gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    """Concatenate non-empty receptor frames and enforce canonical schema validation."""
    non_empty = [frame for frame in frames if not frame.empty]
    if not non_empty:
        return empty_receptor_frame()
    combined = gpd.GeoDataFrame(
        pd.concat(non_empty, ignore_index=True),
        geometry="geometry",
        crs="EPSG:4326",
    )
    return validate_receptor_frame(combined)


def read_vector_or_zip(path: Path) -> gpd.GeoDataFrame:
    """Read a vector dataset (or zipped vector dataset) and ensure a CRS is defined."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        vector_path = resolve_input_file(path, Path(tmp_dir), suffixes=VECTOR_SUFFIXES)
        raw = gpd.read_file(vector_path)
    if raw.crs is None:
        raw = raw.set_crs("EPSG:4326")
    return raw


def read_csv_or_zip(path: Path) -> pd.DataFrame:
    """Read a UTF-8 CSV/TXT dataset (or zipped CSV/TXT) as string columns."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = resolve_input_file(path, Path(tmp_dir), suffixes=TABULAR_SUFFIXES)
        return pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def read_tabular_or_vector(path: Path) -> gpd.GeoDataFrame | pd.DataFrame:
    """Read a CSV/TXT or vector dataset (including inside a .zip archive)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        resolved = resolve_input_file(path, Path(tmp_dir), suffixes=ALL_DATA_SUFFIXES)
        if resolved.suffix.lower() in TABULAR_SUFFIXES:
            return pd.read_csv(resolved, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        raw = gpd.read_file(resolved)
    if raw.crs is None:
        raw = raw.set_crs("EPSG:4326")
    return raw


def load_s3_files(
    config: PipelineConfig,
    work_dir: Path,
    *,
    source_key: str,
    country_code: CountryCode,
    suffixes: tuple[str, ...],
    parser: Callable[[Path], gpd.GeoDataFrame],
    s3_client: Any | None = None,
) -> gpd.GeoDataFrame:
    """Download an S3 raw-staged prefix, parse matching files, and combine validated rows."""
    if country_code not in config.countries:
        return empty_receptor_frame()

    source_dir = work_dir / source_key
    downloaded = download_s3_raw_prefix(
        config.raw_s3_prefix,
        source_key,
        source_dir,
        s3_client=s3_client,
    )
    data_files = select_primary_data_files(downloaded, suffixes=suffixes)
    if not data_files:
        raise FileNotFoundError(
            f"No supported data files ({suffixes}) found under S3 prefix for {source_key}"
        )
    frames = [parser(path) for path in data_files]
    return combine_receptor_frames(frames)
