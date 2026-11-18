"""Unit tests for S3 raw-staged receptor source normalizers and SOURCE_REGISTRY."""

from __future__ import annotations

from pathlib import Path

import boto3
import geopandas as gpd
import pytest
from moto import mock_aws
from shapely.geometry import LineString, Polygon

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.schemas import CANONICAL_COLUMNS, CountryCode
from receptor_geoparquet.sources import SOURCE_REGISTRY
from receptor_geoparquet.sources.conanp import load_conanp, parse_conanp_file
from receptor_geoparquet.sources.eccc_cpcad import load_eccc_cpcad, parse_eccc_cpcad_file
from receptor_geoparquet.sources.hifld import load_hifld, parse_hifld_file
from receptor_geoparquet.sources.inegi_localidades import (
    load_inegi_localidades,
    parse_inegi_localidades_file,
)
from receptor_geoparquet.sources.nrcan_nrn import load_nrcan_nrn, parse_nrcan_nrn_file
from receptor_geoparquet.sources.sep_siged import load_sep_siged, parse_sep_siged_file
from receptor_geoparquet.sources.sict_rnc import load_sict_rnc, parse_sict_rnc_file
from receptor_geoparquet.sources.ssa_clues import load_ssa_clues, parse_ssa_clues_file


def _make_config(countries: list[CountryCode] | None = None) -> PipelineConfig:
    return PipelineConfig(
        raw_s3_prefix="s3://test-bucket/reference/raw",
        output_s3_uri="s3://test-bucket/reference/receptors.parquet",
        countries=countries or ["US", "MX", "CA"],
    )


def test_parse_hifld_file_supports_hospitals_schools_and_airports(tmp_path: Path):
    hospitals_csv = tmp_path / "hifld_hospitals.csv"
    hospitals_csv.write_text(
        "\n".join(
            [
                "ID,NAME,STATE,TYPE,LATITUDE,LONGITUDE",
                "H001,Harborview Medical Center,WA,GENERAL ACUTE CARE,47.6041,-122.3239",
                "H002,Bad Hospital,WA,GENERAL ACUTE CARE,,",
            ]
        ),
        encoding="utf-8",
    )
    out_hosp = parse_hifld_file(hospitals_csv)
    assert list(out_hosp.columns) == list(CANONICAL_COLUMNS)
    assert len(out_hosp) == 1
    assert out_hosp.iloc[0]["category"] == "hospital"
    assert out_hosp.iloc[0]["country_code"] == "US"
    assert out_hosp.iloc[0]["state_code"] == "WA"
    assert out_hosp.iloc[0]["source_agency"] == "HIFLD"
    assert out_hosp.iloc[0]["external_source_id"] == "US_WA_HIFLD_H001"

    schools_csv = tmp_path / "public_schools.csv"
    schools_csv.write_text(
        "\n".join(
            [
                "NCESSCH,NAME,STATEFP,LATITUDE,LONGITUDE",
                "530771001,Garfield High School,53,47.6085,-122.3016",
            ]
        ),
        encoding="utf-8",
    )
    out_sch = parse_hifld_file(schools_csv)
    assert len(out_sch) == 1
    assert out_sch.iloc[0]["category"] == "school"
    assert out_sch.iloc[0]["state_code"] == "WA"

    airports_csv = tmp_path / "us_airports.csv"
    airports_csv.write_text(
        "\n".join(
            [
                "LOCID,NAME,STATE,LATITUDE,LONGITUDE",
                "SEA,Seattle-Tacoma International Airport,WA,47.4490,-122.3093",
            ]
        ),
        encoding="utf-8",
    )
    out_air = parse_hifld_file(airports_csv)
    assert len(out_air) == 1
    assert out_air.iloc[0]["category"] == "airport"


def test_parse_ssa_clues_file_preserves_name_es(tmp_path: Path):
    csv_path = tmp_path / "ssa_clues.csv"
    csv_path.write_text(
        "\n".join(
            [
                "CLUES,NOMBRE_DE_LA_UNIDAD,CLAVE_DE_LA_ENTIDAD,TIPOLOGIA,LATITUD,LONGITUD",
                "MCSSA000412,Hospital General de Toluca,15,HOSPITAL GENERAL,19.2826,-99.6557",
                "PLSSA000101,Centro de Salud Puebla,Puebla,CENTRO DE SALUD,19.0414,-98.2063",
            ]
        ),
        encoding="utf-8",
    )
    out = parse_ssa_clues_file(csv_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 2
    assert set(out["country_code"]) == {"MX"}
    assert set(out["category"]) == {"hospital"}
    assert set(out["source_agency"]) == {"SSA_CLUES"}
    assert list(out["state_code"]) == ["MEX", "PUE"]
    assert out.iloc[0]["name"] == "Hospital General de Toluca"
    assert out.iloc[0]["name_es"] == "Hospital General de Toluca"
    assert out.iloc[0]["external_source_id"] == "MX_MEX_SSA_CLUES_MCSSA000412"


def test_parse_sep_siged_file_preserves_name_es(tmp_path: Path):
    csv_path = tmp_path / "sep_siged.csv"
    csv_path.write_text(
        "\n".join(
            [
                "CCT,NOMBRE_CT,ENTIDAD,NIVEL,LATITUD,LONGITUD",
                "09DPR0001A,Escuela Primaria Benito Juárez,09,PRIMARIA,19.4326,-99.1332",
                "14DES0002B,Secundaria Técnica 2,Jalisco,SECUNDARIA,20.6597,-103.3496",
            ]
        ),
        encoding="utf-8",
    )
    out = parse_sep_siged_file(csv_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 2
    assert set(out["country_code"]) == {"MX"}
    assert set(out["category"]) == {"school"}
    assert set(out["source_agency"]) == {"SEP_SIGED"}
    assert list(out["state_code"]) == ["CMX", "JAL"]
    assert out.iloc[0]["name_es"] == "Escuela Primaria Benito Juárez"
    assert out.iloc[0]["external_source_id"] == "MX_CMX_SEP_SIGED_09DPR0001A"


def test_parse_sict_rnc_classifies_and_dissolves_highways(tmp_path: Path):
    gdf = gpd.GeoDataFrame(
        [
            {
                "CODIGO": "MEX-150D",
                "ENTIDAD": "Puebla",
                "TIPO": "Autopista",
                "geometry": LineString([(-98.3, 19.0), (-98.2, 19.05)]),
            },
            {
                "CODIGO": "MEX-150D",
                "ENTIDAD": "Puebla",
                "TIPO": "Autopista",
                "geometry": LineString([(-98.2, 19.05), (-98.1, 19.1)]),
            },
            {
                "CODIGO": "MEX-115",
                "ENTIDAD": "15",
                "TIPO": "Carretera Federal",
                "geometry": LineString([(-98.8, 19.2), (-98.7, 19.15)]),
            },
        ],
        crs="EPSG:4326",
    )
    geojson_path = tmp_path / "sict_rnc.geojson"
    gdf.to_file(geojson_path, driver="GeoJSON")

    out = parse_sict_rnc_file(geojson_path, tolerance_deg=0.0005)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 2
    assert set(out["country_code"]) == {"MX"}
    assert set(out["source_agency"]) == {"SICT_RNC"}

    by_name = out.set_index("name")
    assert by_name.loc["MEX-150D", "category"] == "interstate"
    assert by_name.loc["MEX-150D", "state_code"] == "PUE"
    assert by_name.loc["MEX-150D"].geometry.geom_type == "MultiLineString"
    assert by_name.loc["MEX-115", "category"] == "state_highway"
    assert by_name.loc["MEX-115", "state_code"] == "MEX"


def test_parse_inegi_localidades_preserves_name_es(tmp_path: Path):
    csv_path = tmp_path / "inegi_localidades.csv"
    csv_path.write_text(
        "\n".join(
            [
                "CVEGEO,NOMGEO,CVE_ENT,AMBITO,POBTOT,LATITUD,LONGITUD",
                "211140001,Heroica Puebla de Zaragoza,21,Urbana,1542232,19.0414,-98.2063",
                "190390001,Monterrey,19,Urbana,1142952,25.6866,-100.3161",
            ]
        ),
        encoding="utf-8",
    )
    out = parse_inegi_localidades_file(csv_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 2
    assert set(out["country_code"]) == {"MX"}
    assert set(out["category"]) == {"community"}
    assert set(out["source_agency"]) == {"INEGI_LOCALIDADES"}
    assert list(out["state_code"]) == ["PUE", "NLE"]
    assert out.iloc[0]["name_es"] == "Heroica Puebla de Zaragoza"


def test_parse_conanp_normalizes_polygons_and_name_es(tmp_path: Path):
    gdf = gpd.GeoDataFrame(
        [
            {
                "ID_ANP": "ANP001",
                "NOMBRE": "Reserva de la Biosfera Mariposa Monarca",
                "ESTADOS": "Michoacán, México",
                "CAT_MANEJO": "RB",
                "geometry": Polygon(
                    [
                        (-100.3, 19.5),
                        (-100.2, 19.5),
                        (-100.2, 19.6),
                        (-100.3, 19.6),
                        (-100.3, 19.5),
                    ]
                ),
            }
        ],
        crs="EPSG:4326",
    )
    gpkg_path = tmp_path / "conanp.gpkg"
    gdf.to_file(gpkg_path, driver="GPKG")

    out = parse_conanp_file(gpkg_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 1
    assert out.iloc[0]["country_code"] == "MX"
    assert out.iloc[0]["state_code"] == "MIC"
    assert out.iloc[0]["category"] == "protected_area"
    assert out.iloc[0]["source_agency"] == "CONANP"
    assert out.iloc[0]["name_es"] == "Reserva de la Biosfera Mariposa Monarca"


def test_parse_nrcan_nrn_dissolves_canadian_highways(tmp_path: Path):
    gdf = gpd.GeoDataFrame(
        [
            {
                "RTENAME1EN": "Trans-Canada Highway 1",
                "ROADCLASS": "Freeway",
                "DATASET_NAME": "BC",
                "geometry": LineString([(-123.1, 49.2), (-122.9, 49.2)]),
            },
            {
                "RTENAME1EN": "Trans-Canada Highway 1",
                "ROADCLASS": "Freeway",
                "DATASET_NAME": "BC",
                "geometry": LineString([(-122.9, 49.2), (-122.7, 49.2)]),
            },
            {
                "RTENAME1EN": "BC-99",
                "ROADCLASS": "Arterial",
                "DATASET_NAME": "British Columbia",
                "geometry": LineString([(-123.15, 49.3), (-123.15, 49.5)]),
            },
            {
                "RTENAME1EN": "Oak Street",
                "ROADCLASS": "Local / Street",
                "DATASET_NAME": "BC",
                "geometry": LineString([(-123.12, 49.22), (-123.12, 49.25)]),
            },
        ],
        crs="EPSG:4326",
    )
    gpkg_path = tmp_path / "nrcan_nrn.gpkg"
    gdf.to_file(gpkg_path, driver="GPKG")

    out = parse_nrcan_nrn_file(gpkg_path, tolerance_deg=0.0005)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 2
    assert set(out["country_code"]) == {"CA"}
    assert set(out["source_agency"]) == {"NRCAN_NRN"}
    by_name = out.set_index("name")
    assert by_name.loc["Trans-Canada Highway 1", "category"] == "interstate"
    assert by_name.loc["Trans-Canada Highway 1", "state_code"] == "BC"
    assert by_name.loc["Trans-Canada Highway 1"].geometry.geom_type == "MultiLineString"
    assert by_name.loc["BC-99", "category"] == "state_highway"
    assert by_name.loc["BC-99", "state_code"] == "BC"


def test_parse_eccc_cpcad_normalizes_protected_areas(tmp_path: Path):
    gdf = gpd.GeoDataFrame(
        [
            {
                "PARENT_ID": "CPCAD001",
                "NAME_E": "Banff National Park of Canada",
                "LOC_E": "Alberta",
                "IUCN_CAT": "II",
                "geometry": Polygon(
                    [
                        (-116.0, 51.1),
                        (-115.5, 51.1),
                        (-115.5, 51.4),
                        (-116.0, 51.4),
                        (-116.0, 51.1),
                    ]
                ),
            }
        ],
        crs="EPSG:4326",
    )
    geojson_path = tmp_path / "eccc_cpcad.geojson"
    gdf.to_file(geojson_path, driver="GeoJSON")

    out = parse_eccc_cpcad_file(geojson_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 1
    assert out.iloc[0]["country_code"] == "CA"
    assert out.iloc[0]["state_code"] == "AB"
    assert out.iloc[0]["category"] == "protected_area"
    assert out.iloc[0]["source_agency"] == "ECCC_CPCAD"


def test_source_registry_contains_all_15_sources():
    expected_keys = {
        "tiger_roads",
        "usgs_gnis",
        "usfs_class1",
        "ourairports",
        "statcan_odef",
        "statcan_odhf",
        "nrcan_cgndb",
        "hifld",
        "ssa_clues",
        "sep_siged",
        "sict_rnc",
        "inegi_localidades",
        "conanp",
        "nrcan_nrn",
        "eccc_cpcad",
    }
    assert set(SOURCE_REGISTRY.keys()) == expected_keys
    assert all(callable(loader) for loader in SOURCE_REGISTRY.values())


@mock_aws
def test_s3_loaders_raise_file_not_found_when_prefix_missing(tmp_path: Path):
    s3_client = boto3.client("s3", region_name="us-west-2")
    s3_client.create_bucket(
        Bucket="test-bucket",
        CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
    )
    config = _make_config()

    for loader in (
        load_hifld,
        load_ssa_clues,
        load_sep_siged,
        load_sict_rnc,
        load_inegi_localidades,
        load_conanp,
        load_nrcan_nrn,
        load_eccc_cpcad,
    ):
        with pytest.raises(FileNotFoundError):
            loader(config, tmp_path, s3_client=s3_client)


@mock_aws
def test_load_hifld_downloads_and_combines_multiple_staged_files(tmp_path: Path):
    s3_client = boto3.client("s3", region_name="us-west-2")
    s3_client.create_bucket(
        Bucket="test-bucket",
        CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
    )
    s3_client.put_object(
        Bucket="test-bucket",
        Key="reference/raw/hifld/hospitals.csv",
        Body="ID,NAME,STATE,LATITUDE,LONGITUDE\nH1,Mercy Hospital,OR,45.5,-122.6\n",
    )
    s3_client.put_object(
        Bucket="test-bucket",
        Key="reference/raw/hifld/schools.csv",
        Body="NCESSCH,NAME,STATE,LATITUDE,LONGITUDE\nS1,Lincoln High,OR,45.52,-122.68\n",
    )

    out = load_hifld(_make_config(countries=["US"]), tmp_path, s3_client=s3_client)
    assert len(out) == 2
    assert set(out["category"]) == {"hospital", "school"}
    assert set(out["source_agency"]) == {"HIFLD"}


def test_s3_loaders_respect_countries_filter_without_s3_calls(tmp_path: Path):
    cfg_ca_only = _make_config(countries=["CA"])
    assert load_hifld(cfg_ca_only, tmp_path).empty
    assert load_ssa_clues(cfg_ca_only, tmp_path).empty
    assert load_sep_siged(cfg_ca_only, tmp_path).empty
    assert load_sict_rnc(cfg_ca_only, tmp_path).empty
    assert load_inegi_localidades(cfg_ca_only, tmp_path).empty
    assert load_conanp(cfg_ca_only, tmp_path).empty

    cfg_us_only = _make_config(countries=["US"])
    assert load_nrcan_nrn(cfg_us_only, tmp_path).empty
    assert load_eccc_cpcad(cfg_us_only, tmp_path).empty
