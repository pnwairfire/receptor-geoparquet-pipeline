"""Unit tests for automated HTTP receptor source normalizers."""

from __future__ import annotations

import zipfile
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString, Polygon

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.schemas import CANONICAL_COLUMNS, CountryCode
from receptor_geoparquet.sources import (
    load_nrcan_cgndb,
    load_ourairports,
    load_statcan_odef,
    load_statcan_odhf,
    load_tiger_roads,
    load_usfs_class1,
    load_usgs_gnis,
)
from receptor_geoparquet.sources._common import resolve_input_file
from receptor_geoparquet.sources.nrcan_cgndb import parse_nrcan_cgndb_file
from receptor_geoparquet.sources.ourairports import parse_ourairports_file
from receptor_geoparquet.sources.statcan_odef import parse_statcan_odef_file
from receptor_geoparquet.sources.statcan_odhf import parse_statcan_odhf_file
from receptor_geoparquet.sources.tiger_roads import parse_tiger_roads_file
from receptor_geoparquet.sources.usfs_class1 import parse_usfs_class1_file
from receptor_geoparquet.sources.usgs_gnis import parse_usgs_gnis_file


def _make_config(countries: list[CountryCode] | None = None) -> PipelineConfig:
    return PipelineConfig(
        raw_s3_prefix="s3://test-bucket/reference/raw",
        output_s3_uri="s3://test-bucket/reference/receptors.parquet",
        countries=countries or ["US", "MX", "CA"],
    )


def test_parse_tiger_roads_filters_rttyp_and_dissolves(tmp_path: Path):
    gdf = gpd.GeoDataFrame(
        [
            {
                "STATEFP": "53",
                "RTTYP": "I",
                "FULLNAME": "I-90",
                "MTFCC": "S1100",
                "geometry": LineString([(-122.3, 47.6), (-122.1, 47.6)]),
            },
            {
                "STATEFP": "53",
                "RTTYP": "I",
                "FULLNAME": "I-90",
                "MTFCC": "S1100",
                "geometry": LineString([(-122.1, 47.6), (-121.9, 47.6)]),
            },
            {
                "STATEFP": "53",
                "RTTYP": "U",
                "FULLNAME": "US-97",
                "MTFCC": "S1200",
                "geometry": LineString([(-120.5, 47.0), (-120.5, 47.4)]),
            },
            {
                "STATEFP": "53",
                "RTTYP": "S",
                "FULLNAME": "SR 520",
                "MTFCC": "S1200",
                "geometry": LineString([(-122.3, 47.64), (-122.1, 47.64)]),
            },
            # Ramps / local roads / empty FULLNAME must be dropped
            {
                "STATEFP": "53",
                "RTTYP": "M",
                "FULLNAME": "Pine St",
                "MTFCC": "S1400",
                "geometry": LineString([(-122.33, 47.61), (-122.32, 47.61)]),
            },
            {
                "STATEFP": "53",
                "RTTYP": "C",
                "FULLNAME": "Exit 10 Ramp",
                "MTFCC": "S1630",
                "geometry": LineString([(-122.25, 47.60), (-122.24, 47.61)]),
            },
            {
                "STATEFP": "53",
                "RTTYP": "I",
                "FULLNAME": "   ",
                "MTFCC": "S1100",
                "geometry": LineString([(-122.2, 47.5), (-122.1, 47.5)]),
            },
        ],
        crs="EPSG:4326",
    )
    shp_dir = tmp_path / "shp"
    shp_dir.mkdir()
    shp_path = shp_dir / "tl_2024_53_prisecroads.shp"
    gdf.to_file(shp_path)

    zip_path = tmp_path / "tl_2024_53_prisecroads.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        for file_path in shp_dir.iterdir():
            zf.write(file_path, arcname=file_path.name)

    out = parse_tiger_roads_file(zip_path, tolerance_deg=0.0005)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 3

    by_name = out.set_index("name")
    assert by_name.loc["I-90", "category"] == "interstate"
    assert by_name.loc["I-90", "state_code"] == "WA"
    assert by_name.loc["I-90", "country_code"] == "US"
    assert by_name.loc["I-90", "source_agency"] == "TIGER"
    assert by_name.loc["I-90", "external_source_id"] == "US_WA_TIGER_I-90"
    assert by_name.loc["I-90"].geometry.geom_type == "MultiLineString"

    assert by_name.loc["US-97", "category"] == "state_highway"
    assert by_name.loc["SR 520", "category"] == "state_highway"


def test_parse_usgs_gnis_file_filters_populated_places(tmp_path: Path):
    gnis_text = "\n".join(
        [
            "FEATURE_ID|FEATURE_NAME|FEATURE_CLASS|STATE_ALPHA|COUNTY_NAME|PRIM_LAT_DEC|PRIM_LONG_DEC",
            "1512345|Seattle|Populated Place|WA|King|47.6062|-122.3321",
            "1512346|Mount Rainier|Summit|WA|Pierce|46.8523|-121.7603",
            "1512347|Spokane|Populated Place|WA|Spokane|47.6588|-117.4260",
            "1512348|BadCoords|Populated Place|WA|King||-122.0",
        ]
    )
    zip_path = tmp_path / "DomesticNames_National.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("DomesticNames_National.txt", gnis_text)

    out = parse_usgs_gnis_file(zip_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 2
    assert set(out["name"]) == {"Seattle", "Spokane"}
    assert set(out["category"]) == {"community"}
    assert set(out["country_code"]) == {"US"}
    assert set(out["state_code"]) == {"WA"}
    assert set(out["source_agency"]) == {"USGS_GNIS"}
    assert out.iloc[0]["external_source_id"] == "US_WA_USGS_GNIS_1512345"


def test_parse_usfs_class1_file_normalizes_polygons(tmp_path: Path):
    gdf = gpd.GeoDataFrame(
        [
            {
                "CLASS1_ID": "OLYMP",
                "NAME": "Olympic National Park",
                "STATE": "wa",
                "AGENCY": "NPS",
                "geometry": Polygon(
                    [
                        (-123.8, 47.7),
                        (-123.4, 47.7),
                        (-123.4, 47.9),
                        (-123.8, 47.9),
                        (-123.8, 47.7),
                    ]
                ),
            },
            {
                "CLASS1_ID": "ALP",
                "NAME": "Alpine Lakes Wilderness",
                "STATE": "WA",
                "AGENCY": "USFS",
                "geometry": Polygon(
                    [
                        (-121.3, 47.4),
                        (-121.0, 47.4),
                        (-121.0, 47.6),
                        (-121.3, 47.6),
                        (-121.3, 47.4),
                    ]
                ),
            },
        ],
        crs="EPSG:4326",
    )
    geojson_path = tmp_path / "usfs_class1.geojson"
    gdf.to_file(geojson_path, driver="GeoJSON")

    out = parse_usfs_class1_file(geojson_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 2
    assert set(out["category"]) == {"protected_area"}
    assert set(out["country_code"]) == {"US"}
    assert set(out["state_code"]) == {"WA"}
    assert set(out["source_agency"]) == {"USFS_CLASS_I"}
    assert out.iloc[0]["latitude"] == pytest.approx(47.8, abs=0.01)
    assert out.iloc[0]["longitude"] == pytest.approx(-123.6, abs=0.01)


def test_parse_ourairports_filters_mx_ca_and_airport_types(tmp_path: Path):
    csv_text = "\n".join(
        [
            "id,ident,type,name,latitude_deg,longitude_deg,iso_country,iso_region,iata_code",
            "1,MMMX,large_airport,Mexico City International Airport,19.4363,-99.0721,MX,MX-DIF,MEX",
            "2,MMGL,medium_airport,Guadalajara International Airport,"
            "20.5218,-103.311,MX,MX-JAL,GDL",
            "3,CYVR,large_airport,Vancouver International Airport,49.1939,-123.184,CA,CA-BC,YVR",
            "4,CYTZ,small_airport,Billy Bishop Toronto City Airport,43.6275,-79.3962,CA,CA-ON,YTZ",
            # Must be excluded: US, heliport, closed, seaplane_base
            "5,KSEA,large_airport,Seattle Tacoma Intl,47.449,-122.309,US,US-WA,SEA",
            "6,CA01,heliport,Toronto Heliport,43.65,-79.38,CA,CA-ON,",
            "7,MX99,closed,Old MX Strip,20.0,-100.0,MX,MX-GUA,",
            "8,CA02,seaplane_base,Victoria Harbour,48.42,-123.39,CA,CA-BC,YWH",
        ]
    )
    csv_path = tmp_path / "airports.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    out = parse_ourairports_file(csv_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 4
    assert set(out["country_code"]) == {"MX", "CA"}
    assert set(out["category"]) == {"airport"}
    assert set(out["source_agency"]) == {"OURAIRPORTS"}
    by_name = out.set_index("name")
    assert by_name.loc["Mexico City International Airport", "state_code"] == "DIF"
    assert by_name.loc["Guadalajara International Airport", "state_code"] == "JAL"
    assert by_name.loc["Vancouver International Airport", "state_code"] == "BC"
    assert by_name.loc["Billy Bishop Toronto City Airport", "state_code"] == "ON"


def test_parse_statcan_odef_normalizes_province_codes(tmp_path: Path):
    csv_text = "\n".join(
        [
            "ODEF_ID,Facility_Name,Facility_Type,Prov_Terr,City,Latitude,Longitude",
            "1001,Kitsilano Secondary,Public School,British Columbia,Vancouver,49.2602,-123.1684",
            "1002,University of Toronto Schools,Private School,35,Toronto,43.6656,-79.4036",
            "1003,École Secondaire Saint-Luc,Public School,Québec,Montréal,45.4831,-73.6350",
            "1004,Missing Coords School,Public School,ON,Ottawa,,",
        ]
    )
    csv_path = tmp_path / "odef.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    out = parse_statcan_odef_file(csv_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 3
    assert set(out["country_code"]) == {"CA"}
    assert set(out["category"]) == {"school"}
    assert set(out["source_agency"]) == {"STATCAN_ODEF"}
    assert list(out["state_code"]) == ["BC", "ON", "QC"]


def test_parse_statcan_odhf_normalizes_province_codes(tmp_path: Path):
    csv_text = "\n".join(
        [
            "index,facility_name,odhf_facility_type,province,city,latitude,longitude",
            "1,Foothills Medical Centre,Hospitals,Alberta,Calgary,51.0648,-114.1333",
            "2,CHUM,Hospitals,24,Montreal,45.5111,-73.5578",
            "3,QEII Health Sciences Centre,Hospitals,Nova Scotia,Halifax,44.6458,-63.5872",
            "4,Health Sciences Centre,Hospitals,nl,St. John's,47.5718,-52.7419",
        ]
    )
    csv_path = tmp_path / "odhf.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    out = parse_statcan_odhf_file(csv_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 4
    assert set(out["country_code"]) == {"CA"}
    assert set(out["category"]) == {"hospital"}
    assert set(out["source_agency"]) == {"STATCAN_ODHF"}
    assert list(out["state_code"]) == ["AB", "QC", "NS", "NL"]


def test_parse_nrcan_cgndb_filters_populated_places_and_normalizes_provinces(tmp_path: Path):
    csv_text = "\n".join(
        [
            "CGNDB Key,Geographical Name,Generic Category,Concise Code,"
            "Province - Territory,Latitude,Longitude",
            "KAAAB,Saskatoon,City,POP,Saskatchewan,52.1332,-106.6700",
            "KAAAC,St. John's,City,POP,Newfoundland and Labrador,47.5615,-52.7126",
            "KAAAD,Whitehorse,City,POP,Yukon,60.7212,-135.0568",
            "KAAAE,Mount Logan,Mountain,MTN,Yukon,60.5672,-140.4055",
            "KAAAF,Banff,Town,POP,48,51.1784,-115.5708",
        ]
    )
    csv_path = tmp_path / "cgndb.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    out = parse_nrcan_cgndb_file(csv_path)
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert len(out) == 4
    assert "Mount Logan" not in set(out["name"])
    assert set(out["country_code"]) == {"CA"}
    assert set(out["category"]) == {"community"}
    assert set(out["source_agency"]) == {"NRCAN_CGNDB"}
    assert list(out["state_code"]) == ["SK", "NL", "YT", "AB"]


def test_load_functions_respect_countries_filter_without_network(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    cfg_ca_only = _make_config(countries=["CA"])

    # US-only loaders must return empty validated frames without calling fetch_https_file
    def _fail_fetch(*args: object, **kwargs: object) -> Path:
        raise AssertionError("fetch_https_file should not be called when country is disabled")

    monkeypatch.setattr("receptor_geoparquet.sources.tiger_roads.fetch_https_file", _fail_fetch)
    monkeypatch.setattr("receptor_geoparquet.sources.usgs_gnis.fetch_https_file", _fail_fetch)
    monkeypatch.setattr("receptor_geoparquet.sources.usfs_class1.fetch_https_file", _fail_fetch)

    assert load_tiger_roads(cfg_ca_only, tmp_path).empty
    assert load_usgs_gnis(cfg_ca_only, tmp_path).empty
    assert load_usfs_class1(cfg_ca_only, tmp_path).empty

    # CA-only loaders must return empty when only US is enabled
    cfg_us_only = _make_config(countries=["US"])
    monkeypatch.setattr("receptor_geoparquet.sources.ourairports.fetch_https_file", _fail_fetch)
    monkeypatch.setattr("receptor_geoparquet.sources.statcan_odef.fetch_https_file", _fail_fetch)
    monkeypatch.setattr("receptor_geoparquet.sources.statcan_odhf.fetch_https_file", _fail_fetch)
    monkeypatch.setattr("receptor_geoparquet.sources.nrcan_cgndb.fetch_https_file", _fail_fetch)

    assert load_ourairports(cfg_us_only, tmp_path).empty
    assert load_statcan_odef(cfg_us_only, tmp_path).empty
    assert load_statcan_odhf(cfg_us_only, tmp_path).empty
    assert load_nrcan_cgndb(cfg_us_only, tmp_path).empty


def test_resolve_input_file_prefers_suffix_priority_order(tmp_path: Path):
    zip_path = tmp_path / "statcan.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("LICENSE.txt", "Open Government Licence")
        zf.writestr("README.txt", "Documentation")
        zf.writestr("data.csv", "col1,col2\n1,2\n")

    selected = resolve_input_file(zip_path, tmp_path / "extract", suffixes=(".csv", ".txt"))
    assert selected.name == "data.csv"
