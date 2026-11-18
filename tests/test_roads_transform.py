"""Tests for road classification and MultiLineString dissolve/simplify transforms."""

import geopandas as gpd
import pytest
from shapely.geometry import LineString, MultiLineString

from receptor_geoparquet.schemas import CANONICAL_COLUMNS
from receptor_geoparquet.transforms.roads import (
    classify_road_category,
    dissolve_and_simplify_roads,
)


def test_classify_road_category_us_mx_ca():
    assert classify_road_category("I-90", rttyp="I") == "interstate"
    assert classify_road_category("MEX-150D") == "interstate"
    assert classify_road_category("ON-401", road_class="freeway") == "interstate"
    assert classify_road_category("US-97", rttyp="U") == "state_highway"
    assert classify_road_category("MEX-115") == "state_highway"


@pytest.mark.parametrize(
    ("route_name", "rttyp", "road_class", "expected"),
    [
        ("I-5", None, None, "interstate"),
        ("I-405", None, None, "interstate"),
        ("Interstate 84", None, None, "interstate"),
        ("US-101", "I", None, "interstate"),
        ("WA-520", "S", None, "state_highway"),
        ("ID-90", None, None, "state_highway"),
        ("IN-90", None, None, "state_highway"),
        ("mex-15d", None, None, "interstate"),
        ("MX-45D", None, None, "interstate"),
        ("Autoroute 40", None, None, "interstate"),
        ("A-20", None, "Autoroute", "interstate"),
        ("Trans-Canada Highway 1", None, None, "interstate"),
        ("ON-417", None, None, "interstate"),
        ("BC-99", None, "arterial", "state_highway"),
        ("QC-138", None, "highway", "state_highway"),
        ("QEW", None, "interstate", "interstate"),
    ],
)
def test_classify_road_category_variants(
    route_name: str,
    rttyp: str | None,
    road_class: str | None,
    expected: str,
):
    assert classify_road_category(route_name, rttyp=rttyp, road_class=road_class) == expected


def test_dissolve_and_simplify_roads_merges_segments_into_multilinestring():
    gdf = gpd.GeoDataFrame(
        [
            {
                "country_code": "US",
                "state_code": "WA",
                "route_name": "I-90",
                "category": "interstate",
                "source_agency": "TIGER",
                "name_es": None,
                "geometry": LineString([(-122.3, 47.6), (-122.1, 47.6)]),
                "metadata_json": '{"route": "I-90"}',
            },
            {
                "country_code": "US",
                "state_code": "WA",
                "route_name": "I-90",
                "category": "interstate",
                "source_agency": "TIGER",
                "name_es": None,
                "geometry": LineString([(-122.1, 47.6), (-121.9, 47.6)]),
                "metadata_json": '{"route": "I-90"}',
            },
        ],
        crs="EPSG:4326",
    )
    out = dissolve_and_simplify_roads(gdf, tolerance_deg=0.0005)
    assert len(out) == 1
    assert out.iloc[0].geometry.geom_type == "MultiLineString"
    assert out.iloc[0]["external_source_id"] == "US_WA_TIGER_I-90"
    assert list(out.columns) == list(CANONICAL_COLUMNS)


def test_dissolve_and_simplify_roads_promotes_single_linestring_and_keeps_disconnected():
    gdf = gpd.GeoDataFrame(
        [
            {
                "country_code": "CA",
                "state_code": "BC",
                "route_name": "BC-1",
                "category": "interstate",
                "source_agency": "NRCAN_NRN",
                "geometry": LineString([(-123.1, 49.2), (-122.9, 49.2)]),
            },
            {
                "country_code": "MX",
                "state_code": "MEX",
                "route_name": "MEX-150D",
                "category": "interstate",
                "source_agency": "SICT_RNC",
                "name_es": "Autopista México-Puebla",
                "geometry": LineString([(-99.0, 19.3), (-98.8, 19.3)]),
            },
            {
                "country_code": "MX",
                "state_code": "MEX",
                "route_name": "MEX-150D",
                "category": "interstate",
                "source_agency": "SICT_RNC",
                "name_es": "Autopista México-Puebla",
                "geometry": LineString([(-98.5, 19.2), (-98.3, 19.2)]),
            },
        ],
        crs="EPSG:4326",
    )
    out = dissolve_and_simplify_roads(gdf, tolerance_deg=0.0005)
    assert len(out) == 2

    ca_row = out[out["country_code"] == "CA"].iloc[0]
    assert isinstance(ca_row.geometry, MultiLineString)
    assert len(ca_row.geometry.geoms) == 1
    assert ca_row["external_source_id"] == "CA_BC_NRCAN_NRN_BC-1"
    assert ca_row["metadata_json"] == "{}"

    mx_row = out[out["country_code"] == "MX"].iloc[0]
    assert isinstance(mx_row.geometry, MultiLineString)
    assert len(mx_row.geometry.geoms) == 2
    assert mx_row["name_es"] == "Autopista México-Puebla"


def test_dissolve_and_simplify_roads_simplifies_vertices():
    # Create a noisy polyline with tiny 0.00001-deg zig-zags well below tolerance 0.001
    coords = [(-122.0 + i * 0.01, 47.0 + (0.00001 if i % 2 else 0.0)) for i in range(21)]
    gdf = gpd.GeoDataFrame(
        [
            {
                "country_code": "US",
                "state_code": "WA",
                "route_name": "US-2",
                "category": "state_highway",
                "source_agency": "TIGER",
                "geometry": LineString(coords),
            }
        ],
        crs="EPSG:4326",
    )
    out = dissolve_and_simplify_roads(gdf, tolerance_deg=0.001)
    assert len(out) == 1
    geom = out.iloc[0].geometry
    assert geom.geom_type == "MultiLineString"
    total_coords = sum(len(part.coords) for part in geom.geoms)
    assert total_coords < len(coords)


def test_dissolve_and_simplify_roads_filters_empty_routes_and_reprojects():
    gdf = gpd.GeoDataFrame(
        [
            {
                "country_code": "us",
                "state_code": "wa",
                "route_name": "I-5",
                "category": "interstate",
                "source_agency": "TIGER",
                "geometry": LineString([(-13610000.0, 6040000.0), (-13600000.0, 6050000.0)]),
            },
            {
                "country_code": "US",
                "state_code": "WA",
                "route_name": "   ",
                "category": "state_highway",
                "source_agency": "TIGER",
                "geometry": LineString([(-13610000.0, 6040000.0), (-13605000.0, 6045000.0)]),
            },
            {
                "country_code": "US",
                "state_code": "WA",
                "route_name": None,
                "category": "state_highway",
                "source_agency": "TIGER",
                "geometry": LineString([(-13610000.0, 6040000.0), (-13605000.0, 6045000.0)]),
            },
            {
                "country_code": "US",
                "state_code": "WA",
                "route_name": "US-97",
                "category": "state_highway",
                "source_agency": "TIGER",
                "geometry": None,
            },
        ],
        crs="EPSG:3857",
    )
    out = dissolve_and_simplify_roads(gdf, tolerance_deg=0.0005)
    assert len(out) == 1
    assert out.crs.to_epsg() == 4326
    assert out.iloc[0]["external_source_id"] == "US_WA_TIGER_I-5"
    assert -130.0 <= out.iloc[0]["longitude"] <= -120.0
    assert 45.0 <= out.iloc[0]["latitude"] <= 50.0


def test_dissolve_and_simplify_roads_empty_and_errors():
    empty_gdf = gpd.GeoDataFrame(
        {
            "country_code": [],
            "state_code": [],
            "route_name": [],
            "category": [],
            "source_agency": [],
            "geometry": [],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )
    out = dissolve_and_simplify_roads(empty_gdf)
    assert out.empty
    assert list(out.columns) == list(CANONICAL_COLUMNS)
    assert out.crs.to_epsg() == 4326

    no_crs = gpd.GeoDataFrame(
        [
            {
                "country_code": "US",
                "state_code": "WA",
                "route_name": "I-90",
                "category": "interstate",
                "source_agency": "TIGER",
                "geometry": LineString([(-122.3, 47.6), (-122.1, 47.6)]),
            }
        ]
    )
    with pytest.raises(ValueError, match="CRS"):
        dissolve_and_simplify_roads(no_crs)

    missing_col = gpd.GeoDataFrame(
        [
            {
                "country_code": "US",
                "state_code": "WA",
                "category": "interstate",
                "source_agency": "TIGER",
                "geometry": LineString([(-122.3, 47.6), (-122.1, 47.6)]),
            }
        ],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="Missing required columns"):
        dissolve_and_simplify_roads(missing_col)

    with pytest.raises(ValueError, match="tolerance_deg"):
        dissolve_and_simplify_roads(empty_gdf, tolerance_deg=-0.01)

    null_agency = gpd.GeoDataFrame(
        [
            {
                "country_code": "US",
                "state_code": "WA",
                "route_name": "I-90",
                "category": "interstate",
                "source_agency": None,
                "geometry": LineString([(-122.3, 47.6), (-122.1, 47.6)]),
            }
        ],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="source_agency"):
        dissolve_and_simplify_roads(null_agency)
