"""Receptor dataset source normalizers and central source registry."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import geopandas as gpd

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.sources.conanp import load_conanp, parse_conanp_file
from receptor_geoparquet.sources.eccc_cpcad import load_eccc_cpcad, parse_eccc_cpcad_file
from receptor_geoparquet.sources.hifld import load_hifld, parse_hifld_file
from receptor_geoparquet.sources.inegi_localidades import (
    load_inegi_localidades,
    parse_inegi_localidades_file,
)
from receptor_geoparquet.sources.nrcan_cgndb import load_nrcan_cgndb, parse_nrcan_cgndb_file
from receptor_geoparquet.sources.nrcan_nrn import load_nrcan_nrn, parse_nrcan_nrn_file
from receptor_geoparquet.sources.ourairports import load_ourairports, parse_ourairports_file
from receptor_geoparquet.sources.sep_siged import load_sep_siged, parse_sep_siged_file
from receptor_geoparquet.sources.sict_rnc import load_sict_rnc, parse_sict_rnc_file
from receptor_geoparquet.sources.ssa_clues import load_ssa_clues, parse_ssa_clues_file
from receptor_geoparquet.sources.statcan_odef import load_statcan_odef, parse_statcan_odef_file
from receptor_geoparquet.sources.statcan_odhf import load_statcan_odhf, parse_statcan_odhf_file
from receptor_geoparquet.sources.tiger_roads import load_tiger_roads, parse_tiger_roads_file
from receptor_geoparquet.sources.usfs_class1 import load_usfs_class1, parse_usfs_class1_file
from receptor_geoparquet.sources.usgs_gnis import load_usgs_gnis, parse_usgs_gnis_file


class SourceLoader(Protocol):
    """Callable contract shared by all HTTP and S3-staged receptor source loaders."""

    def __call__(self, config: PipelineConfig, work_dir: Path) -> gpd.GeoDataFrame: ...


SOURCE_REGISTRY: dict[str, SourceLoader] = {
    "tiger_roads": load_tiger_roads,
    "usgs_gnis": load_usgs_gnis,
    "usfs_class1": load_usfs_class1,
    "ourairports": load_ourairports,
    "statcan_odef": load_statcan_odef,
    "statcan_odhf": load_statcan_odhf,
    "nrcan_cgndb": load_nrcan_cgndb,
    "hifld": load_hifld,
    "ssa_clues": load_ssa_clues,
    "sep_siged": load_sep_siged,
    "sict_rnc": load_sict_rnc,
    "inegi_localidades": load_inegi_localidades,
    "conanp": load_conanp,
    "nrcan_nrn": load_nrcan_nrn,
    "eccc_cpcad": load_eccc_cpcad,
}

__all__ = [
    "SOURCE_REGISTRY",
    "SourceLoader",
    "load_conanp",
    "load_eccc_cpcad",
    "load_hifld",
    "load_inegi_localidades",
    "load_nrcan_cgndb",
    "load_nrcan_nrn",
    "load_ourairports",
    "load_sep_siged",
    "load_sict_rnc",
    "load_ssa_clues",
    "load_statcan_odef",
    "load_statcan_odhf",
    "load_tiger_roads",
    "load_usfs_class1",
    "load_usgs_gnis",
    "parse_conanp_file",
    "parse_eccc_cpcad_file",
    "parse_hifld_file",
    "parse_inegi_localidades_file",
    "parse_nrcan_cgndb_file",
    "parse_nrcan_nrn_file",
    "parse_ourairports_file",
    "parse_sep_siged_file",
    "parse_sict_rnc_file",
    "parse_ssa_clues_file",
    "parse_statcan_odef_file",
    "parse_statcan_odhf_file",
    "parse_tiger_roads_file",
    "parse_usfs_class1_file",
    "parse_usgs_gnis_file",
]
