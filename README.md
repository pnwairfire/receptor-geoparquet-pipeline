# Receptor GeoParquet Pipeline

Trinational (`US`, `MX`, `CA`) sensitive receptor ETL pipeline for BlueSky Playground. Fetches authoritative agency datasets, normalizes them into a canonical 7-category schema, dissolves and simplifies highway corridors, and publishes a GeoParquet 1.0+ archive (`zstd`-compressed, `EPSG:4326`) to S3 with baseline-preserving partial updates and OpenTelemetry/CloudWatch inventory tracking.

## Architecture & Resilience

- **Hybrid Source Ingestion:** Stable agency datasets (`TIGER/Line`, `USGS GNIS`, `USFS Class I`, `OurAirports`, `StatCan ODEF/ODHF`, `NRCan CGNDB`) are fetched over HTTPS with TLS verification, bounded download sizes, and zip-slip path traversal protection. Portal-gated or large datasets (`HIFLD`, `SSA CLUES`, `SEP SIGED`, `SICT RNC`, `INEGI Localidades`, `CONANP`, `NRCan NRN`, `ECCC CPCAD`) are read from a raw staging prefix in S3 (`reference/raw/<source_key>/`).
- **Corridor Road Dissolution:** US, Mexican, and Canadian highways are classified into `interstate` (Interstates, `MEX-*D` tollways, Trans-Canada / 400-series / Autoroutes) or `state_highway`, dissolved per `(country_code, state_code, route_name, category, source_agency)` into `MultiLineString` geometries, and simplified (`0.0005` deg default).
- **Graceful Partial Updates & Atomic Writes:** Before building, the pipeline downloads the existing `output_s3_uri` (if present) as a baseline. Each enabled source runs independently: healthy sources replace their `source_agency` rows, while failed/missing sources retain their baseline rows (`retained_baseline`). Builds abort without overwriting S3 if total rows equal zero.

## Quickstart

Requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# Install dependencies
uv sync

# Dry run against a subset of HTTP sources (no S3 uploads)
uv run receptor-geoparquet \
  --raw-s3-prefix s3://my-bucket/reference/raw \
  --output-s3-uri s3://my-bucket/reference/receptors_na_us_mx_2026.parquet \
  --sources ourairports usgs_gnis \
  --dry-run

# Full build and publish to S3
uv run receptor-geoparquet \
  --raw-s3-prefix s3://my-bucket/reference/raw \
  --output-s3-uri s3://my-bucket/reference/receptors_na_us_mx_2026.parquet
```

### CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--raw-s3-prefix` | *(required)* | S3 prefix containing staged raw agency files (e.g., `s3://bucket/reference/raw`) |
| `--output-s3-uri` | *(required)* | Target S3 URI for the consolidated GeoParquet file |
| `--countries` | `US MX CA` | Space-separated country codes to include |
| `--sources` | All 15 sources | Optional subset of source keys from `SOURCE_REGISTRY` |
| `--simplify-tolerance-deg` | `0.0005` | Douglas-Peucker simplification tolerance in degrees |
| `--http-timeout-s` | `60.0` | HTTP request timeout in seconds |
| `--max-download-bytes` | `2000000000` | Maximum allowed download size per HTTP artifact (bytes) |
| `--dry-run` | `false` | Build and validate locally without uploading GeoParquet or telemetry to S3 |
| `--log-level` | `INFO` | Logging verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

## Data Sources (`SOURCE_REGISTRY`)

Stage raw-source files under `<raw-s3-prefix>/<source_key>/` (for example `s3://my-bucket/reference/raw/hifld/`).

| Source Key | Country | Agency (`source_agency`) | Categories | Ingestion Mode |
| :--- | :--- | :--- | :--- | :--- |
| `tiger_roads` | `US` | `TIGER` | `interstate`, `state_highway` | Automated HTTPS |
| `usgs_gnis` | `US` | `USGS_GNIS` | `community` | Automated HTTPS |
| `usfs_class1` | `US` | `USFS_CLASS_I` | `protected_area` | Automated HTTPS |
| `hifld` | `US` | `HIFLD` | `hospital`, `school`, `airport` | S3 Raw (`hifld/`) |
| `ourairports` | `MX`, `CA` | `OURAIRPORTS` | `airport` | Automated HTTPS |
| `ssa_clues` | `MX` | `SSA_CLUES` | `hospital` | S3 Raw (`ssa_clues/`) |
| `sep_siged` | `MX` | `SEP_SIGED` | `school` | S3 Raw (`sep_siged/`) |
| `sict_rnc` | `MX` | `SICT_RNC` | `interstate`, `state_highway` | S3 Raw (`sict_rnc/`) |
| `inegi_localidades` | `MX` | `INEGI_LOCALIDADES` | `community` | S3 Raw (`inegi_localidades/`) |
| `conanp` | `MX` | `CONANP` | `protected_area` | S3 Raw (`conanp/`) |
| `statcan_odef` | `CA` | `STATCAN_ODEF` | `school` | Automated HTTPS |
| `statcan_odhf` | `CA` | `STATCAN_ODHF` | `hospital` | Automated HTTPS |
| `nrcan_cgndb` | `CA` | `NRCAN_CGNDB` | `community` | Automated HTTPS |
| `nrcan_nrn` | `CA` | `NRCAN_NRN` | `interstate`, `state_highway` | S3 Raw (`nrcan_nrn/`) |
| `eccc_cpcad` | `CA` | `ECCC_CPCAD` | `protected_area` | S3 Raw (`eccc_cpcad/`) |

## Output GeoParquet Schema

| Column | Type | Constraints |
| :--- | :--- | :--- |
| `external_source_id` | `string` | Non-null, unique, `<= 128` chars |
| `country_code` | `string` | `'US'`, `'MX'`, or `'CA'` |
| `state_code` | `string` | Non-null, uppercase, `<= 16` chars |
| `category` | `string` | `interstate`, `state_highway`, `school`, `hospital`, `airport`, `community`, `protected_area` |
| `name` | `string` | Non-null, `<= 255` chars |
| `name_es` | `string` | Nullable, `<= 255` chars |
| `source_agency` | `string` | Non-null, `<= 64` chars |
| `latitude` | `double` | `[-90.0, 90.0]` (centroid for non-point geometries) |
| `longitude` | `double` | `[-180.0, 180.0]` (centroid for non-point geometries) |
| `geometry` | `binary` | Non-null WKB in `EPSG:4326` with GeoParquet 1.0+ `geo` metadata |
| `metadata_json` | `string` | Valid JSON object string |

## Telemetry & Inventory

- **OpenTelemetry:** Set `OTEL_EXPORTER_OTLP_ENDPOINT` (and optional `OTEL_EXPORTER_OTLP_HEADERS` / `OTEL_RESOURCE_ATTRIBUTES`) to export `receptors.build` trace spans and metrics (`receptors.build.duration_seconds`, `receptors.source.rows`, `receptors.output.bytes`, `receptors.build.partial_failures_total`). When unset, telemetry no-ops gracefully.
- **S3 Inventory & CloudWatch:** Non-dry runs publish a JSON inventory manifest alongside the output prefix (`telemetry/receptors_inventory_latest.json`) and emit `AirFire/Receptors` metrics (`TotalRows`, `OutputBytes`, `PartialFailures`, `SourceRows`, `CountryRows`) when a CloudWatch client is supplied (such as from the `prefect-af-managed` Prefect wrapper).

## Development & Testing

```bash
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
uv run ty check
```
