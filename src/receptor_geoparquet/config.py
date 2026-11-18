"""Configuration models for the receptor GeoParquet pipeline."""

from pydantic import BaseModel, Field, field_validator

from receptor_geoparquet.schemas import ALLOWED_COUNTRIES, CountryCode


def _default_countries() -> list[CountryCode]:
    return ["US", "MX", "CA"]


class PipelineConfig(BaseModel):
    """Runtime configuration for building the trinational receptor GeoParquet archive."""

    raw_s3_prefix: str
    output_s3_uri: str
    countries: list[CountryCode] = Field(default_factory=_default_countries)
    sources: list[str] | None = None
    simplify_tolerance_deg: float = Field(default=0.0005, gt=0.0)
    http_timeout_s: float = Field(default=60.0, gt=0.0)
    max_download_bytes: int = Field(default=2_000_000_000, gt=0)

    @field_validator("raw_s3_prefix", "output_s3_uri")
    @classmethod
    def _validate_s3_uri(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith("s3://") or len(cleaned) <= len("s3://"):
            raise ValueError(f"Expected a valid s3:// URI, got {value!r}")
        return cleaned

    @field_validator("countries")
    @classmethod
    def _validate_countries(cls, value: list[CountryCode]) -> list[CountryCode]:
        if not value:
            raise ValueError("countries must contain at least one country code")
        invalid = [code for code in value if code not in ALLOWED_COUNTRIES]
        if invalid:
            raise ValueError(f"Unsupported country code(s): {invalid}")
        return value
