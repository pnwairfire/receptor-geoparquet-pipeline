"""S3 raw-staging prefix downloader for manually staged receptor source datasets."""

from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import boto3

from receptor_geoparquet.fetchers._safety import resolve_safe_subpath


def _parse_s3_prefix(s3_prefix: str) -> tuple[str, str]:
    parsed = urlsplit(s3_prefix.strip())
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Expected a valid s3:// URI, got {s3_prefix!r}")
    return parsed.netloc, parsed.path.strip("/")


def download_s3_raw_prefix(
    s3_prefix: str,
    source_key: str,
    dest_dir: Path,
    s3_client: Any | None = None,
) -> list[Path]:
    """Download all objects under `<s3_prefix>/<source_key>/` into `dest_dir`."""
    bucket, base_key = _parse_s3_prefix(s3_prefix)

    clean_source = source_key.strip("/")
    source_posix = PurePosixPath(clean_source.replace("\\", "/"))
    if not clean_source or source_posix.is_absolute() or ".." in source_posix.parts:
        raise ValueError(f"Invalid source_key: {source_key!r}")

    full_prefix = f"{base_key}/{clean_source}/" if base_key else f"{clean_source}/"
    client = s3_client if s3_client is not None else boto3.client("s3")

    keys: list[str] = []
    continuation_token: str | None = None
    while True:
        list_kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": full_prefix}
        if continuation_token is not None:
            list_kwargs["ContinuationToken"] = continuation_token
        response = client.list_objects_v2(**list_kwargs)
        for obj in response.get("Contents") or []:
            key = obj.get("Key", "")
            if key and not key.endswith("/"):
                keys.append(key)
        if not response.get("IsTruncated"):
            break
        continuation_token = response.get("NextContinuationToken")

    if not keys:
        raise FileNotFoundError(f"No objects found under s3://{bucket}/{full_prefix}")

    dest_root = dest_dir.resolve()
    targets: list[tuple[str, Path]] = []
    for key in sorted(keys):
        if key.startswith(full_prefix):
            rel_key = key[len(full_prefix) :]
        else:
            rel_key = PurePosixPath(key).name
        target = resolve_safe_subpath(rel_key, dest_root, label="S3 object key")
        targets.append((key, target))

    dest_root.mkdir(parents=True, exist_ok=True)
    downloaded_paths: list[Path] = []
    for key, target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        client.download_file(bucket, key, str(target))
        downloaded_paths.append(target)

    return downloaded_paths
