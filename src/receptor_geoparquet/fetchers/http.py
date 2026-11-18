"""HTTPS streaming downloads with size/retry guards and zip-slip-safe archive extraction."""

import os
import shutil
import stat
import tempfile
import time
import zipfile
from contextlib import nullcontext
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from receptor_geoparquet.fetchers._safety import resolve_safe_subpath

_CHUNK_SIZE = 65_536
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _validate_https_url(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"Only HTTPS URLs are allowed, got {url!r}")


def _validate_httpx_request(request: httpx.Request) -> None:
    if request.url.scheme.lower() != "https":
        raise ValueError(
            f"Only HTTPS URLs are allowed (blocked request to {str(request.url)!r})"
        )


def _validate_response_chain_https(response: httpx.Response) -> None:
    for hop in [*response.history, response]:
        if hop.url.scheme.lower() != "https":
            raise ValueError(
                f"Only HTTPS URLs are allowed (redirected to {str(hop.url)!r})"
            )


def _download_once(
    client: httpx.Client,
    url: str,
    dest_path: Path,
    timeout_s: float,
    max_bytes: int,
) -> None:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".part",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with client.stream(
                "GET",
                url,
                timeout=timeout_s,
                follow_redirects=True,
            ) as response:
                _validate_response_chain_https(response)
                response.raise_for_status()

                content_length_hdr = response.headers.get("Content-Length")
                if content_length_hdr is not None:
                    try:
                        declared_bytes = int(content_length_hdr)
                    except ValueError:
                        declared_bytes = None
                    if declared_bytes is not None and declared_bytes > max_bytes:
                        raise ValueError(
                            f"Download exceeds max_bytes limit ({declared_bytes} > {max_bytes})"
                        )

                total_bytes = 0
                for chunk in response.iter_bytes(chunk_size=_CHUNK_SIZE):
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise ValueError(
                            f"Download exceeded max_bytes limit of {max_bytes} bytes"
                        )
                    tmp_file.write(chunk)

        os.replace(tmp_path, dest_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def fetch_https_file(
    url: str,
    dest_path: Path,
    *,
    timeout_s: float = 60.0,
    max_bytes: int = 2_000_000_000,
    max_retries: int = 2,
    backoff_base_s: float = 0.5,
    client: httpx.Client | None = None,
) -> Path:
    """Stream an HTTPS URL to `dest_path` with size limits and exponential-backoff retries."""
    _validate_https_url(url)
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive, got {max_bytes}")
    if max_retries < 0:
        raise ValueError(f"max_retries must be non-negative, got {max_retries}")
    if backoff_base_s < 0:
        raise ValueError(f"backoff_base_s must be non-negative, got {backoff_base_s}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    client_cm = (
        nullcontext(client)
        if client is not None
        else httpx.Client(
            follow_redirects=True,
            event_hooks={"request": [_validate_httpx_request]},
        )
    )

    with client_cm as active_client:
        for attempt in range(max_retries + 1):
            try:
                _download_once(active_client, url, dest_path, timeout_s, max_bytes)
                return dest_path
            except httpx.TransportError:
                if attempt >= max_retries:
                    raise
            except httpx.HTTPStatusError as exc:
                is_retryable = exc.response.status_code in _RETRYABLE_STATUS_CODES
                if not is_retryable or attempt >= max_retries:
                    raise
            time.sleep(backoff_base_s * (2**attempt))

    return dest_path


def _resolve_safe_zip_member(member: zipfile.ZipInfo, dest_root: Path) -> Path:
    mode = member.external_attr >> 16
    if stat.S_ISLNK(mode):
        raise ValueError(f"Symlink entries are not allowed in zip archives: {member.filename!r}")
    return resolve_safe_subpath(
        member.filename,
        dest_root,
        allow_dest_root=member.is_dir(),
        label="Zip entry",
    )


def safe_extract_zip(zip_path: Path, dest_dir: Path) -> list[Path]:
    """Extract a zip archive into `dest_dir` after validating every entry against zip-slip."""
    dest_root = dest_dir.resolve()
    extracted_files: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        validated: list[tuple[zipfile.ZipInfo, Path]] = [
            (member, _resolve_safe_zip_member(member, dest_root))
            for member in zf.infolist()
        ]

        dest_root.mkdir(parents=True, exist_ok=True)
        for member, target in validated:
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst, length=_CHUNK_SIZE)
            extracted_files.append(target)

    return extracted_files
