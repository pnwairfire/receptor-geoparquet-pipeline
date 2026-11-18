import stat
import zipfile
from pathlib import Path
from unittest.mock import MagicMock

import boto3
import httpx
import pytest
from moto import mock_aws

from receptor_geoparquet.config import PipelineConfig
from receptor_geoparquet.fetchers import (
    download_s3_raw_prefix,
    fetch_https_file,
    safe_extract_zip,
)


def test_safe_extract_zip_blocks_path_traversal(tmp_path: Path):
    zpath = tmp_path / "evil.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("../../outside.txt", "bad")
    with pytest.raises(ValueError, match="traversal"):
        safe_extract_zip(zpath, tmp_path / "out")
    assert not (tmp_path / "outside.txt").exists()


def test_safe_extract_zip_blocks_absolute_and_backslash_traversal(tmp_path: Path):
    abs_zip = tmp_path / "abs.zip"
    with zipfile.ZipFile(abs_zip, "w") as zf:
        zf.writestr("/etc/passwd", "root:x:0:0")
    with pytest.raises(ValueError, match="traversal"):
        safe_extract_zip(abs_zip, tmp_path / "out_abs")

    win_zip = tmp_path / "win.zip"
    with zipfile.ZipFile(win_zip, "w") as zf:
        zf.writestr("..\\..\\outside.txt", "bad")
    with pytest.raises(ValueError, match="traversal"):
        safe_extract_zip(win_zip, tmp_path / "out_win")
    assert not (tmp_path / "outside.txt").exists()


def test_safe_extract_zip_blocks_symlink_entry(tmp_path: Path):
    zpath = tmp_path / "symlink.zip"
    info = zipfile.ZipInfo("link_out")
    info.create_system = 3  # Unix
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr(info, "/etc/passwd")

    with pytest.raises(ValueError, match="Symlink"):
        safe_extract_zip(zpath, tmp_path / "out")


def test_safe_extract_zip_extracts_valid_nested_files(tmp_path: Path):
    zpath = tmp_path / "good.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.mkdir("nested")
        zf.writestr("root.txt", "hello")
        zf.writestr("nested/data.csv", "a,b\n1,2\n")

    dest = tmp_path / "out"
    extracted = safe_extract_zip(zpath, dest)
    assert extracted == [
        (dest / "root.txt").resolve(),
        (dest / "nested" / "data.csv").resolve(),
    ]
    assert (dest / "root.txt").read_text() == "hello"
    assert (dest / "nested" / "data.csv").read_text() == "a,b\n1,2\n"


def test_fetch_https_file_rejects_plain_http(tmp_path: Path):
    with pytest.raises(ValueError, match="HTTPS"):
        fetch_https_file("http://example.com/data.zip", tmp_path / "data.zip")


def test_fetch_https_file_rejects_redirect_to_http(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.scheme == "https":
            return httpx.Response(302, headers={"Location": "http://example.com/plain.zip"})
        return httpx.Response(200, content=b"should never be reached")

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    dest = tmp_path / "data.zip"
    with pytest.raises(ValueError, match="HTTPS"):
        fetch_https_file("https://example.com/data.zip", dest, client=client)
    assert not dest.exists()


def test_fetch_https_file_enforces_max_bytes_stream_and_content_length(tmp_path: Path):
    # Streaming body exceeding max_bytes without Content-Length
    def stream_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 100)

    client_stream = httpx.Client(transport=httpx.MockTransport(stream_handler))
    dest_stream = tmp_path / "too_big_stream.bin"
    with pytest.raises(ValueError, match="max_bytes"):
        fetch_https_file(
            "https://example.com/big.bin",
            dest_stream,
            max_bytes=50,
            client=client_stream,
        )
    assert not dest_stream.exists()
    assert list(tmp_path.glob("*.part")) == []

    # Content-Length exceeding max_bytes
    def header_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "500"}, content=b"short")

    client_header = httpx.Client(transport=httpx.MockTransport(header_handler))
    dest_header = tmp_path / "too_big_header.bin"
    with pytest.raises(ValueError, match="max_bytes"):
        fetch_https_file(
            "https://example.com/big_hdr.bin",
            dest_header,
            max_bytes=50,
            client=client_header,
        )
    assert not dest_header.exists()


def test_fetch_https_file_retries_transient_errors_and_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("receptor_geoparquet.fetchers.http.time.sleep", lambda _: None)
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("transient network error")
        if attempts == 2:
            return httpx.Response(503, text="Service Unavailable")
        return httpx.Response(200, content=b"valid payload")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "sub" / "payload.bin"
    result = fetch_https_file(
        "https://example.com/payload.bin",
        dest,
        max_retries=2,
        client=client,
    )
    assert result == dest
    assert attempts == 3
    assert dest.read_bytes() == b"valid payload"


def test_fetch_https_file_does_not_retry_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("receptor_geoparquet.fetchers.http.time.sleep", lambda _: None)
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(404, text="Not Found")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "missing.bin"
    with pytest.raises(httpx.HTTPStatusError):
        fetch_https_file("https://example.com/missing.bin", dest, max_retries=3, client=client)
    assert attempts == 1
    assert not dest.exists()


def test_download_s3_raw_prefix_downloads_matching_objects(tmp_path: Path):
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-west-2")
        s3.create_bucket(
            Bucket="test-raw-bucket",
            CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
        )
        s3.put_object(
            Bucket="test-raw-bucket",
            Key="reference/raw/hifld/hospitals.csv",
            Body=b"id,name\n1,General Hospital\n",
        )
        s3.put_object(
            Bucket="test-raw-bucket",
            Key="reference/raw/hifld/nested/meta.json",
            Body=b'{"source": "hifld"}',
        )
        # Sibling prefix with matching stem should not be downloaded
        s3.put_object(
            Bucket="test-raw-bucket",
            Key="reference/raw/hifld_backup/old.csv",
            Body=b"old",
        )

        dest_dir = tmp_path / "hifld"
        downloaded = download_s3_raw_prefix(
            "s3://test-raw-bucket/reference/raw/",
            "hifld",
            dest_dir,
            s3_client=s3,
        )

        assert downloaded == [
            (dest_dir / "hospitals.csv").resolve(),
            (dest_dir / "nested" / "meta.json").resolve(),
        ]
        assert (dest_dir / "hospitals.csv").read_text() == "id,name\n1,General Hospital\n"
        assert (dest_dir / "nested" / "meta.json").read_text() == '{"source": "hifld"}'
        assert not (dest_dir / "old.csv").exists()


def test_download_s3_raw_prefix_raises_file_not_found_when_empty(tmp_path: Path):
    with mock_aws():
        s3 = boto3.client("s3", region_name="us-west-2")
        s3.create_bucket(
            Bucket="test-raw-bucket",
            CreateBucketConfiguration={"LocationConstraint": "us-west-2"},
        )

        with pytest.raises(FileNotFoundError, match="missing_source"):
            download_s3_raw_prefix(
                "s3://test-raw-bucket/reference/raw",
                "missing_source",
                tmp_path / "out",
                s3_client=s3,
            )


def test_download_s3_raw_prefix_rejects_invalid_uri_and_key_traversal(tmp_path: Path):
    with pytest.raises(ValueError, match="s3://"):
        download_s3_raw_prefix("https://bucket/raw", "hifld", tmp_path / "out")

    mock_s3 = MagicMock()
    mock_s3.list_objects_v2.return_value = {
        "Contents": [{"Key": "reference/raw/hifld/../../escape.csv"}],
        "IsTruncated": False,
    }
    with pytest.raises(ValueError, match="traversal"):
        download_s3_raw_prefix(
            "s3://test-raw-bucket/reference/raw",
            "hifld",
            tmp_path / "out",
            s3_client=mock_s3,
        )


def test_fetch_https_file_raises_after_exhausting_retries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("receptor_geoparquet.fetchers.http.time.sleep", lambda _: None)
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(502, text="Bad Gateway")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    dest = tmp_path / "fail.bin"
    with pytest.raises(httpx.HTTPStatusError):
        fetch_https_file("https://example.com/fail.bin", dest, max_retries=2, client=client)
    assert attempts == 3
    assert not dest.exists()


def test_download_s3_raw_prefix_handles_pagination_and_pipeline_config(tmp_path: Path):
    cfg = PipelineConfig(
        raw_s3_prefix="s3://test-raw-bucket/reference/raw",
        output_s3_uri="s3://test-raw-bucket/reference/receptors.parquet",
        http_timeout_s=15.0,
        max_download_bytes=128,
    )

    def fake_download_file(_bucket: str, key: str, filename: str) -> None:
        Path(filename).write_text(f"downloaded:{key}")

    mock_s3 = MagicMock()
    mock_s3.list_objects_v2.side_effect = [
        {
            "Contents": [
                {"Key": "reference/raw/ssa_clues/"},
                {"Key": "reference/raw/ssa_clues/p1.csv"},
            ],
            "IsTruncated": True,
            "NextContinuationToken": "tok-2",
        },
        {
            "Contents": [{"Key": "reference/raw/ssa_clues/p2.csv"}],
            "IsTruncated": False,
        },
    ]
    mock_s3.download_file.side_effect = fake_download_file

    dest = tmp_path / "ssa"
    files = download_s3_raw_prefix(cfg.raw_s3_prefix, "ssa_clues", dest, s3_client=mock_s3)
    assert files == [(dest / "p1.csv").resolve(), (dest / "p2.csv").resolve()]
    assert (dest / "p1.csv").read_text() == "downloaded:reference/raw/ssa_clues/p1.csv"
    assert (dest / "p2.csv").read_text() == "downloaded:reference/raw/ssa_clues/p2.csv"

    def ok_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"ok")

    client = httpx.Client(transport=httpx.MockTransport(ok_handler))
    out_file = fetch_https_file(
        "https://example.com/ok.txt",
        tmp_path / "ok.txt",
        timeout_s=cfg.http_timeout_s,
        max_bytes=cfg.max_download_bytes,
        client=client,
    )
    assert out_file.read_bytes() == b"ok"
