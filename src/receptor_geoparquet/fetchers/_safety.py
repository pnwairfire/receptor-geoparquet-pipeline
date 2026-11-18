"""Shared path-traversal validation helpers for fetchers."""

from pathlib import Path, PurePosixPath, PureWindowsPath


def resolve_safe_subpath(
    raw_rel_path: str,
    dest_root: Path,
    *,
    allow_dest_root: bool = False,
    label: str = "Entry",
) -> Path:
    """Resolve `raw_rel_path` beneath `dest_root`, rejecting any path-traversal attempts."""
    normalized = raw_rel_path.replace("\\", "/")
    posix_path = PurePosixPath(normalized)
    win_path = PureWindowsPath(raw_rel_path)

    if (
        not normalized
        or posix_path.is_absolute()
        or win_path.is_absolute()
        or bool(win_path.drive)
        or ".." in posix_path.parts
    ):
        raise ValueError(
            f"{label} attempts path traversal outside destination: {raw_rel_path!r}"
        )

    target = (dest_root / Path(*posix_path.parts)).resolve()
    if not target.is_relative_to(dest_root):
        raise ValueError(
            f"{label} attempts path traversal outside destination: {raw_rel_path!r}"
        )
    if not allow_dest_root and target == dest_root:
        raise ValueError(f"{label} resolves to destination root: {raw_rel_path!r}")
    return target
