#!/usr/bin/env python3
"""Verify release archives before publication or staging a Docker binary."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

from generate_release_manifest import TARGETS, validate_manifest

ALLOWED_USTAR_TYPES = {b"0", b"\0", b"5"}
MAX_BINARY_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 1024


def _verify_ustar_archive(archive: Path, target: str) -> None:
    """Verify archive contains only ustar regular/dir headers matching vera.js's parser."""
    directory = f"vera-{target}"
    expected = f"{directory}/vera"
    with gzip.open(archive, "rb") as raw:
        chunks: list[bytes] = []
        total = 0
        # Header + padding overhead is small compared to the binary cap.
        max_tar_bytes = MAX_BINARY_BYTES + 16 * 1024 * 1024
        while True:
            chunk = raw.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_tar_bytes:
                raise ValueError(f"decompressed tar stream exceeds size limit in {archive.name}")
            chunks.append(chunk)
        data = b"".join(chunks)
    if len(data) % 512 != 0:
        raise ValueError(f"tar stream is not 512-byte aligned: {archive.name}")
    offset = 0
    found_binary = False
    found_end = False
    seen_names: set[str] = set()
    while offset + 512 <= len(data):
        header = data[offset:offset + 512]
        if header == b"\0" * 512:
            if data[offset:].strip(b"\0"):
                raise ValueError(f"unexpected data after end-of-archive marker in {archive.name}")
            found_end = True
            break
        checksum_field = header[148:156].split(b"\0", 1)[0].strip()
        if not checksum_field or not re.fullmatch(rb"[0-7]+", checksum_field):
            raise ValueError(f"invalid tar header checksum in {archive.name}")
        expected_checksum = int(checksum_field, 8)
        actual_checksum = sum(header[:148]) + (8 * 32) + sum(header[156:])
        if actual_checksum != expected_checksum:
            raise ValueError(f"invalid tar header checksum in {archive.name}")
        magic = header[257:263]
        if magic not in (b"ustar\0", b"ustar "):
            raise ValueError(f"non-ustar tar magic {magic!r} in {archive.name}")
        typeflag = header[156:157]
        if typeflag not in ALLOWED_USTAR_TYPES:
            raise ValueError(f"unsupported tar header typeflag {typeflag!r} in {archive.name}")
        raw_name = header[0:100].split(b"\0", 1)[0].decode("utf-8")
        raw_prefix = header[345:500].split(b"\0", 1)[0].decode("utf-8")
        name = f"{raw_prefix}/{raw_name}" if raw_prefix else raw_name
        size_field = header[124:136].split(b"\0", 1)[0].strip()
        if size_field and not re.fullmatch(rb"[0-7]+", size_field):
            raise ValueError(f"invalid tar member size {size_field!r} in {archive.name}")
        size = int(size_field, 8) if size_field else 0
        if size > MAX_BINARY_BYTES:
            raise ValueError(f"tar member {name!r} exceeds size limit in {archive.name}")
        next_offset = offset + 512 + ((size + 511) // 512) * 512
        if next_offset > len(data):
            raise ValueError(f"truncated tar member in {archive.name}")
        if name in seen_names or len(seen_names) >= MAX_ARCHIVE_ENTRIES:
            raise ValueError(f"duplicate or excessive tar member {name!r} in {archive.name}")
        seen_names.add(name)
        if typeflag == b"5":
            if name.rstrip("/") != directory or size != 0:
                raise ValueError(f"unexpected directory member {name!r} in {archive.name}")
        else:
            if name != expected or size <= 0 or found_binary:
                raise ValueError(f"unexpected file member {name!r} in {archive.name}")
            found_binary = True
        offset = next_offset
    if not found_end:
        raise ValueError(f"missing tar end-of-archive marker in {archive.name}")
    if not found_binary:
        raise ValueError(f"missing binary {expected!r} in {archive.name}")


def _verify_zip_archive(archive: Path, target: str) -> None:
    directory = f"vera-{target}"
    expected = f"{directory}/vera.exe"
    with zipfile.ZipFile(archive, "r") as bundle:
        found_binary = False
        seen_names: set[str] = set()
        for info in bundle.infolist():
            if "\\" in info.filename:
                raise ValueError(f"backslash path in zip member {info.filename!r} in {archive.name}")
            name = info.filename
            if name in seen_names or len(seen_names) >= MAX_ARCHIVE_ENTRIES:
                raise ValueError(f"duplicate or excessive zip member {name!r} in {archive.name}")
            seen_names.add(name)
            if info.is_dir():
                if name.rstrip("/") != directory or info.file_size != 0:
                    raise ValueError(f"unexpected directory member {name!r} in {archive.name}")
                continue
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"symlink member {name!r} in {archive.name}")
            if info.file_size > MAX_BINARY_BYTES:
                raise ValueError(f"zip member {name!r} exceeds size limit in {archive.name}")
            if name != expected or info.file_size <= 0 or found_binary:
                raise ValueError(f"unexpected zip member {name!r} in {archive.name}")
            read_bytes = 0
            with bundle.open(info, "r") as stream:
                while True:
                    chunk = stream.read(65536)
                    if not chunk:
                        break
                    read_bytes += len(chunk)
                    if read_bytes > MAX_BINARY_BYTES:
                        raise ValueError(f"zip member {name!r} exceeds size limit in {archive.name}")
            found_binary = True
        if not found_binary:
            raise ValueError(f"missing binary {expected!r} in {archive.name}")


def verify_all_archives(release_dir: Path, tag: str, repo: str) -> None:
    manifest_path = release_dir / "release-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest, tag, repo)
    for target, ext in TARGETS.items():
        asset = manifest["assets"][target]
        archive = release_dir / asset["archive"]
        if not archive.is_file() or archive.stat().st_size != asset["size"]:
            raise ValueError(f"release archive missing or size mismatch: {asset['archive']}")
        with archive.open("rb") as source:
            checksum = hashlib.file_digest(source, "sha256").hexdigest()
        if checksum != asset["sha256"]:
            raise ValueError(f"release archive checksum mismatch: {asset['archive']}")
        if ext == "tar.gz":
            _verify_ustar_archive(archive, target)
        else:
            _verify_zip_archive(archive, target)


def stage_binary(manifest_path: Path, archive: Path, tag: str, repo: str, output: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest, tag, repo)
    target = "x86_64-unknown-linux-gnu"
    asset = manifest["assets"][target]
    if archive.name != asset["archive"] or archive.stat().st_size != asset["size"]:
        raise ValueError("release archive name or size mismatch")
    with archive.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    if checksum != asset["sha256"]:
        raise ValueError("release archive checksum mismatch")
    directory = f"vera-{target}"
    expected = f"{directory}/vera"
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        binaries = [member for member in members if member.name == expected and member.isfile()]
        if len(binaries) != 1 or binaries[0].size <= 0 or any(
            not (member.name.rstrip("/") == directory and member.isdir())
            and member is not binaries[0] for member in members
        ):
            raise ValueError("unexpected release archive layout")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as destination:
                temporary = Path(destination.name)
                with bundle.extractfile(binaries[0]) as binary:
                    shutil.copyfileobj(binary, destination)
            temporary.chmod(0o755)
            os.replace(temporary, output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--verify-all":
        verify_all_archives(Path(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 6:
        stage_binary(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5]))
    else:
        raise SystemExit(
            "usage: verify_release_archive.py <manifest> <archive> <tag> <repo> <output> | "
            "--verify-all <release-dir> <tag> <repo>"
        )
