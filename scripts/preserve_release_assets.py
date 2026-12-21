#!/usr/bin/env python3
"""Reject a retry whose assets differ from an existing publication, or check completion."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from generate_release_manifest import TARGETS, validate_manifest


def release_is_complete(tag: str, repo: str) -> bool:
    """Return True iff a non-draft GitHub Release already has a valid manifest and all 6 assets."""
    result = subprocess.run(
        ["gh", "api", f"repos/{repo}/releases/tags/{tag}"],
        text=True, capture_output=True, timeout=120,
    )
    if result.returncode:
        if "(HTTP 404)" in result.stderr:
            return False
        raise RuntimeError(result.stderr.strip())
    published = json.loads(result.stdout)
    if published.get("draft"):
        return False
    if bool(published.get("prerelease")) != ("-" in tag):
        return False
    assets_by_name = {asset["name"]: asset for asset in published.get("assets", [])}
    expected_names = {f"vera-{target}.{ext}" for target, ext in TARGETS.items()}
    if "release-manifest.json" not in assets_by_name or not expected_names.issubset(assets_by_name):
        return False
    with tempfile.TemporaryDirectory() as temporary:
        subprocess.run([
            "gh", "release", "download", tag, "--repo", repo,
            "--pattern", "release-manifest.json", "--dir", temporary, "--clobber",
        ], check=True, timeout=120)
        manifest_path = Path(temporary) / "release-manifest.json"
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                return False
            validate_manifest(existing, tag, repo)
        except (ValueError, TypeError, AttributeError, KeyError):
            return False
        for asset_spec in existing["assets"].values():
            name = asset_spec["archive"]
            published_asset = assets_by_name.get(name)
            if published_asset is None or published_asset.get("size") != asset_spec["size"]:
                return False
            digest = published_asset.get("digest")
            if digest:
                if digest != f"sha256:{asset_spec['sha256']}":
                    return False
                continue
            subprocess.run([
                "gh", "release", "download", tag, "--repo", repo,
                "--pattern", name, "--dir", temporary, "--clobber",
            ], check=True, timeout=120)
            archive_path = Path(temporary) / name
            with archive_path.open("rb") as source:
                checksum = hashlib.file_digest(source, "sha256").hexdigest()
            if checksum != asset_spec["sha256"] or archive_path.stat().st_size != asset_spec["size"]:
                return False
    return True


def preserve_assets(directory: Path, tag: str, repo: str) -> None:
    result = subprocess.run(
        ["gh", "api", f"repos/{repo}/releases/tags/{tag}"],
        text=True, capture_output=True, timeout=120,
    )
    if result.returncode:
        if "(HTTP 404)" in result.stderr:
            return
        raise RuntimeError(result.stderr.strip())
    published = json.loads(result.stdout)
    candidate = json.loads((directory / "release-manifest.json").read_text(encoding="utf-8"))
    validate_manifest(candidate, tag, repo)
    expected = {asset["archive"]: asset for asset in candidate["assets"].values()}
    with tempfile.TemporaryDirectory() as temporary:
        for asset in published["assets"]:
            name = asset["name"]
            if name not in expected and name != "release-manifest.json":
                continue
            if name in expected and asset.get("digest"):
                wanted = expected[name]
                if asset["digest"] != f"sha256:{wanted['sha256']}" or asset["size"] != wanted["size"]:
                    raise ValueError(f"published asset differs: {name}; preserve the existing release")
                continue
            subprocess.run([
                "gh", "release", "download", tag, "--repo", repo,
                "--pattern", name, "--dir", temporary, "--clobber",
            ], check=True, timeout=120)
            path = Path(temporary) / name
            if name == "release-manifest.json":
                existing = json.loads(path.read_text(encoding="utf-8"))
                validate_manifest(existing, tag, repo)
                if existing["assets"] != candidate["assets"]:
                    raise ValueError("published manifest differs; retry the failed publication job instead")
            else:
                with path.open("rb") as source:
                    checksum = hashlib.file_digest(source, "sha256").hexdigest()
                if checksum != expected[name]["sha256"] or path.stat().st_size != expected[name]["size"]:
                    raise ValueError(f"published asset differs: {name}; preserve the existing release")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--check-complete":
        print(str(release_is_complete(sys.argv[2], sys.argv[3])).lower())
    else:
        preserve_assets(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
