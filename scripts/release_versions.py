#!/usr/bin/env python3
"""Select and order release versions by SemVer across publication channels."""

from __future__ import annotations

import json
import re
import subprocess
import sys

SEMVER_TAG_RE = re.compile(
    r"^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-([0-9A-Za-z.-]+))?$"
)


def parse_semver_tag(tag: str) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]] | None:
    """Return a SemVer 2.0 sortable key for a release tag, or None if invalid.

    Stable releases sort strictly after any prerelease of the same core version
    (is_stable = 1 vs 0). Prerelease identifiers compare numerically when pure
    digits and lexicographically otherwise, with numeric < alphanumeric.
    """
    match = SEMVER_TAG_RE.fullmatch(tag.strip())
    if not match:
        return None
    major, minor, patch = int(match.group(1)), int(match.group(2)), int(match.group(3))
    prerelease = match.group(4)
    if prerelease is None:
        return (major, minor, patch, 1, ())
    parts: list[tuple[int, int | str]] = []
    for ident in prerelease.split("."):
        if not ident:
            return None
        if ident.isdigit():
            if len(ident) > 1 and ident.startswith("0"):
                return None
            parts.append((0, int(ident)))
        else:
            parts.append((1, ident))
    return (major, minor, patch, 0, tuple(parts))


def previous_tag(tags: list[str], target_tag: str) -> str | None:
    """Return the highest SemVer tag strictly less than target_tag.

    When target_tag is a stable release, prerelease tags are excluded so a
    stable release compares against the prior stable release instead of an RC.
    """
    target_key = parse_semver_tag(target_tag)
    if target_key is None:
        raise ValueError(f"invalid SemVer release tag: {target_tag}")
    target_is_stable = target_key[3] == 1
    candidates: list[tuple[tuple[int, int, int, int, tuple[tuple[int, int | str], ...]], str]] = []
    for tag in tags:
        key = parse_semver_tag(tag)
        if key is None or key >= target_key:
            continue
        if target_is_stable and key[3] == 0:
            continue
        candidates.append((key, tag.strip()))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def newest_stable(releases: list[dict]) -> str | None:
    versions = {}
    for release in releases:
        tag = release.get("tag_name", "")
        match = re.fullmatch(r"v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", tag)
        if match and not release.get("draft") and not release.get("prerelease"):
            versions[tuple(map(int, match.groups()))] = tag
    return versions[max(versions)] if versions else None


def published_releases(repo: str) -> list[dict]:
    pages = json.loads(subprocess.check_output(
        ["gh", "api", "--paginate", "--slurp", f"repos/{repo}/releases?per_page=100"],
        text=True, timeout=120,
    ))
    return [release for page in pages for release in page]


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--prev-tag":
        tags = [line.strip() for line in sys.stdin if line.strip()]
        prev = previous_tag(tags, sys.argv[2])
        if prev:
            print(prev)
        return 0
    releases = published_releases(sys.argv[1])
    if sys.argv[3:] == ["--candidate"]:
        releases.append({"tag_name": sys.argv[2]})
    print(str(sys.argv[2] == newest_stable(releases)).lower())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
