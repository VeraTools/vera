from __future__ import annotations

from contextlib import contextmanager
import hashlib
import itertools
import json
import os
import platform
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
from urllib.error import HTTPError
from urllib.parse import urlparse
import zipfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


DEFAULT_REPO = "VeraTools/Vera"
MAX_REDIRECTS = 5
REQUEST_TIMEOUT = 30
DOWNLOAD_TIMEOUT = 180
LOCK_WAIT_TIMEOUT = 300.0
LOCK_STALE_SECONDS = 240.0
MAX_MANIFEST_BYTES = 1024 * 1024
MAX_ARCHIVE_BYTES = 512 * 1024 * 1024
MAX_BINARY_BYTES = 512 * 1024 * 1024
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def package_version() -> str:
    # Release builds retain the exact tag; PyPI normalizes prerelease versions.
    release_version = Path(__file__).with_name("release-version.txt")
    if release_version.is_file():
        return release_version.read_text(encoding="utf-8").strip()
    try:
        return version("vera-ai")
    except PackageNotFoundError:
        pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
        for line in pyproject.read_text(encoding="utf-8").splitlines():
            if line.startswith("version = "):
                return line.split("=", 1)[1].strip().strip('"')
        raise


def _detect_musl() -> bool:
    if platform.system().lower() != "linux":
        return False
    try:
        result = subprocess.run(
            ["ldd", "--version"], capture_output=True, text=True, check=False, timeout=5,
        )
        combined = (result.stdout or "") + (result.stderr or "")
        lowered = combined.lower()
        if "musl" in lowered:
            return True
        if "glibc" in lowered or "gnu libc" in lowered:
            return False
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        return any(e.startswith("ld-musl-") for e in os.listdir("/lib"))
    except OSError:
        return False


def resolve_target() -> str:
    override = os.environ.get("VERA_TARGET")
    if override:
        return override

    system = platform.system().lower()
    machine = platform.machine().lower()

    if (system, machine) in {("linux", "x86_64"), ("linux", "amd64")}:
        return "x86_64-unknown-linux-musl" if _detect_musl() else "x86_64-unknown-linux-gnu"

    targets = {
        ("linux", "aarch64"): "aarch64-unknown-linux-gnu",
        ("linux", "arm64"): "aarch64-unknown-linux-gnu",
        ("darwin", "x86_64"): "x86_64-apple-darwin",
        ("darwin", "arm64"): "aarch64-apple-darwin",
        ("windows", "amd64"): "x86_64-pc-windows-msvc",
        ("windows", "x86_64"): "x86_64-pc-windows-msvc",
    }

    try:
        return targets[(system, machine)]
    except KeyError as exc:
        raise RuntimeError(f"unsupported platform: {platform.system()}/{platform.machine()}") from exc


def default_release_base_url() -> str:
    return os.environ.get("VERA_RELEASE_BASE_URL", f"https://github.com/{DEFAULT_REPO}")


def manifest_url() -> str:
    return os.environ.get(
        "VERA_MANIFEST_URL",
        f"{default_release_base_url()}/releases/download/v{package_version()}/release-manifest.json",
    )


def cache_version_dir(version_value: str) -> str:
    custom_manifest = os.environ.get("VERA_MANIFEST_URL")
    if not custom_manifest:
        return version_value
    suffix = hashlib.sha256(custom_manifest.encode("utf-8")).hexdigest()[:12]
    return f"{version_value}+m.{suffix}"


def vera_home() -> Path:
    override = os.environ.get("VERA_HOME", "")
    if override.strip():
        return Path(os.path.abspath(override))
    home = Path.home()
    legacy = home / ".vera"
    try:
        if any(not entry.name.startswith(".") and entry.name != "update-check.json" for entry in legacy.iterdir()):
            return legacy
    except FileNotFoundError:
        pass
    system = platform.system().lower()
    if system == "windows":
        data = os.environ.get("APPDATA")
        return Path(data) / "vera" if data else legacy
    if system == "darwin":
        return home / "Library" / "Application Support" / "vera"
    data = os.environ.get("XDG_DATA_HOME", "")
    return (Path(data) if Path(data).is_absolute() else home / ".local" / "share") / "vera"


def install_metadata_path() -> Path:
    return vera_home() / "install.json"


def detect_wrapper_install_method() -> str | None:
    explicit = os.environ.get("VERA_INSTALL_METHOD")
    if explicit in {"pip", "uv"}:
        return explicit

    if any(
        os.environ.get(name)
        for name in ("UV", "UV_CACHE_DIR", "UV_TOOL_DIR", "UV_TOOL_BIN_DIR")
    ):
        return "uv"

    return "pip"


def read_install_metadata() -> dict[str, object]:
    path = install_metadata_path()
    if not path.exists():
        return {}

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


_METADATA_TEMP_COUNTER = itertools.count(1)


def write_install_metadata(
    *,
    install_method: str | None,
    version_value: str | None,
    binary_path: Path | None,
    target: str | None = None,
    preserve_install_method: bool = False,
) -> None:
    path = install_metadata_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    current = read_install_metadata()
    effective_method = (
        (current.get("install_method") or install_method)
        if preserve_install_method
        else (install_method or current.get("install_method"))
    )
    payload = {
        "install_method": effective_method,
        "version": version_value or current.get("version"),
        "binary_path": str(binary_path) if binary_path is not None else current.get("binary_path"),
        "target": target or current.get("target"),
        "manifest_url": os.environ.get("VERA_MANIFEST_URL"),
        "requested_version": package_version(),
    }
    tmp_path = path.with_suffix(f".tmp.{os.getpid()}.{next(_METADATA_TEMP_COUNTER)}")
    try:
        tmp_path.write_text(f"{json.dumps(payload, indent=2)}\n", encoding="utf-8")
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def preferred_bin_dirs() -> list[Path]:
    override = os.environ.get("VERA_USER_BIN_DIR")
    if override:
        return [Path(override).expanduser()]

    home = Path.home()
    if os.name == "nt":
        return [
            home / "AppData" / "Roaming" / "npm",
            home / "AppData" / "Local" / "Programs" / "Vera" / "bin",
        ]

    return [home / ".local" / "bin", home / ".cargo" / "bin", home / "bin"]


def path_entries() -> set[Path]:
    entries = os.environ.get("PATH", "").split(os.pathsep)
    return {Path(entry).expanduser().resolve() for entry in entries if entry}


def pick_user_bin_dir() -> Path:
    entries = path_entries()
    for candidate in preferred_bin_dirs():
        resolved = candidate.expanduser().resolve()
        if resolved in entries:
            return resolved
    return preferred_bin_dirs()[0].expanduser().resolve()


def binary_name() -> str:
    return "vera.exe" if os.name == "nt" else "vera"


def shim_name() -> str:
    return "vera.cmd" if os.name == "nt" else "vera"


class LimitedRedirects(urllib.request.HTTPRedirectHandler):
    max_redirections = MAX_REDIRECTS

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            previous_scheme = urlparse(req.full_url).scheme
            validate_url(newurl, previous_scheme=previous_scheme)
        except Exception:
            fp.close()
            raise
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def validate_url(url: str, *, previous_scheme: str | None = None) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"https", "http"}:
        raise RuntimeError("release downloads require an HTTP or HTTPS URL")
    if previous_scheme == "https" and parsed.scheme == "http":
        raise RuntimeError("release download refused HTTPS to HTTP redirect downgrade")
    host = (parsed.hostname or "").lower()
    if parsed.scheme == "http" and host not in LOOPBACK_HOSTS:
        raise RuntimeError("release downloads require HTTPS (HTTP is only allowed for loopback hosts)")


def response_chunks(response, limit: int, deadline: float):
    size = 0
    while True:
        if time.monotonic() > deadline:
            raise TimeoutError("release download timed out")
        chunk = response.read1(64 * 1024)
        if not chunk:
            break
        size += len(chunk)
        if size > limit:
            raise RuntimeError("release response exceeds its size limit")
        yield chunk


def open_response(url: str):
    validate_url(url)
    opener = urllib.request.build_opener(LimitedRedirects())
    try:
        return opener.open(url, timeout=REQUEST_TIMEOUT)
    except HTTPError as error:
        error.close()
        raise RuntimeError(f"release request failed: HTTP {error.code}") from error


def read_json(url: str) -> dict[str, object]:
    deadline = time.monotonic() + REQUEST_TIMEOUT
    with open_response(url) as response:
        payload = b"".join(response_chunks(response, MAX_MANIFEST_BYTES, deadline))
    return json.loads(payload.decode("utf-8"))


def load_manifest() -> dict[str, object]:
    manifest = read_json(manifest_url())
    if not isinstance(manifest, dict):
        raise RuntimeError("invalid release manifest")
    version_value = manifest.get("version")
    if not isinstance(version_value, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.-]+)?", version_value):
        raise RuntimeError("invalid release version")
    if not os.environ.get("VERA_MANIFEST_URL") and version_value != package_version():
        raise RuntimeError(f"requested Vera {package_version()}, manifest contains {version_value}")
    return manifest


def download_file(url: str, destination: Path, expected_size: int) -> None:
    deadline = time.monotonic() + DOWNLOAD_TIMEOUT
    try:
        with open_response(url) as response, destination.open("xb") as handle:
            for chunk in response_chunks(response, expected_size, deadline):
                handle.write(chunk)
        if destination.stat().st_size != expected_size:
            raise RuntimeError("release archive size mismatch")
    except BaseException:
        destination.unlink(missing_ok=True)
        raise


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_member(name: str) -> bool:
    return bool(name) and not name.startswith("/") and "\\" not in name and all(
        part not in {"..", ".", ""} for part in name.rstrip("/").split("/")
    ) and ":" not in name and "\x00" not in name


def extract_archive(archive_path: Path, destination: Path, target: str) -> None:
    expected = f"vera-{target}/{binary_name()}"
    if archive_path.suffix == ".zip":
        with zipfile.ZipFile(archive_path) as archive:
            entries = archive.infolist()
            if len(entries) > 1024 or sum(entry.file_size for entry in entries) > MAX_BINARY_BYTES:
                raise RuntimeError("release archive exceeds its size limit")
            names = set()
            for entry in entries:
                mode = entry.external_attr >> 16
                if entry.filename in names or not safe_member(entry.filename) or stat.S_ISLNK(mode) or (
                    stat.S_IFMT(mode) not in {0, stat.S_IFREG, stat.S_IFDIR}
                ):
                    raise RuntimeError("unsafe release archive member")
                names.add(entry.filename)
            matches = [entry for entry in entries if entry.filename == expected and not entry.is_dir()
                       and stat.S_IFMT(entry.external_attr >> 16) != stat.S_IFDIR]
            if len(matches) != 1:
                raise RuntimeError("release archive must contain exactly one Vera binary")
            entry = matches[0]
            with archive.open(entry) as source:
                copy_binary(source, destination, entry.file_size)
        return

    with tarfile.open(archive_path, "r|gz") as archive:
        matches = 0
        expanded = 0
        names = set()
        for entry in archive:
            if entry.name in names or len(names) >= 1024 or not safe_member(entry.name) or not (entry.isfile() or entry.isdir()):
                raise RuntimeError("unsafe release archive member")
            names.add(entry.name)
            expanded += entry.size
            if expanded > MAX_BINARY_BYTES or entry.size < 0 or (entry.isdir() and entry.size):
                raise RuntimeError("release archive exceeds its size limit")
            if entry.name == expected and entry.isfile():
                matches += 1
                with archive.extractfile(entry) as source:
                    copy_binary(source, destination, entry.size)
        if matches != 1:
            raise RuntimeError("release archive must contain exactly one Vera binary")


def copy_binary(source, destination: Path, size: int) -> None:
    if not 0 < size <= MAX_BINARY_BYTES:
        raise RuntimeError("invalid release binary size")
    with destination.open("xb") as output:
        remaining = size
        while remaining:
            chunk = source.read(min(remaining, 64 * 1024))
            if not chunk:
                raise RuntimeError("incomplete release binary")
            output.write(chunk)
            remaining -= len(chunk)


def shim_contents(binary_path: str, windows: bool) -> str:
    if windows:
        escaped_path = binary_path.replace("%", "%%")
        return f'@echo off\r\nsetlocal DisableDelayedExpansion\r\n"{escaped_path}" %*\r\n'
    quoted = "'" + binary_path.replace("'", "'\"'\"'") + "'"
    return f'#!/bin/sh\nexec {quoted} "$@"\n'


def shim_target(text: str) -> str | None:
    if text.startswith("#!/bin/sh\nexec ") and text.endswith(' "$@"\n'):
        word = text[15:-6]
        if word.startswith("'") and word.endswith("'"):
            parts = word[1:-1].split("'\"'\"'")
            if all("'" not in part for part in parts):
                return "'".join(parts) or None
        elif word.startswith('"') and word.endswith('"'):
            target = word[1:-1]
            return target if target and not any(ch in target for ch in '$`\\"') else None
        elif re.fullmatch(r"[A-Za-z0-9@%+=:,./_-]+", word):
            return word
    for setlocal in (True, False):
        head = '@echo off\r\n' + ('setlocal DisableDelayedExpansion\r\n' if setlocal else '') + '"'
        if text.startswith(head) and text.endswith('" %*\r\n'):
            target = text[len(head):-6]
            # cmd expands a lone `%`; only the escaped form may carry a literal one.
            if '"' in target or "%" in (target.replace("%%", "") if setlocal else target):
                return None
            return (target.replace("%%", "%") if setlocal else target) or None
    return None


def is_release_binary(target: str, home: Path) -> bool:
    # Releases live at <home>/bin/<version>/<target>/<binary>. The legacy home
    # counts too: an older uninstall could leave its shim behind.
    try:
        parts = Path(target).relative_to(os.path.abspath(home / "bin")).parts
    except ValueError:
        return False
    return len(parts) == 3 and parts[2] == binary_name()


def create_shim(binary_path: Path) -> Path | None:
    bin_dir = pick_user_bin_dir()
    bin_dir.mkdir(parents=True, exist_ok=True)
    shim_path = bin_dir / shim_name()
    if shim_path.absolute() == binary_path.absolute():
        return shim_path
    contents = shim_contents(str(binary_path), os.name == "nt")
    try:
        info = shim_path.lstat()
        try:
            current = shim_path.read_bytes().decode("utf-8") if stat.S_ISREG(info.st_mode) else ""
        except (OSError, UnicodeDecodeError):
            current = ""
        target = shim_target(current)
        target = os.path.normpath(target) if target and os.path.isabs(target) else None
        if not target or not any(is_release_binary(target, home) for home in (vera_home(), Path.home() / ".vera")):
            print(
                f"Left {shim_path} in place because Vera did not create it. "
                f"Run {binary_path} directly, or remove that file and install again.",
                file=sys.stderr,
            )
            return None
        if current == contents:
            return shim_path
    except FileNotFoundError:
        pass
    with tempfile.NamedTemporaryFile(prefix=".vera-shim-", dir=bin_dir, delete=False) as handle:
        staged_shim = Path(handle.name)
        handle.write(contents.encode("utf-8"))
    try:
        if os.name != "nt":
            staged_shim.chmod(0o755)
        staged_shim.replace(shim_path)
    finally:
        staged_shim.unlink(missing_ok=True)
    return shim_path


def verify_cached_binary(
    binary_path: Path,
    version_value: str,
    target: str,
    expected_sha256: str | None = None,
    expected_archive_sha256: str | None = None,
) -> bool:
    try:
        receipt_path = Path(f"{binary_path}.receipt.json")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        info = binary_path.lstat()
        if not isinstance(receipt, dict) or not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            return False
        if (
            receipt.get("version") != version_value
            or receipt.get("target") != target
            or receipt.get("size") != info.st_size
        ):
            return False
        if expected_sha256 is not None and receipt.get("sha256") != expected_sha256:
            return False
        if expected_archive_sha256 is not None and receipt.get("archive_sha256") != expected_archive_sha256:
            return False
        if isinstance(receipt.get("mtime_ns"), str) and receipt["mtime_ns"] == str(info.st_mtime_ns):
            return True
        if receipt.get("sha256") != sha256(binary_path):
            return False
        try:
            updated = dict(receipt)
            updated["mtime_ns"] = str(info.st_mtime_ns)
            tmp = receipt_path.with_name(f"{receipt_path.name}.tmp.{os.getpid()}.{next(_METADATA_TEMP_COUNTER)}")
            tmp.write_text(json.dumps(updated), encoding="utf-8")
            tmp.replace(receipt_path)
        except OSError:
            pass
        return True
    except (OSError, ValueError):
        return False


def cached_binary(target: str, requested_version: str) -> tuple[Path, str] | None:
    version_value = requested_version
    if os.environ.get("VERA_MANIFEST_URL"):
        metadata = read_install_metadata()
        if metadata.get("manifest_url") != manifest_url() or metadata.get("requested_version") != requested_version:
            return None
        version_value = metadata.get("version", "")
        if not isinstance(version_value, str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+(?:-[A-Za-z0-9.-]+)?", version_value):
            return None
    binary_path = vera_home() / "bin" / cache_version_dir(version_value) / target / binary_name()
    if verify_cached_binary(binary_path, version_value, target):
        return binary_path, version_value
    return None


def _pid_is_dead(pid: object) -> bool:
    if type(pid) is not int or pid <= 0 or os.name == "nt":
        return False
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


def _is_lock_stale(lock_path: Path) -> tuple[bool, str | None]:
    info = lock_path.lstat()
    if stat.S_ISLNK(info.st_mode):
        return True, None
    token: str | None = None
    data = None
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("token"), str):
            token = data["token"]
    except (OSError, ValueError):
        pass
    if (time.time() - info.st_mtime) > LOCK_STALE_SECONDS:
        return True, token
    if os.name != "nt" and isinstance(data, dict) and _pid_is_dead(data.get("pid")):
        return True, token
    return False, token


def _try_reclaim_stale_lock(lock_path: Path, expected_token: str | None) -> None:
    reclaim_path = lock_path.with_name(f"{lock_path.name}.reclaim")
    try:
        rfd = os.open(reclaim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(rfd)
    except FileExistsError:
        try:
            if (time.time() - reclaim_path.stat().st_mtime) > 30.0:
                reclaim_path.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        return
    try:
        try:
            still_stale, current_token = _is_lock_stale(lock_path)
        except FileNotFoundError:
            return
        if still_stale and current_token == expected_token:
            lock_path.unlink(missing_ok=True)
    finally:
        reclaim_path.unlink(missing_ok=True)


@contextmanager
def acquire_install_lock(install_dir: Path):
    lock_path = install_dir / ".install.lock"
    token = f"{os.getpid()}-{time.time_ns()}-{os.urandom(8).hex()}"
    deadline = time.monotonic() + LOCK_WAIT_TIMEOUT
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                payload = json.dumps(
                    {"pid": os.getpid(), "token": token, "created_at": time.time()}
                ).encode("utf-8")
                os.write(fd, payload)
            except BaseException:
                os.close(fd)
                lock_path.unlink(missing_ok=True)
                raise
            os.close(fd)
            break
        except FileExistsError:
            try:
                stale, stale_token = _is_lock_stale(lock_path)
                if stale:
                    _try_reclaim_stale_lock(lock_path, stale_token)
            except FileNotFoundError:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError(f"timed out waiting for install lock {lock_path}")
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            data = json.loads(lock_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("token") == token:
                lock_path.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass


def finish_install(
    binary_path: Path,
    version_value: str,
    target: str,
    install: bool,
    downloaded: bool = False,
    refresh_metadata: bool = False,
) -> tuple[Path, str]:
    write_launcher = install or not os.path.lexists(pick_user_bin_dir() / shim_name())
    shim_written = False
    if write_launcher:
        shim_path = create_shim(binary_path)
        shim_written = shim_path is not None
        if downloaded and shim_path is not None and shim_path.parent.resolve() not in path_entries():
            print(f"Added Vera to {shim_path.parent}. Add that directory to PATH to run `vera` directly.", file=sys.stderr)
    if write_launcher or downloaded or refresh_metadata:
        write_install_metadata(
            install_method=detect_wrapper_install_method(),
            version_value=version_value,
            binary_path=binary_path,
            target=target,
            preserve_install_method=not shim_written,
        )
    return binary_path, version_value


def ensure_binary_installed(install: bool = False) -> tuple[Path, str]:
    target = resolve_target()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", target):
        raise RuntimeError("invalid release target")
    cached = cached_binary(target, package_version())
    if cached:
        return finish_install(cached[0], cached[1], target, install)
    manifest = load_manifest()
    assets = manifest.get("assets", {})
    asset = assets.get(target) if isinstance(assets, dict) else None
    if not isinstance(asset, dict):
        raise RuntimeError(f"no release asset for target {target}")
    extension = ".zip" if target.endswith("windows-msvc") else ".tar.gz"
    archive_name = f"vera-{target}{extension}"
    expected_size = asset.get("size")
    if asset.get("archive") != archive_name or type(expected_size) is not int or not 0 < expected_size <= MAX_ARCHIVE_BYTES:
        raise RuntimeError("invalid release archive metadata")
    checksum = asset.get("sha256", "")
    if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise RuntimeError("invalid release archive checksum")
    download_url = str(asset["download_url"])
    validate_url(download_url)
    version_value = manifest["version"]
    install_dir = vera_home() / "bin" / cache_version_dir(version_value) / target
    install_dir.mkdir(parents=True, exist_ok=True)
    binary_path = install_dir / binary_name()
    downloaded = False
    with acquire_install_lock(install_dir):
        if verify_cached_binary(binary_path, version_value, target, expected_archive_sha256=checksum):
            refresh = bool(
                os.environ.get("VERA_MANIFEST_URL")
                and read_install_metadata().get("manifest_url") != manifest_url()
            )
            return finish_install(binary_path, version_value, target, install, downloaded=False, refresh_metadata=refresh)
        # Staging on the destination filesystem makes publication atomic.
        with tempfile.TemporaryDirectory(prefix=".install-", dir=install_dir) as temp_dir_str:
            temp_dir = Path(temp_dir_str)
            archive_path = temp_dir / archive_name
            staged_binary = temp_dir / binary_name()
            print(f"Downloading Vera {version_value} for {target}...", file=sys.stderr)
            download_file(download_url, archive_path, expected_size)
            if sha256(archive_path) != checksum:
                raise RuntimeError(f"checksum mismatch for {archive_name}")
            extract_archive(archive_path, staged_binary, target)
            if os.name != "nt":
                staged_binary.chmod(0o755)
            binary_digest = sha256(staged_binary)
            try:
                staged_binary.replace(binary_path)
            except PermissionError:
                if os.name == "nt":
                    try:
                        existing_matches = sha256(binary_path) == binary_digest
                    except OSError:
                        existing_matches = False
                    if existing_matches:
                        existing_info = binary_path.lstat()
                        staged_receipt = temp_dir / "receipt.json"
                        staged_receipt.write_text(json.dumps({
                            "version": version_value,
                            "target": target,
                            "size": existing_info.st_size,
                            "mtime_ns": str(existing_info.st_mtime_ns),
                            "sha256": binary_digest,
                            "archive_sha256": checksum,
                        }), encoding="utf-8")
                        staged_receipt.replace(Path(f"{binary_path}.receipt.json"))
                        refresh = bool(
                            os.environ.get("VERA_MANIFEST_URL")
                            and read_install_metadata().get("manifest_url") != manifest_url()
                        )
                        return finish_install(binary_path, version_value, target, install, downloaded=False, refresh_metadata=refresh)
                raise
            published_info = binary_path.lstat()
            receipt = {
                "version": version_value,
                "target": target,
                "size": published_info.st_size,
                "mtime_ns": str(published_info.st_mtime_ns),
                "sha256": binary_digest,
                "archive_sha256": checksum,
            }
            staged_receipt = temp_dir / "receipt.json"
            staged_receipt.write_text(json.dumps(receipt), encoding="utf-8")
            staged_receipt.replace(Path(f"{binary_path}.receipt.json"))
            downloaded = True
        return finish_install(binary_path, version_value, target, install, downloaded=downloaded)


def run_binary(binary_path: Path, args: list[str]) -> int:
    if os.name != "nt":
        os.execv(str(binary_path), [str(binary_path), *args])
    result = subprocess.run([str(binary_path), *args], check=False)
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


def run() -> int:
    command = sys.argv[1] if len(sys.argv) > 1 else "help"
    rest = sys.argv[2:]
    binary_path, version_value = ensure_binary_installed(install=command == "install")

    if command == "install":
        print(f"Vera {version_value} installed.", file=sys.stderr)
        if not rest and not (sys.stdin.isatty() and sys.stderr.isatty()):
            print("Next, run `vera setup` to choose a search model. Run `vera agent install` in a terminal or `vera agent install --client all --scope global` to install agent skills.", file=sys.stderr)
            return 0
        # Printed first: on Unix the binary replaces this process.
        print("If this is a new install, run `vera setup` afterwards to choose a search model.", file=sys.stderr, flush=True)
        return run_binary(binary_path, ["agent", "install", *rest])

    if command == "help":
        return run_binary(binary_path, ["--help"])

    return run_binary(binary_path, [command, *rest])


def main() -> int:
    try:
        return run()
    except KeyboardInterrupt:
        print("Vera cancelled.", file=sys.stderr)
        return 130
    except Exception as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
