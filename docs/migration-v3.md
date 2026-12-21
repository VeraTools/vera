# Upgrading from v2.x to v3.0.0

Vera v3.0.0 retires `sqlite-vec` dual storage, hardens Docker/MCP/serve defaults, and tightens credential and CLI safety checks.

**What to do:**

- Rebuild every existing index (including external `--also` indexes) with `vera index <path>`.
- Update Docker mounts/flags for non-root `USER vera` (UID 10001) and `VERA_HOME=/var/cache/vera`.
- Set `VERA_MCP_ALLOWED_ROOTS` if `vera mcp` needs to query external repositories.

## Index format v3 (rebuild required)

`sqlite-vec` dual storage has been retired in favor of immutable generation-named flat SIMD vector files (`vectors.<gen>.f32`/`.tombs`) with atomic manifest publication. `VERA_VECTOR_SCAN` is removed.

Pre-v3 indexes (CPU and GPU alike) must be rebuilt once:

```bash
vera index <path>
```

Because format v2 is rejected as outdated, `--replace` is not required when rebuilding a pre-v3 index.

## Docker images

All Docker images (`cpu`, `cuda`, `rocm`, `openvino`) now run as non-root `USER vera` (UID 10001) with `VERA_HOME=/var/cache/vera`.

- On Linux hosts, pass `--user "$(id -u):$(id -g)"` so `.vera/` stays owned by your user.
- For GPU images (`/dev/kfd`, `/dev/dri`), also add `--group-add` for the host device groups (for example `--group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)"`).
- If you previously mounted a cache volume at `/root/.vera` or `/root/.local/share/vera`, mount it at `/var/cache/vera` instead and chown root-owned contents to UID/GID 10001 (see the `chown` command in [Docker: Keep downloaded models between runs](docker.md#keep-downloaded-models-between-runs)), or run with `--user` matching the volume owner.

See [Docker](docker.md) for updated examples.

## `vera mcp` root restriction and read-only tools

By default, `vera mcp` restricts `repo`, `repos`, and the legacy `path` repository argument of `get_stats` and `get_overview` to the server's workspace. To allow external indexed repositories, set `VERA_MCP_ALLOWED_ROOTS` to a `PATH`-separated list of directories (or `*`), for example `"env": { "VERA_MCP_ALLOWED_ROOTS": "/path/to/deps:/path/to/other-repo" }`.

Read-only tools (`get_stats`, `get_overview`, `regex_search`, `explain_path`) no longer auto-index or seed linked worktrees. See [MCP](mcp.md).

## Origin-bound saved credentials

Saved API keys in `credentials.json` are now bound to their saved endpoint origin (`scheme://host:port`). Overriding `EMBEDDING_MODEL_BASE_URL` or `RERANKER_MODEL_BASE_URL` to a different origin no longer inherits the saved key; export the matching `*_API_KEY` variable or re-run `vera setup --api`.

## `vera serve` auth and request limits

Passing an empty `--api-key ""` or `VERA_SERVE_KEY=""` now fails at startup instead of silently disabling authentication. Omit the flag/variable to run without auth.

Request limits are now enforced at `2 MiB` max body size, `2048` max inputs per `/v1/embeddings` request, and `1000` max documents per `/v1/rerank` request.

## CLI contract hardening

- `vera doctor` in API mode (including when no backend is saved) exits `1` when no `EMBEDDING_MODEL_*` variables are set.
- `vera references --callees --receiver` is rejected at parse time.
- `vera upgrade --apply` requires verified `install.json` provenance matching the running binary.
- `vera agent install`/`remove` and `vera uninstall` refuse symlinked directories and non-Vera directories lacking Vera ownership markers.
