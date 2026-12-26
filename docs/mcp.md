# MCP

`vera mcp` runs a Model Context Protocol server over standard input and output, using JSON-RPC.

For agents with shell access, the CLI plus the Vera skill (`vera agent install`) is usually lighter: it loads details on demand instead of registering seven MCP tool schemas upfront (see [Installation](installation.md#set-up-agent-skills)). Use `vera mcp` when your client centers on MCP tools, lacks shell execution, or shares an MCP config across the team.

Vera is listed in the [MCP registry](https://registry.modelcontextprotocol.io) as `io.github.VeraTools/vera`, for clients that install servers from there. Run `vera setup` once before the first search.

## Tools

| Tool | What it does |
|---|---|
| `search_code` | Hybrid keyword and semantic search, with filters, intent, multiple queries, and git scopes. |
| `get_stats` | File count, chunk count, index size, language breakdown, and index health. |
| `get_overview` | Languages, directories, entry points, symbol types, complexity hotspots, and project conventions. |
| `regex_search` | Regular-expression search over indexed files, with surrounding context. |
| `structural_search` | Definitions, environment-variable reads, routes, SQL sites, and explicit implementations. |
| `find_references` | Callers or callees from Vera's stored reference data. |
| `explain_path` | Why a path is or is not indexed: ignore rules, binary detection, size, or default exclusions. |

If neither the server's working directory nor any parent directory has an index, the first call to `search_code`, `structural_search`, or `find_references` builds one (or seeds a linked git worktree from its indexed main checkout) and starts a file watcher. Read-only tools (`get_stats`, `get_overview`, `regex_search`, and `explain_path`) never auto-index or seed worktrees. Search, references, and overview also accept git scopes that limit results to changed files. Result `limit` values are clamped to `1..=200` and `regex_search` `context` lines are clamped to `0..=50`.

A search result can include a second text block with warnings: the index is stale, semantic search was unavailable so results are keyword-only, or the reranker failed so results are not reranked. Each warning names its cause; see [Troubleshooting](troubleshooting.md#keyword-only-results).

### Querying another index

- **Allowing external roots:** By default, `vera mcp` restricts `repo`, `repos`, and the legacy `path` repository argument of `get_stats`/`get_overview` to the server's workspace (its working directory and ancestor index root, if any). Set `VERA_MCP_ALLOWED_ROOTS` to a `PATH`-separated list (`:` on Unix, `;` on Windows), or `*`, to allow external indexed repositories. Run `vera index <repo>` first.
- **Single `repo`:** All seven tools accept an optional `repo` string (absolute or relative to the server's working directory). A different repository is never auto-indexed, worktree-seeded, or watched; filters, relative paths, and staleness checks use that repository.
- **Multi-repo `repos`:** `search_code` accepts `repos` (up to 8 total indexes merged by rank with a one-place head start for the main repository). Each result gains a `repo` field while `file_path` stays relative to that root. Entries must fall within allowed roots and cannot be combined with git scopes; a repository that fails during search is reported in warnings while other results still return.

Allow external roots in your MCP client config:

```json
{
  "mcpServers": {
    "vera": {
      "command": "vera",
      "args": ["mcp"],
      "env": {
        "VERA_MCP_ALLOWED_ROOTS": "/path/to/deps:/path/to/other-repo"
      }
    }
  }
}
```

Or with Claude Code:

```bash
claude mcp add -e VERA_MCP_ALLOWED_ROOTS=/path/to/deps:/path/to/other-repo vera -- vera mcp
```

Example `search_code` arguments:

```json
{"repo":"/home/user/.cargo/registry/src","query":"retry backoff"}
```

```json
{"query":"retry backoff","repos":["/home/user/.cargo/registry/src"]}
```

## Runtime lifecycle

`vera mcp` shares one Tokio runtime and loaded embedding provider across search, auto-indexing, worktree seeding, and background file watchers (capped at 8 active watchers, LRU-evicted). When the client closes stdin, all active watchers cancel in-flight updates cooperatively and join before exit. For local models, cached inference sessions (including the cross-encoder reranker) are evicted automatically once unused for at least 15 minutes (checked every 15 minutes); override with `VERA_MCP_IDLE_TIMEOUT_SECS` (`0` disables idle eviction).

## Client setup

The server uses the backend saved by `vera setup`, unless `VERA_BACKEND` is set (the Docker images set it). Configure a backend first.

By default, the server works on the project in its working directory. Most clients start MCP servers in the open project's root; if yours starts them elsewhere, set the client's working-directory option (often `cwd`) to the project root, or the first search will index the wrong directory. A server started inside an indexed repository uses that repository's index rather than creating a nested one. The server refuses to auto-index the filesystem root or your home directory; run `vera index <dir>` to index one deliberately.

### Claude Code

```bash
claude mcp add vera -- vera mcp
```

### Cursor and Windsurf

Add this entry to the MCP configuration:

```json
{"mcpServers":{"vera":{"command":"vera","args":["mcp"]}}}
```

### Codex

```toml
[mcp_servers.vera]
command = "vera"
args = ["mcp"]
```

### VS Code (Copilot)

Add the server to `.vscode/mcp.json`. VS Code uses a `servers` key instead of `mcpServers`:

```json
{"servers":{"vera":{"type":"stdio","command":"vera","args":["mcp"]}}}
```

### Docker

The Docker images start `vera mcp` by default. Mount your project at `/workspace`; see the [Docker guide](docker.md) for image variants and client config.

## If the server does not appear

- Make sure `vera` is on the client's `PATH`. If the client runs with a restricted environment, put the absolute path to the binary in `command`.
- If you use API mode through environment variables, make sure the client passes them to the server process.
- Run `vera mcp` in a terminal to confirm it starts, then check the client's MCP logs.
