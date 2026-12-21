# Optional MCP Usage

Vera supports MCP, but MCP is not the preferred install path for agent users. The primary path is:

- install Vera
- install the Vera skill
- use the Vera CLI directly

Use MCP only when:

- the client explicitly requires MCP
- the user asks to integrate Vera through MCP
- the environment already has an MCP-centric workflow

## Start The Server

If Vera is installed on `PATH` (preferred — avoids keeping a Node.js wrapper process resident):

```sh
vera mcp
```

Wrapper-based fallbacks when Vera is not yet installed on `PATH`:

```sh
uvx vera-ai mcp
npx -y @vera-ai/cli mcp
bunx @vera-ai/cli mcp
```

The server exposes:

- `search_code` (supports `queries` array for multi-query search, `intent` for reranking, `path` argument as a string or an array of strings with OR semantics, and `changed` / `since` / `base` git scopes; auto-indexes and starts watcher on first use)
- `get_stats`
- `get_overview` (includes detected project conventions and supports git-scoped summaries)
- `regex_search` (regex, context, scope, generated-file toggle, compact output, and git-scoped file selection)
- `structural_search` (definitions, env reads, routes, SQL, and explicit implementation lookups; git scopes supported; auto-indexes and starts watcher on first use)
- `find_references` (indexed caller or callee matches, with git-scoped filtering; auto-indexes and starts watcher on first use)
- `explain_path` (explains why a file is or is not indexed)

Every tool accepts `repo`, an indexed repository root or any directory inside one (absolute or relative to the server's working directory):

- **External roots:** By default `vera mcp` restricts `repo`, `repos`, and the legacy `path` repository argument of `get_stats`/`get_overview` to the server's workspace (working directory / ancestor index root). Set `VERA_MCP_ALLOWED_ROOTS` to a `PATH`-separated list (`:` on Unix, `;` on Windows), or `*`, to allow external indexed repositories such as dependency source trees (for example `VERA_MCP_ALLOWED_ROOTS=/path/to/deps:/path/to/other-repo`). Run `vera index <repo>` first.
- **Read-only vs auto-index tools:** A different repository is never auto-indexed, worktree-seeded, or watched. Read-only tools (`get_stats`, `get_overview`, `regex_search`, `explain_path`) never auto-index or seed worktrees even for the workspace.
- **Multi-repo `repos`:** `search_code` accepts `repos`, extra indexed repositories searched alongside `repo` and merged by rank; when more than one repository is searched, each result carries a `repo` field.
- **Working directory rules:** Omitting `repo` (or setting it to the server's working directory) keeps normal behavior. Relative filters and file paths resolve against the selected repository; absolute `path` filters are rewritten to it. A server started in a subdirectory uses the enclosing repository's index, and it never auto-indexes `/` or the home directory.

## Guidance

- Keep the Vera skill CLI-centered.
- Keep the MCP surface small. Reach for the CLI skill when you need the full set of filters and commands.
- Only mention MCP when the task or client explicitly depends on it.
- Do not assume MCP is installed if the user only asked for Vera search capability.
