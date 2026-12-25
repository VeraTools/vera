---
name: vera
description: 'Indexed code search for how or where something works, what decides a behavior, who calls a symbol, where docs cover a topic, and lists of routes, env reads, or implementations. Before grepping or opening files for those, run `vera search "<what the code does>"`, `vera references <symbol>`, or `vera structural definitions <symbol>` directly; hits include the code. Load this skill only when you need other commands or flags. For exact strings, counts, file names, git history, or unindexed trees, use rg, git, or a direct read.'
---

# Vera

Ranked code search over an indexed repository. Results show `path:start-end kind:name`, then the code, best match first.

| Question | Command |
|----------|---------|
| How or where something works, what decides it | `vera search "env file loading decision"` |
| What is in this repository | `vera overview` |
| Where a named symbol is defined | `vera structural definitions make_config` |
| Who calls it, or what it calls | `vera references make_config`, `--callees` |
| Every route, env read, implementation | `vera structural routes`, `env`, `impls <symbol>` |
| Documentation on a topic | `vera search "deploying behind proxy" --scope docs` |
| Regex limited to indexed files | `vera grep "before_request"` |
| Exact text, counts, file names, bulk edits | `rg` |

## Searching

- Start "how does X work" questions with one `vera search`, not with `ls`, `rg`, or reading likely files. Run one command, read it, then decide: chained searches mostly repeat the same code. Describe behavior: `"JWT expiry handling"`, not `"auth"`. Several phrasings fit in one call: `vera search "OAuth token refresh" "JWT expiry"`.
- Narrow with `--path "src/**"` (relative to the root, repeatable), `--lang`, `--type`, `--limit`, or `--changed` / `--base <rev>`. `--compact` prints signatures only.
- For complete lists, pass `--scope all --limit 200` to `vera structural`; the default is 20 source results. For method names many types share, add `--receiver app` to `vera references`.
- If the top hit is a usage, run `vera structural definitions` on its symbol instead of rephrasing. If two searches return the same region, stop and read it. `--deep` is for when normal search misses.
- Hits contain the code, so cite from them. Open a file only for lines the hit didn't show, and don't repeat the search with `rg`.
- Dependencies are not indexed: use `rg` there. `vera -C <dir> search` or `--also <dir>` covers another indexed tree.

## Index

- `no index found`: use your usual tools for a quick question. For longer work in the repository, run `vera index .` from its root in the background; the first run can take minutes.
- After edits, or on a stale-index warning, run `vera update .`. Use `vera index . --replace` only for a deliberate full rebuild.
- A file is missing from results: `vera explain-path <path>`. Model or ONNX errors: `vera doctor --probe`.

More detail: [query patterns](references/query-patterns.md), [troubleshooting](references/troubleshooting.md), [install and config](references/install.md), [MCP](references/mcp.md).
