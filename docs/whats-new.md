# What's new

Release notes from v1.0 onward, newest first. Current benchmark results are on the [benchmarks page](benchmarks.md), and every command is described in the [feature guide](features.md). Upgrading from 2.x? Read the [v3 migration guide](migration-v3.md). Upgrading from 1.x? Read the [v2 migration guide](migration-v2.md) first.

## v3.2.0

**Before you upgrade:** repositories that contain C++, Lua or Luau files need one rebuild. Vera refuses the old index there and prints the command: `vera index <path>`. Other 3.1.x indexes keep working. If an older index may hold keys or credentials, rebuild it with `vera index . --replace`, which also removes their old text from the index files.

- Files with the usual names for keys and credentials are skipped: `.env` files, private keys, keystores, and the credential files of tools such as AWS, Cargo, Docker, kubectl and Vault. With an embedding API, their contents were sent to the provider. Templates such as `.env.example` stay searchable. `vera explain-path <file>` names the rule, and `--no-default-excludes` turns it off. See [configuration](configuration.md).
- C++ methods defined outside their class, and Lua and Luau functions such as `M.setup` and `Path:exists` now have names, so exact lookups, `vera references` and `vera dead-code` find them. (Index format 5.)
- `vera watch` and the MCP server's watcher no longer start another update because the last one read files. After a single edit, an idle watcher kept updating every few seconds.
- Swift and C# type constraints such as `where Key: Hashable` are no longer listed as inherited types. Rebuild an existing index to correct files that have not changed.
- An absolute `--path` filter works when it goes through a symlink, as temporary directories on macOS do. Before, it matched nothing.

## v3.1.0

**Before you upgrade:** repositories that contain reStructuredText (`.rst`) files need one rebuild. Vera refuses the old index there and prints the command: `vera index <path>`. Other 3.0.x indexes keep working.

- Search results from `.rst` files cite the real file and line. Vera used to copy the text of `.. include::` files into the page that included them, so a result could name a line past the end of the page, and an included changelog was indexed twice. Included files, and `.rst.inc` fragments, are now indexed once under their own path. Rewritten toctrees and roles no longer shift the line numbers below them. (Index format 4.)
- `vera setup --api` now recommends `cohere/rerank-5-pro` instead of `qwen/qwen3-reranker-8b`, still with Qwen3 8B embeddings on OpenRouter. It costs less and ranked at least as well in our test: about $0.54 per 1,000 reranked searches against $1.25. Setup also sends this model 50 candidates per search instead of 20, because that ranked better. Existing setups keep their reranker and settings. Run `vera setup --api` again to switch; the index does not change. [Other tested models](models.md#other-rerankers-on-openrouter).
- Dependency lockfiles such as `uv.lock` and `Cargo.lock` rank below source code unless the query names the file.
- `vera references` and the MCP `find_references` tool now name the files whose callers they left out because the file changed after indexing. Before, those callers disappeared without a message, and the answer could be "No callers found". Run `vera update .` to include them.
- The stale-index warning shows again as soon as a different file changes, or a file changes after `vera update`. Before, it stayed quiet for up to 10 minutes if the number of changed files was the same.
- `vera references` and `find_references` say when `--limit` (20 by default) cut the results off. `find_references` also says when its output size cap dropped callers.
- `vera references` says when several functions share the queried name and receiver names cannot tell their callers apart.
- `vera uninstall` removes the data directory again. Since v3.0.0 it stopped at Vera's own `.state.lock` and left the binary, models and saved credentials behind. When it does find a file Vera did not create, it now names that file.
- Indexing before `vera setup` now says to run `vera setup`. `vera doctor` and the npm and Python installers say it too.
- Damaged index files are reported as such, with the command that rebuilds them. `vera doctor` now checks the index files instead of only looking for the directory, and shows a warning when they are damaged.
- `vera search`, `grep` and `structural` print `No results found.` on stderr instead of nothing, and name a `--lang` value that is not a known language.
- Searching a directory that has nothing to index says so, instead of telling you to run `vera index .` again.
- `vera agent install --client agents` ("Universal" in the picker) installs globally to `~/.agents/skills`, which Codex, Cursor, Copilot, Gemini CLI and OpenCode read. It used `~/.config/agents/skills`, which only Amp and Kimi read. `vera agent sync` still updates copies there.
- `vera agent install` and the setup wizard preselect the coding agents they find on your machine. Before, nothing was selected and pressing Enter installed nothing.
- `vera references response` lists calls to `response` before calls to `Response`. Matching still ignores case, but the exact case no longer loses its place to the limit.
- `vera references Cache::flush` and `find_references` say to look up the bare name. Before, they reported no callers, which reads as unused.
- Vera is listed in the [MCP registry](https://registry.modelcontextprotocol.io) as `io.github.VeraTools/vera`.
- Download progress and log colours are left out when stderr is not a terminal.
- When a model download fails, or the project directory is read-only, the error includes a next step.

## v3.0.1

- Indexing large repositories through an embedding API is more reliable. Some endpoints apply the model's 32K-token context to the whole request, so batches of long chunks were rate limited or refused on every attempt and the index failed. Vera now limits each request to about 80 KB of text in addition to `embedding.batch_size`. If a batch still exhausts its rate-limit retries, Vera resends it as two smaller requests. Existing indexes stay valid.

## v3.0.0

Breaking changes and upgrade notes:

- **Index format v3 and flat SIMD vector storage:** Retired `sqlite-vec` dual storage in favor of authoritative generation-named flat SIMD vector files (`vectors.<gen>.f32`/`.tombs`) with atomic manifest publication, cutting `vectors.db` size by ~91% and speeding full indexing. `VERA_VECTOR_SCAN` is removed. Rebuild existing indexes with `vera index <path>`.
- **Non-root Docker images:** All Docker images (`cpu`, `cuda`, `rocm`, `openvino`) now run as `USER vera` (UID 10001) with `VERA_HOME=/var/cache/vera`. On Linux hosts, pass `--user "$(id -u):$(id -g)"` to keep `.vera/` owned by you, and add `--group-add` for GPU device groups (`/dev/kfd`, `/dev/dri`). See [Docker](docker.md).
- **`vera mcp` root restriction:** By default, `vera mcp` restricts `repo`, `repos`, and the legacy `path` argument of `get_stats`/`get_overview` to the server's workspace. Set `VERA_MCP_ALLOWED_ROOTS` (a `PATH`-separated list of directories or `*`) to allow external indexed repositories. Read-only tools (`get_stats`, `get_overview`, `regex_search`, `explain_path`) never auto-index or seed worktrees. See [MCP](mcp.md).
- **Origin-bound saved credentials:** Saved API keys are now bound to the saved endpoint origin; overriding `*_MODEL_BASE_URL` to a different origin no longer inherits saved credentials.
- **`vera serve` fail-closed auth and request limits:** Passing an empty `--api-key ""` or `VERA_SERVE_KEY=""` now fails at startup instead of silently disabling authentication. Request limits are enforced at `2 MiB` max body size, `2048` embedding inputs, and `1000` rerank documents.
- **CLI contract hardening:** `vera doctor` exits 1 in API mode when no `EMBEDDING_MODEL_*` variables are set; `vera references --callees --receiver` is rejected at parse time; `vera upgrade --apply` requires verified `install.json` provenance; `vera agent` and `vera uninstall` refuse to modify or delete non-Vera directories.

Improvements:

- **Performance & smaller binaries:** Release builds enable thin LTO, single-codegen-unit optimization, and symbol stripping with trimmed Cargo features; concurrent embedding requests are coalesced to avoid duplicate work.
- **Durability & reliability:** Flat vector updates sync atomically before publishing manifests, Windows releases memory maps before cleanup, cross-process index locks use standard-library file locks, and linked worktrees seed via consistent WAL backups.
- **Packaging & supply-chain hardening:** npm/Python CLI wrappers enforce HTTPS with redirect-downgrade protection and receipt checks; release tooling, archive extraction, and ONNX Runtime downloads verify bounds, symlinks, and integrity pins (including DirectML).
- **Parsing & search accuracy:** Improved C/C++ and doc-comment chunking, inline attribute stripping for type relations, Sphinx include handling, native filter-during-scan for `scope`/`include_generated`, and safer error/secret redaction.
- **MCP & CLI polish:** `vera mcp` shares one runtime and cached local provider across requests with cancellable file watchers and strict JSON-RPC framing; updated agent skills and refreshed documentation.

## v2.6.0

- MinishLab's int8 Blink Code model (`minishlab/blink-code-16M-int8`) is the default local backend for new setups: `vera setup --yes`, `vera backend --yes`, the setup wizard, and the CPU fallback when no usable GPU is detected all pick it. Saved Potion Code configs keep working, and `--potion-code` still selects Potion Code explicitly. The models use different embedding spaces, so rebuild each existing index with `vera index --replace .` when switching between them.
- Budgeted JSON search stops serializing once the next result won't fit. Large result sets no longer require repeated serialization of progressively shorter lists. Ranking and the JSON format are unchanged.
- The global npm wrapper is `vera-ai`. Run `vera-ai install` to install the native `vera` command. If the ONNX Runtime download is unavailable, see [manual installation](manual-install.md) for an alternative source.
- Updated Rust dependencies, language grammars and release tooling. Source builds still support Rust 1.92.

## v2.5.0

- `vera index` no longer overwrites a usable index unless you pass `--replace`. When an index already exists, `vera index` exits with a message pointing to `vera update` for changed files and `vera index --replace` for a deliberate rebuild, so an accidental `vera index .` does not discard stored embeddings or re-bill an API provider. Broken, incomplete, or legacy v1 indexes are still rebuilt without `--replace`, and `vera index --dry-run` and `vera setup --index` are unchanged. Run `vera agent sync` (or `vera agent install`) to refresh installed agent skills. See [indexing](features.md#indexing).
- `vera-eval` replaces `chrono` with `time` (RUSTSEC-2026-0543).

## v2.4.1

- Indexing with an API embedding provider no longer fails when the provider rejects a large request with a token-quota 429. OpenRouter sends `qwen/qwen3-embedding-8b` to Nebius, which returned "You exceeded your tokens quota" for every large batch that Vera retried, so indexing a repository with large functions failed. Vera now splits such a batch into smaller requests, in indexing and in `vera serve`. Tokens-per-minute limits and single inputs still retry normally, and when there is no `Retry-After` header Vera waits for the delay named in the error message, capped at 60 seconds.
- C and C++ indexing recovers more valid code that tree-sitter misparses: C++ in `.h` files, Windows calling conventions such as `WINAPI`, and `extern "C"` wrappers. `--lang` filters in grep, callers, structural and type searches follow the recovered language. Run `vera index .` to apply this to unchanged files. Thanks to @DanielTillett. See [C and C++ parser recovery](supported-languages.md#c-and-c-parser-recovery).
- rustix 1.1.6 (RUSTSEC-2026-0486).

## v2.4.0

- Building from source needs Rust 1.92 or later (was 1.88).
- Dependency upgrades: model2vec-rs 0.4 (Potion Code vectors are bit-identical to before, so existing indexes stay valid; whole batches are now encoded in one call), ort 2.0.0-rc.15 (the downloaded ONNX Runtime stays 1.24.4), tokenizers 0.23, rusqlite 0.41, sqlite-vec 0.1.9, notify-debouncer-mini 0.7, and newer tree-sitter grammars for C, C#, Dart, Erlang, F#, Fortran, GraphQL, Haskell, OCaml, PHP, R, Racket, Scala, Scheme, Swift, and others. Haskell `type` synonyms are labeled as type aliases again.
- `vera update` does less work per changed file: stale rows are removed in one metadata transaction, vectors are replaced and published once, and the keyword index commits once per update instead of once per file. Vector files are compacted when deleted slots outnumber live ones, so repeated updates no longer grow the index without bound. On Vera's own source tree, an update after 150 changed files went from 1.5 s to 0.96 s, and the index after five such updates was 58 MB instead of 81 MB.
- Index repair now checks which chunks have vectors instead of comparing counts, so a missing vector can no longer hide behind an orphaned one.
- Searches open fewer database connections, copy less data while fusing and reranking results, and skip a full-index scan that only fed a warning for the optional `vec0` backend.
- API embedding responses with duplicate or out-of-range indices are rejected, and search drops API reranker entries with out-of-range or duplicate indices, instead of being matched to the wrong chunks.
- `vera serve` loads the reranker on first use, so a failed load at startup no longer disables reranking until restart.
- The MCP file watcher ignores events from Vera's own index files earlier, and no longer drops a change that arrives during its final update pass.
- In a linked git worktree without its own index, Vera seeds one from the main checkout's index and updates it for the worktree's added, changed, and deleted files before answering, so per-lane worktrees work without a full `vera index`. If the update fails, nothing is published and the error names the main index and the command to run. See [linked worktrees](features.md#linked-worktrees).
- The agent skill and the `AGENTS.md` section written by `vera agent install` now say when Vera is the better tool (cross-file and conceptual questions, unfamiliar code, definitions and callers, structural lists) and when rg or a direct read is (known exact strings, counts, file names, find-and-replace, unindexed trees). Run `vera agent install` to refresh installed copies.
- `vera structural definitions`, `env`, or `impls` given more than one query term now explains that it takes one term and shows the working command, instead of clap's bare "unexpected argument" error.

## v2.3.1

- Reranking now defaults to 20 candidates (`retrieval.rerank_candidates`, was 50) of up to 2,000 characters each (`retrieval.reranker_max_doc_chars`, was 4,800). This cuts reranker tokens by about two thirds, and at the default result limit each search makes one reranker request; quality was unchanged within noise. See the [reranker budget sweep](benchmarks-history.md#reranker-budget-sweep-2026-11-03). Installs keep saved values, except that configs written before `reranker_max_doc_chars` existed now get 2,000. To switch, run `vera config set retrieval.rerank_candidates 20` and `vera config set retrieval.reranker_max_doc_chars 2000`.

## v2.3.0

- `vera search "query" --also <dir>` searches your project and other indexed trees in one call. Repeat `--also` for up to 8 indexes. Results are merged by rank with a small head start for the current project; results from other trees show absolute paths, and `--json` adds a `repo` field. MCP `search_code` takes a matching `repos` array. Neither ever creates an index. See [querying another index](features.md#querying-another-index).
- Searches and `vera update` start faster on large repositories. Vera now records each file's size, timestamps, and file identity, and skips reading files whose recorded metadata still matches. Files changed in the last few seconds and reStructuredText files are still hashed every time. On a 51,000-file tree, a warm search went from 483 ms to 197 ms, a no-op `vera update` from 756 ms to 130 ms (and from 660 MB to 77 MB of memory), and an update after 1,000 file changes from 11.9 s to 6.5 s. Existing indexes pick this up without a rebuild: the first search after upgrading hashes the files once and records their metadata.
- `vera update --verify` hashes every file instead of trusting recorded metadata, for filesystems with unreliable timestamps.
- File discovery walks directories in parallel.
- Tantivy is updated to 0.27, which moves zstd to 0.14.3 for RUSTSEC-2026-0391 and related zstd advisories. Tantivy 0.27 ships an updated English stemmer that stems about 0.1% of words differently ("added" now stems to "add", "internal" stays "internal"). Existing indexes keep working; run `vera index .` to rebuild if keyword search misses one of those words.
- `--timing` now covers the whole command, from index lookup and the freshness check through output, plus the end-to-end total, for `search`, `grep`, and `structural`. See [output](features.md#output).
- An MCP server started in a subdirectory of an indexed repository uses that repository's index instead of creating a nested one, and the `repo` argument accepts any directory inside an indexed repository. The server refuses to auto-index the filesystem root or your home directory.

## v2.2.0

- `vera index <path> --full-text-only` builds a keyword (BM25) index without embeddings, so large trees such as a dependency cache index quickly with no model or API calls. Search, grep, structural queries, and the MCP tools all work on it. See [keyword-only index](features.md#keyword-only-index).
- `vera index <path> --dry-run` reports the files, size, estimated chunks, and rough indexing time for a directory without writing an index. See [dry run](features.md#dry-run).
- `vera -C <dir>` runs a command as if started in `<dir>`, like `git -C`, so you can query a second index (for example `vera -C ~/.cargo/registry/src search "retry backoff"`) without leaving your project. MCP tools take a matching optional `repo` argument; a `repo` other than the server's directory must already be indexed. See [querying another index](features.md#querying-another-index).
- `vera grep` accepts `-C` as the short form of `--context`.
- `vera watch` run from a subdirectory watches the index that covers it, as `vera update` already did. Stale-index warnings after `vera -C` name the command that refreshes that index.
- Re-indexing a directory that no longer has any indexable files removes its old index instead of leaving stale results behind.
- Incremental updates no longer fail now and then with a BM25 "lock busy" error when another thread of the same process starts a child process (such as `git`) at the same moment.
- Piping output into a command that exits early, such as `vera stats | head -1`, now ends quietly instead of panicking (Linux and macOS).
- Updates tokio to 1.54.1 for RUSTSEC-2026-0386.

## v2.1.5

- Agent guidance now allows normal search tools when no index exists and explains long first-index runs and reusing finished API-mode embeddings. Index-required commands share the same no-index guidance.
- Indexing keeps its artifacts out of git through [local excludes](installation.md#index-and-search), including in linked worktrees and nested project directories.
- `vera references` accepts repeatable `--path` filters for callers and callees, using the same path rules as search.

## v2.1.4

- `vera setup --api` and `vera backend --api` turn reranking on when you configure a reranker, including with the Qwen preset, and turn it off when you set up without one. Before, setup saved the reranker but left reranking off, so searches were never reranked. If you set up API mode with an earlier version, run setup again or `vera config set retrieval.reranking_enabled true`; `vera doctor` now warns when a reranker is saved but reranking is off.
- Switching from API mode to a local backend drops the saved API reranker and turns reranking off with it, so it does not silently switch to the slower local CPU reranker. Reranking stays on if your shell sets all three `RERANKER_MODEL_*` variables, or if you turned it on for a local backend with no API reranker saved.
- When a local model fails to load, the hint now links to the manual install guide instead of naming an outdated model path.
- Security update: rustls is updated to 0.23.46 for [RUSTSEC-2026-0346](https://rustsec.org/advisories/RUSTSEC-2026-0346.html), [0347](https://rustsec.org/advisories/RUSTSEC-2026-0347.html), [0348](https://rustsec.org/advisories/RUSTSEC-2026-0348.html), and [0349](https://rustsec.org/advisories/RUSTSEC-2026-0349.html).

## v2.1.3

- `vera update` now repairs an index whose vectors are missing (for example, after `.vera/vectors.db` was deleted). Files without stored vectors are re-embedded instead of being reported as up to date, and the search warning for this case tells you to run `vera update .`.

## v2.1.2

- Search warns when the index has chunks but no stored vectors, such as after `.vera/vectors.db` was deleted. Before, the CLI and MCP server quietly returned keyword-only results.

## v2.1.1

- MCP search results now say when they are degraded: keyword-only because semantic search failed or was skipped (an expired embedding key, for example), or unreranked because the reranker failed. The CLI already printed these warnings on stderr, but MCP clients never saw them.
- `retrieval.rrf_k` now applies to ordinary searches. It used to affect only the merging of multiple queries. The default (60) is unchanged, and an invalid saved value falls back to it.

## v2.1.0

- `vera uninstall` once again removes the `vera` command that the npm and pip installers create. Since v2.0.0 it had left that command behind and reported a partial uninstall.
- `vera uninstall` deletes the data directory only when its contents match what Vera creates. If `VERA_HOME` points at a shared directory, Vera leaves it in place and says so.
- The npm and pip installers no longer overwrite a `vera` command they did not create (such as one from `cargo install`), and they rewrite their own command only during `install`.
- The npm and pip installers store data in the same directory Vera uses (`~/.local/share/vera` on Linux), unless `~/.vera` already holds an installation.
- `npm install -g @vera-ai/cli` installs a command named `vera-ai`, matching pip. It used to be named `cli`.
- Running `install` without a terminal, as in CI, installs the binary and skips the agent selector instead of failing.
- `vera upgrade --apply` installs the exact new version, so if a package registry has not caught up yet, the upgrade fails with a clear message instead of reinstalling the current release. It no longer changes globally installed npm or Bun packages.

## v2.0.1

- Environment variables now override saved settings only while Vera runs and are never written to `config.json`. Before, running `vera config set` with a variable such as `VERA_MAX_OUTPUT_CHARS` set saved that value permanently, and once a value was saved, the variable was ignored. If an earlier `config set` saved a value you did not intend, set the key again or remove it from `config.json`.
- GPU indexing again uses batches of at most 16 inputs, as in v1. v2.0.0 ran batches of 64 to 128 on cards with 8 GB or more, which used up to 4 times the GPU memory and indexed 4 to 12% slower on an RTX 4080.
- When an API batch is split because it exceeds the model's context and a later part fails, the finished parts are kept, and a retry resends only the unfinished inputs.

## v2.0.0

v2 removes the controls for ranking and chunking experiments that were measured and rejected in v1.x (path penalties, a larger candidate pool, character-capped chunks, and structural graph augmentation). Default indexes keep working. Indexes built with the experimental character cap need a full rebuild. The [v2 migration guide](migration-v2.md) lists the removed settings.

Setup changes:

- The setup wizard lists local CPU first, then API mode, with Qwen through OpenRouter as the first API preset. Both paths offer to install agent skills and index the project; indexing defaults to Yes for local backends and No for API mode.
- The agent installer only adds or updates the clients you select. An empty selection changes nothing, and shared skill directories are grouped when you remove them.
- API setup and `vera backend` save the same protocol, endpoint, and task settings.
- The npm and pip wrappers verify the exact-version release archive and reuse a completed download offline. An interrupted download, an unsafe archive entry, or a checksum failure never leaves a binary in the cache.

### API indexing reliability

- API indexing sends two requests of 128 inputs at a time with a 120-second timeout (previously 16 inputs and 60 seconds). Saved configs that held the old defaults are upgraded once; other values you set stay. Against a test endpoint with slow responses, the old defaults failed 10 of 10 runs and the new ones finished all 10.
- Retries back off exponentially with jitter and honor `Retry-After` up to 60 seconds. Failed or timed-out batches move to the back of the queue and are resent up to twice. Authentication errors and other 4xx errors fail immediately.
- One slow response no longer keeps the other request slots idle.
- When an API `vera index` fails, finished embeddings are kept in `<repo>/.vera.resume/` and reused on the next run (reported as `embeddings_reused`). (Since v2.1.5, Vera excludes `.vera/`, `.vera.resume/`, and its other index artifacts automatically via `.git/info/exclude`.) An index left half-written by an interrupted `vera update` is refused until `vera update` repairs it.
- `vera index --json` and `vera update --json` report request, retry, timeout, and failed-batch counts, plus time spent in each stage. Slow runs print progress to stderr even without a terminal. On failure, stdout stays empty and the error is the last line on stderr.
- Error messages no longer include endpoint URLs, and tokens and credentials in provider responses are redacted.
- Potion Code embeds each chunk on its own, so a chunk's vector no longer depends on which other chunks shared its batch, and local indexing is faster. Older indexes keep working; run `vera index` to refresh their vectors.

### Search and configuration

- `vera search --json --rerank-status` reports whether results were reranked, and if not, why. When reranking is enabled but the reranker is missing or broken, search prints a `reranker unavailable` warning.
- Saved `embedding.query_prefix` and `embedding.document_prefix` values now reach API requests. Saved ignore and exclude settings are no longer reset when the matching CLI flags are absent. Every documented config key works with `vera config get` and `vera config set`.
- JSON search output stays within `retrieval.max_output_chars` even when result content needs escaping.
- Each Docker image sets its own `VERA_BACKEND`, so the GPU images now use the GPU. See [Docker](docker.md).

## v1.4.2

- Security update: rustls is updated to 0.23.45 for [RUSTSEC-2026-0285](https://rustsec.org/advisories/RUSTSEC-2026-0285.html).

## v1.4.1

### Working with agents

- Commands work from any subdirectory. `search`, `grep`, `structural`, `references`, `overview`, `stats`, and `update` find the nearest `.vera/` index above the current directory and run against that repository root, so agents no longer need to `cd` first. An empty `.vera/` directory (including an old Vera data directory at `~/.vera`) is never mistaken for an index.
- An absolute `--path` inside the repository is converted to a root-relative path instead of matching nothing.
- `vera grep "pattern" -n`, a habit carried over from grep, no longer errors: a trailing bare `-n` means the default limit of 20. Errors about `--limit` print a one-line hint.
- A stale-index warning prints at most once every 10 minutes per index. Set `VERA_STALE_WARNING_ALWAYS=1` to print it on every run.
- The update-available hint prints only in an interactive terminal, and reranker retry messages moved to debug logging, so agent output stays clean.
- The skill installed by `vera agent install` was rewritten around mistakes agents actually made: which command to use for the first search, a command for each kind of question, what to do when the top hit is a usage site, and how to write root-relative `--path` filters.

### Install and platform fixes

- `vera uninstall` reports a Vera launcher it cannot prove it created and leaves it in place, instead of silently ignoring it.
- Linux release binaries now need only glibc 2.28, so they run on Ubuntu 20.04, Debian 10, RHEL 8, and newer.
- The musl binary bundles a working C++ runtime, which fixes the v1.4.0 crash on repositories containing `.sql` files.

### Docs

- Agent benchmark claims now match what the data supports: only the Qwen backend's context saving is statistically significant, and the two older runs are labeled as history.
- The README presents the CLI plus the agent skill as the recommended agent setup, with the MCP server as an option.

## v1.4.0

### Faster filtered search

When a query uses `--path`, a glob, or `--lang`, the vector scan now skips chunks that do not match the filter, instead of loading the whole index and filtering afterward. Across the full 1,251-task Semble suite (Ryzen 7 9800X3D, local Potion Code embeddings, three runs each), median query time dropped from 12.0 ms to 6.35 ms and p95 from 139 ms to 65 ms. Results are identical to the old path. To turn it off, set `retrieval.vector_filter_during_scan` in config or `VERA_VECTOR_FILTER_DURING_SCAN` in the environment. [ADR 008](adr/008-filter-during-scan-default.md) has the measurements.

### Agent benchmark

A new run with GLM-5.3 (high reasoning effort) answered 10 cross-file questions about Flask in four setups: Vera with the local backend, Vera with the Qwen API backend, the Semble CLI, and grep and file reads only. Every setup answered all 10 correctly. Compared with grep and file reads, agents used 27% less context with local Vera, 48% less with the Qwen backend, and 12% less with Semble. With only 10 questions, the 48% reduction is the only statistically significant result. Two earlier runs on other models used an older integration and did not show the same savings, so they are kept as history. Full results: [agent-level benchmark](benchmarks-history.md#agent-level-benchmark).

## v1.3.1

- When every `--path` pattern matches nothing, `vera grep` says so and suggests a wildcard directory form.
- On Windows, `vera setup` now runs a Direct3D 12 check to decide whether DirectML can work, instead of accepting any non-Basic display adapter.
- `vera uninstall` recognizes the `vera` command the installers wrote by its exact contents, and handles a non-default `CARGO_HOME`.

## v1.3.0

### Search correctness

- Long symbols that are split into several chunks keep their identity. `vera structural definitions` finds them by bare name, `vera references` resolves their call sites, and `vera dead-code` lists each symbol once per file. JSON output carries the bare name plus a part index; text output shows `(part N)`.
- Filtered vector searches no longer stop at 4,096 candidates, so path and language filters find matches that rank far down the list. The incorrect truncation warning is gone. The sqlite-vec fallback (`VERA_VECTOR_SCAN=vec0`) warns only when its limit could actually drop results, and says how to fix it.
- Each query opens the vector store once instead of twice.

### Indexing progress

- While files are still being parsed, the embedding progress bar shows activity without a percentage. Once parsing finishes it switches to a fixed total and fills to 100%. Cancelled or failed runs no longer look successful. Output with `--no-progress`, `--json`, or no terminal is unchanged.

### Ranking and reranking

- Three ranking signals (filename-stem boost, definition boost, and recall-pool expansion) can each be turned off with a config key (`retrieval.ranking_filename_stem_boost`, `retrieval.ranking_definition_boost`, `retrieval.ranking_recall_pool_expansion`) or a `VERA_RANKING_*` environment variable.
- Three more ranking and chunking ideas were tested on the full benchmark and stayed off because none reached the 0.5% improvement required to ship. v2.0.0 removed them. The measurements are in [benchmark history](benchmarks-history.md#rejected-ranking-and-chunking-hypotheses-2026-09-01).
- Reranker requests use the right format for generic endpoints (`top_n` and `results`) and Voyage (`top_k` and `data`). A protocol set in config overrides detection from the hostname. Permanent 4xx errors are not retried, `Retry-After` and `X-RateLimit-Reset` waits are capped, and if reranking fails, search returns unreranked results.

### Setup

- The interactive `vera setup` offers a Qwen preset through OpenRouter that needs a single API key and picks the protocol automatically.
- `vera doctor` accepts intentionally blank environment variables and checks DirectML more accurately. `vera uninstall` reports more precisely what it found. The help for `retrieval.max_output_chars` now says `0` means unlimited.

### Compatibility

No breaking CLI changes. Existing indexes open and search as before. New indexes store split-symbol part numbers.

## v1.2.0

### Query latency

- Exact-name matching no longer re-reads the list of indexed files on every query. The list is cached per open index and refreshed as soon as the database changes. On the zig repository (about 336,000 chunks), that step dropped from 18.4 ms to 1.4 ms at the median, and total warm query time from 31.1 ms to 14.1 ms. Full-suite p95 improved from 73.3 ms to 64.5 ms.

### Indexing speed and memory

- Full builds parse, embed, and store at the same time instead of in sequence, so embedding never waits on disk writes. Indexing the full Semble corpus dropped from 213.5 s to about 137 s (36% faster); the zig repository alone went from 62.7 s to 36.7 s.
- Full builds process the repository in bounded windows instead of holding every chunk and embedding in memory. On a 638 MB corpus with 27,252 chunks, peak memory dropped from 2,746 MB to 640 MB. Search results over the new indexes are identical to before.
- Full builds write to a `.vera.build` staging directory and keep the previous index in `.vera.old` until the swap finishes. If a crash interrupts the swap, the next run restores the previous index and cleans up. File discovery and watchers always skip these two directories.

### Ranking

- The definition boost no longer treats definitions in test, example, and benchmark directories as the real definition unless the query asks for them. Before, a test fixture could outrank the real class. Modules whose names only look like tests, such as click's `testing.py`, keep their boost.

### Search and storage

- Filtered keyword searches are faster at the tail: p95 dropped from 55.1 ms to 51.8 ms, with unfiltered searches unchanged.
- `vera stats`, call-graph queries, and update checks open the index read-only, so reading never creates or changes an index.
- Filtered `vera overview` statistics are computed in the database instead of loading every row.
- Vector counts in `vera stats` come from stored chunks, and deleted vectors no longer inflate them.

### Models and API

- API embedding providers support document prefixes through `EMBEDDING_DOCUMENT_PREFIX`, detected from the model ID when unset.
- The document prefix used to build an index is stored with it. If the active prefix changes, search falls back to keyword-only results and `vera update` asks for a re-index, rather than mixing vectors built from different inputs.
- ROCm GPU detection handles both `rocm-smi` output layouts and treats near-zero free VRAM conservatively.

### Other fixes

- Markdown chunking respects code fences, and Python class inheritance is extracted more accurately.
- Files with names like `snapshot_writer.rs` are no longer misclassified as archived content and hidden from source-scoped searches.
- `vera doctor` no longer treats intentionally blank environment variables as missing, `vera uninstall` reports partial failures accurately, and `vera agent install` refuses to prompt without an interactive terminal.
- Update checks compare full version numbers, and helper output honors `max_output_chars` in JSON and raw modes.
- MCP file watchers are scoped per working directory, merge repeated updates, and ignore index staging writes. `vera serve` limits the size of incoming requests.

### Building from source

- Building from source needs Rust 1.88 or later. The previously stated minimum, 1.86, could not build the code.

### Compatibility

v1.1.0 indexes still open. If an index was built without the API document prefix that is now active, Vera turns off its vector search until you rebuild it, rather than mixing embeddings. No breaking CLI changes.

## v1.1.0

### Search quality and default model

- The default local embedding model is `minishlab/potion-code-16M-v2`, pinned to revision `e9d2a44ca6a05ac6685f3b23709ea57eb7352d5b`. It runs on the CPU without ONNX Runtime or a GPU.
- With the same model, harness, and scoring for both tools, Vera scored 0.8441 nDCG@10 against Semble's 0.8514 on the full 1,251-task suite, 0.8540 against 0.8494 on the 320-task subset, and 0.7644 against 0.7655 on the independent 180-task set.
- New ranking signals: file coherence, keyword-path matching, content coverage, definitions, and a concept pool. Each was measured with and without on both the 320-task subset and the independent set, and signals that did not clear the bar were dropped.
- Cross-encoder reranking stays opt-in. No tested cross-encoder beat search without a reranker. If you want local reranking anyway, `mxbai-rerank-xsmall-v1` is the recommended model.

### Query speed

- Vector search scans memory-mapped vectors directly with SIMD instructions, with sqlite-vec kept for writes and as a fallback. Median query time on the Semble comparison dropped from 15.1 ms to 9.9 ms.
- On the largest tested repository, zig (about 336,000 chunks), the vector step dropped from about 460 ms to 21 ms per query.
- Search stores are reused across queries, the reranker loads only when needed, and local rerank batches are sorted by length to reduce wasted work.

### Model download integrity

- Local model downloads can be pinned to fixed Hugging Face revisions. Built-in models carry pinned revisions and SHA-256 checks compiled into the binary.
- Custom downloads record their checksums, ONNX Runtime archives are verified before extraction, and ONNX models with weights split across several files are supported.
- The local reranker can be replaced with `LOCAL_RERANKER_*` environment variables.
- Repository files are opened relative to the repository directory, which reduces the risk of reading files outside it through crafted paths.

### Indexing, parsing, and MCP

- RST include chains are bounded and cached, so large include graphs cannot blow up indexing.
- Jina v5 uses last-token pooling and its query and document prefixes. Symbol extraction improved for Lua function assignments, Bash case arms, JSX call sites, nested Rust modules, and members of containers.
- `vera update` can be cancelled safely, runs in parallel where safe, and records freshness only after the stores are rebuilt.
- MCP multi-query results are merged by rank instead of concatenated, MCP results include stale-index warnings, and the watcher reuses its model between updates.
- `vera serve` keeps one loaded model per slot and finishes a model load even if the client that requested it disconnects.

### Platform

- Upgraded to Tantivy 0.26.1.
- Docker images are published for CPU, CUDA, ROCm, and OpenVINO, and contain the same Linux binary as the GitHub release.

## v1.0.1

- `vera index` gained `--no-progress`, and progress output appears only when stderr is a terminal.
- Flag-driven setup works without a terminal and rejects blank or incomplete API credentials.
- Agent configuration sync runs quietly and keeps your edits outside Vera's marked sections.
- `vera upgrade` checks the version of the installed binary instead of trusting the installer's exit code.
- CoreML reranking uses the CPU path, avoiding a problem with fp16.
- sqlite-vec searches are clamped to that backend's limit without turning off vector search.

## v1.0

Vera 1.0 brought together the hybrid search pipeline, the code-intelligence commands, agent integrations, and local inference backends. Many fixes along the way came from community pull requests and user reports.

### Search quality

The v1.0.0 release candidate was measured on the full 1,251-task Semble v0.5.5 suite across 63 repositories, using hybrid keyword and vector search with a local ONNX cross-encoder reranker on a CUDA GPU. The scores use Vera's graded scoring, which differs from Semble's published metric; see [benchmark methodology](benchmarks.md#provenance).

| Metric | v1.0.0-rc |
|--------|-----------|
| nDCG@10 | 0.7327 |
| Recall@1 | 0.5476 |
| Recall@5 | 0.8144 |
| Mean search latency | 2421 ms |

The reranker accounts for most of that latency. Keyword-only search with path filters ran at about 54 ms p95 at the time, so the two figures describe different setups.

The gains came from a reworked default pipeline: stemming and identifier-aware tokenization for keyword search, stronger ranking of definitions, matching concepts to file names, adaptive weighting when merging keyword and vector results, a penalty for many results from one file, and running keyword and vector search in parallel. A bug that starved filtered keyword searches of candidates was also fixed. Three further changes were measured before release:

| Change | Decision |
|--------|----------|
| Skip reranking when there are no extra candidates beyond the requested result count | Shipped. nDCG@10 changed by -0.0002 and mean latency dropped 2.4 ms. |
| Rerank searches that use `--path` filters | Shipped. Full-suite nDCG@10 rose by 0.0113. |
| Add callers and implementations to the rerank pool (structural graph augmentation) | Released as an experimental opt-in (`VERA_GRAPH_AUGMENT=1`). It gained 0.0047 nDCG@10 but added about 83% to mean latency, and Recall@5 did not move. Removed in v2.0.0. |

### Agent benchmark

Ten cross-file questions about Flask were each answered by a fresh agent, once with Vera installed and once with the Vera command blocked. A judge model graded the answers blind against a verified answer key.

| Model | With Vera | Without Vera | Result |
|-------|-----------|--------------|--------|
| `claude-opus-5` | 10.0/10 | 10.0/10 | Same quality and same efficiency |
| `kimi-k3` | 10.0/10 | 9.9/10 | 17% fewer input tokens with Vera (230.6k vs 278.0k) |

This is a small-sample result, not a general claim. Questions, reproduction steps, raw data, and limits are in the [agent benchmark README](../benchmarks/agent-bench/README.md).

### Code intelligence and agent workflows

- `vera structural` answers structural questions: `definitions`, `env`, `routes`, `sql`, and `impls`. Implementations, conformances, inheritance, and Rust trait implementations are stored in the index, so `impls` answers from the index rather than by matching text.
- Git-aware scopes limit a query to changed files: `--changed` for working-tree changes, `--since <rev>` for files changed since a revision, and `--base <rev>` for files changed since the merge base with a revision. They work with `vera search`, `vera grep`, `vera overview`, and `vera references`.
- `vera explain-path <path>` explains why a file is or is not indexed.
- Vera warns when the index no longer matches the working tree, and `vera stats` reports parser health, so a damaged or partial index is visible instead of quietly returning worse results.
- `--path` can be repeated to match any of several patterns. Other filters still narrow the result: `--lang`, `--type`, and `--scope` apply on top of the combined path match.
- `--type function` and `--type method` are interchangeable.

### MCP server

The MCP server went from four tools to seven: `structural_search`, `find_references`, and `explain_path` were added, and the search tools gained the CLI's path filters and git scopes.

### Models and local backends

- `vera setup --potion-code` selects the `minishlab/potion-code-16M-v2` static embedding model, which runs on any supported machine's CPU with no GPU or ONNX Runtime.
- Loaded embedding and reranker models are reused across searches, multi-query and deep searches, and MCP calls.
- Voyage AI rerank endpoints are supported, including the `rerank-2` format.
- `VERA_EMBEDDING_MODEL_ALIASES` lets different deployment names for the same model share an index (after the usual dimension check). Separate groups with semicolons and names within a group with commas.
- Local mode checks ONNX model files, and `vera doctor` and `vera repair` can recover damaged or incomplete downloads.
- CoreML embedding batches scale with the available unified memory on Apple Silicon.
- When an OpenAI-compatible embedding provider reports that an input is too long, Vera truncates it and retries.

### HTTP inference server

`vera serve` runs a local HTTP server with OpenAI-compatible embeddings (`POST /v1/embeddings`), Cohere- and Jina-compatible reranking (`POST /v1/rerank`), and a health endpoint. It supports bearer-token authentication, `--host`, `--port`, and `--idle-timeout` for how long models stay loaded. Requests are cancelled when the client disconnects, an empty key cannot bypass authentication, and internal errors are not exposed in responses.

### Agent configuration sync

`vera agent install` writes the skill files for supported agent clients. During normal use, Vera keeps its own marked section in files such as `AGENTS.md` and `CLAUDE.md` up to date and leaves your edits outside that section alone.

### Indexing and updates

- `vera index` and `vera update` show progress for discovery, parsing, and embedding. Use `--no-progress` or `--json` for quiet or machine-readable output (`vera update` had `--no-progress` in v1.0.0; `vera index` gained it in v1.0.1).
- `vera update . --max-files <N>` limits how many added or modified files one run processes and reports the rest for a later run.
- Indexing and updates can be interrupted: in-flight embedding work stops, and time limits on remote calls keep an abandoned run from using up API quota.
- A failed update keeps the previously indexed data for affected files instead of dropping it.

### Fixes

- Directory patterns such as `--path src/app` match files below that directory instead of returning nothing.
- `--intent` no longer leaks into keyword queries, which had caused errors for intent searches.
- Files with invalid UTF-8 are read with replacement characters instead of being skipped.
- Unicode file paths work with path globs and with `vera grep` match positions.
- Cached embeddings are keyed by model, so vectors from one model are never reused for another.
- Indexing of TypeScript and JavaScript class methods, Java enum methods, TypeScript interface methods, and generic type relations was corrected, which improves `references` and structural results.
- `crossbeam-epoch` was updated for a RustSec security advisory.

### Upgrade notes

No breaking CLI changes: search, indexing, update, agent, and MCP commands keep their names and flags.

Existing indexes open and search as before, but they keep pre-1.0 search quality until you rebuild them. Run `vera index .` to pick up the new keyword fields, caller and type-relation data, and index-health metrics.

Building from source now requires fetching four grammar sources that are not tracked in git. If they are missing, the build stops early and prints the command to run:

```bash
bash scripts/bootstrap-vendored-grammars.sh
cargo build --release
```

Prebuilt binaries and package installs do not need this step. Full source-build instructions are in the [installation guide](installation.md).

### Distribution

Vera is available as prebuilt binaries on GitHub Releases, the `@vera-ai/cli` npm package, the `vera-ai` PyPI package, and Docker images at `ghcr.io/veratools/vera` (`cpu`, `cuda`, `rocm`, and, since v1.0.1, `openvino`). See the [installation guide](installation.md) and the [Docker guide](docker.md).
