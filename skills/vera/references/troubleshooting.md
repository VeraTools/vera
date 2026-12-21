# Troubleshooting

## `no index found ... or any parent directory`

Cause:

- the repository has not been indexed yet
- the command is running outside any indexed directory

Fix:

```sh
vera index .
```

Run it from the repository root. Search, grep, structural, references, overview, stats, and update commands resolve the nearest `.vera/` up the directory tree, so they work from subdirectories too.

A first index can take several minutes. Give the shell command a long timeout or run it in the background, and use rg until it finishes; an interrupted API-mode run reuses its finished embeddings. If this is not a code repository you will work in, or you cannot run shell commands, use your usual search tools instead.

## Results Are Stale

Cause:

- code changed after the last index

Fix:

```sh
vera update .
```

Works from any subdirectory; it refreshes the repository root's index. If it reports no changes but results are still stale, run `vera update . --verify` to hash every file.

## Index format version mismatch

Pre-v3 indexes use an older format (v2/`sqlite-vec`). Rebuild in place:

```sh
vera index .
```

`--replace` is not needed for an incompatible or broken index.

## Local ONNX Inference Fails

Check:

```sh
vera doctor
```

Common causes:

- ONNX Runtime auto-download failed (check network, or set `ORT_DYLIB_PATH`)
- local model assets have not been downloaded yet
- GPU backend missing drivers (CUDA 12+ for `--onnx-jina-cuda`, ROCm for `--onnx-jina-rocm`, DirectX 12 for `--onnx-jina-directml`, macOS Apple Silicon for `--onnx-jina-coreml`, Intel GPU/iGPU on Linux for `--onnx-jina-openvino`)
- non-CPU ONNX session loading failed after dependency checks passed; Vera retries runtime embedding and reranker setup on CPU and logs a warning

Helpful commands:

```sh
vera setup --blink-code          # switch to default CPU backend (no ONNX Runtime)
vera setup --onnx-jina-cuda      # re-download with CUDA ORT
vera doctor                      # basic health check
vera doctor --probe              # deeper ONNX session check
vera doctor --json               # machine-readable diagnostics
vera repair                      # re-fetch missing local assets without full setup
vera backend                     # switch GPU/model backend without re-running setup
```

On constrained GPUs, pass `--low-vram` to `vera index` to force conservative batch settings.

## API Mode Fails

Re-run setup and enter the endpoint URL, model ID, and API key:

```sh
vera setup --api
```

For non-interactive setup, check these variables before running `vera setup --api --yes`:

- `EMBEDDING_MODEL_BASE_URL`
- `EMBEDDING_MODEL_ID`
- `EMBEDDING_MODEL_API_KEY`

Optional reranker values must either all be present or all be absent in non-interactive setup.

- **Origin-bound API keys (v3):** Saved API keys are bound to the endpoint origin (`scheme://host:port`). If you override `*_MODEL_BASE_URL` to a different origin, also export `*_API_KEY` or re-run `vera setup --api`.
- **`vera doctor` exits 1 in API mode:** Check that `EMBEDDING_MODEL_BASE_URL`, `EMBEDDING_MODEL_ID`, and `EMBEDDING_MODEL_API_KEY` are configured or exported.

## Too Much Noise

Narrow with `--lang`, `--path`, `--type`, or `--limit`, and describe behavior rather than vague nouns. See `references/query-patterns.md`.

## Exact Match Requested

Use `vera grep` for exact text/regex inside indexed files, or `rg` for file names, counts, and unindexed files. See `references/query-patterns.md`.

## Debugging Exclusion Rules

If unexpected files are indexed or missing from results:

```sh
vera explain-path path/to/file
```

Use `vera stats --json` if you need to inspect parse failures, tree-sitter error nodes, or Tier 0 fallback counts across the whole index.

Check `.veraignore` syntax (gitignore format). Remember: `.veraignore` replaces `.gitignore` rules entirely unless you add `#include .gitignore` at the top to merge both. When using `#include .gitignore`, only add patterns that aren't already in `.gitignore`.
