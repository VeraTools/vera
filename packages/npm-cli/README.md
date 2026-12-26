# @vera-ai/cli

Vera is local code search for coding agents. Ask in plain words and get ranked functions, classes and call sites with file paths and line numbers. It also lists callers, HTTP routes, environment variable reads and implementations.

This package installs the native `vera` binary. By default, Vera runs on your CPU, with no server and no API key.

## Quick start

Run this inside a repository (Node.js 18 or later, or Bun):

```bash
npx -y @vera-ai/cli install      # or: bunx @vera-ai/cli install
vera setup --yes --index .
vera search "where expired sessions are cleaned up"
```

`install` adds a `vera` command to your user bin directory, such as `~/.local/bin`, which must be on your `PATH`. `setup` downloads a 17 MB embedding model and indexes the repository into `.vera/`, which Vera keeps out of Git. In your next repository, run `vera index .` instead.

Run `vera agent install` to teach your coding agent when to use Vera, or `vera mcp` to run it as an [MCP server](https://github.com/VeraTools/Vera/blob/master/docs/mcp.md).

If you installed with `npm install -g @vera-ai/cli`, the command is `vera-ai`: run `vera-ai install`. `npx -y @vera-ai/cli <command>` passes any command to the binary.

## Common commands

| Task | Command |
|---|---|
| Search by behavior | `vera search "retry failed uploads with backoff"` |
| Show signatures only | `vera search "request validation" --compact` |
| Find a definition | `vera structural definitions parse_config` |
| Find callers | `vera references parse_config` |
| List HTTP routes | `vera structural routes` |
| Summarize a repository | `vera overview` |
| Refresh after edits | `vera update .` or `vera watch .` |
| Check your setup | `vera doctor` |

## Privacy

With the default local model, your code and queries stay on your machine. Vera checks GitHub for a new release once a day; set `VERA_NO_UPDATE_CHECK=1` to turn that off. If you choose an embedding API with `vera setup --api`, code chunks and queries go to the endpoint you configure. An optional API reranker receives queries and candidate code.

## About this package

- It downloads the release that matches this package's version and checks its size and SHA-256 before unpacking.
- It supports Linux (x86_64, aarch64), macOS (Intel, Apple Silicon) and Windows (x86_64). Set `VERA_TARGET` to override detection, for example `VERA_TARGET=x86_64-unknown-linux-musl npx -y @vera-ai/cli install`.
- `VERA_MANIFEST_URL` points it at another release manifest.
- `vera uninstall` removes the binary, models, configuration and agent skills. It leaves the `.vera/` index in each project.

## More

[Installation](https://github.com/VeraTools/Vera/blob/master/docs/installation.md) · [Query guide](https://github.com/VeraTools/Vera/blob/master/docs/query-guide.md) · [Models](https://github.com/VeraTools/Vera/blob/master/docs/models.md) · [Benchmarks](https://github.com/VeraTools/Vera/blob/master/docs/benchmarks.md) · [Source and issues](https://github.com/VeraTools/Vera)

The default model, Blink Code, comes from [MinishLab](https://github.com/MinishLab). Vera is MIT licensed.
