<div align="center">

<img width="1584" height="539" alt="vera" src="https://github.com/user-attachments/assets/c866fc70-b1e6-400b-aaf7-fa68721a4955" />

# Vera

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/VeraTools/Vera/blob/master/LICENSE)
[![CI](https://github.com/VeraTools/Vera/actions/workflows/ci.yml/badge.svg)](https://github.com/VeraTools/Vera/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/@vera-ai/cli)](https://www.npmjs.com/package/@vera-ai/cli)
[![PyPI](https://img.shields.io/pypi/v/vera-ai)](https://pypi.org/project/vera-ai/)
[![GitHub release](https://img.shields.io/github/v/release/VeraTools/Vera?include_prereleases&sort=semver)](https://github.com/VeraTools/Vera/releases)
[![Languages](https://img.shields.io/badge/languages-65-green.svg)](docs/supported-languages.md)

**Local code search for coding agents. Ask in plain words, get the functions that answer.**

[Install](docs/installation.md) · [Query guide](docs/query-guide.md) · [Features](docs/features.md) · [Benchmarks](docs/benchmarks.md) · [All docs](docs/README.md)

</div>

Vera indexes a repository and returns ranked functions, classes and call sites with file paths and line numbers. It also lists the callers of a function, HTTP routes, environment variable reads and implementations. It is one binary that runs on a CPU, with no server and no API key.

On 1,251 search tasks across 63 open-source repositories, Vera 3.0 ties ColGREP 1.8.5 on ranking quality (0.843 and 0.844 nDCG@10). Indexing the code those tasks search took about 24 seconds, against about 1,054 for ColGREP. Timings are approximate because other jobs were running. [Method and full table](docs/benchmarks.md#vera-colgrep-and-zvec-grep-december-2026).

![vera search demo](docs/assets/vera-demo.gif)

## Quick start

Run this inside a repository:

```bash
npx -y @vera-ai/cli install      # or: bunx @vera-ai/cli install, uvx vera-ai install
vera setup --yes --index .
vera search "where expired sessions are cleaned up"
```

`install` adds a `vera` command to your user bin directory. `setup` downloads a 17 MB embedding model, then indexes the repository into `.vera/`, which Vera keeps out of Git. Search works offline after that.

Run `vera agent install` to teach your coding agent when to use Vera. After you edit code, `vera update .` re-indexes the changed files and `vera watch .` does it continuously. In your next repository, only `vera index .` is needed.

The [installation guide](docs/installation.md) covers other install methods, GPUs, Docker and CI.

## What it can answer

These outputs are from [Flask at `49943b5`](https://github.com/pallets/flask/tree/49943b5a94413a530761350f04e896f76e8d620e).

Search by behavior. `--compact` shows signatures; leave it out for full bodies.

````text
$ vera search "load config from environment variables" --compact --limit 2
```src/flask/config.py:50-247 class:Config (part 1)
class Config(dict):  # type: ignore[type-arg] ...
```

```src/flask/cli.py:698-763 function:load_dotenv
def load_dotenv(
    path: str | os.PathLike[str] | None = None, load_defaults: bool = True
) -> bool: ...
```
````

Find who calls a function:

````text
$ vera references load_dotenv --path src
```src/flask/app.py:717-721 method:run

        if get_load_dotenv(load_dotenv):
            cli.load_dotenv()

            # if set, env var overrides existing value
```

```src/flask/cli.py:508-512 function:_env_file_callback
    # Load if a value was passed, or we want to load default files, or both.
    if value is not None or ctx.obj.load_dotenv_defaults:
        load_dotenv(value, load_defaults=ctx.obj.load_dotenv_defaults)

    return value
```
````

Find where an environment variable is used, and what implements an interface:

````text
$ vera structural env FLASK_DEBUG --compact
```src/flask/cli.py:468-482 function:_set_debug
def _set_debug(ctx: click.Context, param: click.Option, value: bool) -> bool | None:
    # If the flag isn't provided, it will default to False. Don't use
    # that, let debug be set by env in that case. ...
```

```src/flask/helpers.py:28-33 function:get_debug_flag
def get_debug_flag() -> bool: ...
```

$ vera structural impls SessionInterface --compact
```src/flask/sessions.py:284-385 class:SecureCookieSessionInterface
class SecureCookieSessionInterface(SessionInterface): ...
```
````

`vera structural routes` lists HTTP routes, and `vera overview` summarizes an unfamiliar repository. Callers are matched by name from the syntax tree, not resolved by a type checker. The [feature guide](docs/features.md) has every command.

## Use it with a coding agent

For agents with a shell, such as Claude Code, Codex, Cursor or OpenCode, install the skill:

```bash
vera agent install
```

The skill tells the agent when to search with Vera and when `rg` or reading a file is the better choice. For clients built around MCP, Vera is also an MCP server:

```bash
claude mcp add vera -- vera mcp
```

The [MCP guide](docs/mcp.md) covers other clients.

### Does it save context?

Fresh agent sessions answered 10 questions about Flask, each needing several files (Factory Droid, GLM-5.3 at high effort, 40 sessions, about 65.8M prompt tokens). Every setup scored 10/10 under blind grading, so the difference is in how much the agent read:

| Setup | Score | Tool calls | Prompt tokens |
|---|---:|---:|---:|
| `rg` and file reads only | 10.0/10 | 598 | 21.00M |
| Semble CLI, local model | 10.0/10 | 566 | 18.49M (-12%) |
| Vera, local Potion Code | 10.0/10 | 521 | 15.39M (-27%) |
| Vera, API mode (Qwen3 embeddings and reranker) | 10.0/10 | 453 | 10.91M (-48%) |

This is one repository, 10 questions, one model and one run per cell. Only the API-mode reduction was statistically significant (95% interval -62% to -13%). Two earlier runs, with other models and an older skill, used **more** tokens with Vera (+58% and +15%). The runs predate the current default model, Blink Code. [Full results and method](docs/benchmarks.md#agent-context-efficiency-benchmark).

## How it compares

| Tool | Use it when | Compared with Vera |
|---|---|---|
| [ripgrep](https://github.com/BurntSushi/ripgrep) | You know the exact text, or need every match | Needs no index and is always current. It matches text; it does not rank by meaning. Keep using it alongside Vera. |
| [Semble](https://github.com/MinishLab/semble) | You want search from Python, or a simpler tool | Slightly higher ranking quality in our last test (0.851 against 0.844, Semble 0.5.5 and Vera 2.0.1) and faster queries. Vera's index was 4.7 GB against 32 GB, and Vera adds callers, routes and other lookups. |
| [ColGREP](https://github.com/lightonai/next-plaid) | Most of your searches describe behavior | Level overall. ColGREP is slightly ahead on descriptions of behavior (0.843 against 0.829), Vera on symbol names (0.959 against 0.936). Vera indexes much faster. |

We ran these tests ourselves. Versions, scoring and limits are in [benchmarks](docs/benchmarks.md#retrieval-benchmarks).

## Models and privacy

The default model, [Blink Code](https://huggingface.co/minishlab/blink-code-16M-int8), runs on your CPU, and your code and queries stay on your machine. Vera uses the network only to download itself and its model, and to check GitHub for a new release once a day (`VERA_NO_UPDATE_CHECK=1` turns that off).

`vera setup --api` uses an embedding API and an optional reranker instead. With the recommended OpenRouter models, ranking quality rose from 0.849 to 0.870 nDCG@10 on a 320-task subset that we also use for tuning. API mode sends code chunks and queries to the endpoint you choose. [Models and backends](docs/models.md) covers GPUs, local servers and [exactly what is sent](docs/models.md#what-leaves-your-machine).

## Credits

Vera's local models, Blink Code and Potion Code, come from [MinishLab](https://github.com/MinishLab). So does the 1,251-task benchmark, published with [Semble](https://github.com/MinishLab/semble).

Vera replaces Pampax, my fork of an earlier code search tool called PAMPA.

## Help and contributing

Report bugs in [GitHub Issues](https://github.com/VeraTools/Vera/issues) or ask on [Discord](https://discord.gg/rXNQXCTWDt). See [how Vera works](docs/how-it-works.md), [what's new](docs/whats-new.md) and [contributing](CONTRIBUTING.md).

Vera is [MIT licensed](LICENSE).
