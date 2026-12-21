# Docker

Vera publishes images that run the MCP server, or any other Vera command, in a container. All images are linux/amd64.

| Image | Base | Backend | For |
|---|---|---|---|
| `ghcr.io/veratools/vera:cpu` | `debian:trixie-slim` | Blink Code | Any machine |
| `ghcr.io/veratools/vera:cuda` | `nvidia/cuda:13.1.1-runtime` | Jina ONNX, CUDA | NVIDIA GPUs |
| `ghcr.io/veratools/vera:rocm` | `rocm/dev-ubuntu-24.04:6.4.4` | Jina ONNX, ROCm | AMD GPUs |
| `ghcr.io/veratools/vera:openvino` | `ubuntu:24.04` with OpenVINO | Jina ONNX, OpenVINO | Intel GPUs and iGPUs |

The `cpu`, `cuda`, `rocm`, and `openvino` tags follow the latest stable release. For repeatable deployments, pin a version tag such as `2.1.3-cpu`.

Each image sets `VERA_BACKEND`, which takes priority over a backend saved with `vera setup`. Pass `-e VERA_BACKEND=<backend>` to use a different one. Indexes built before v3.0.0 must be rebuilt with `index .`; see [v3 migration](migration-v3.md#docker-images) (or [v2 migration](migration-v2.md#docker-images) if upgrading from 1.x).

## Run the MCP server

The container runs as a non-root user (`vera`, UID 10001) with `/workspace` as its default working directory and starts `vera mcp` by default. Mount your project at `/workspace` and keep `-i` so the server can read from stdin. On Linux hosts where the mounted workspace is owned by your user, pass `--user "$(id -u):$(id -g)"` so `.vera/` stays owned by you. For GPU images (`/dev/kfd`, `/dev/dri`), also add `--group-add` for the host device groups (for example `--group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)"`).

CPU:

```bash
docker run --rm -i -v "$(pwd):/workspace" -w /workspace ghcr.io/veratools/vera:cpu
```

NVIDIA:

```bash
docker run --rm -i --gpus all -v "$(pwd):/workspace" -w /workspace ghcr.io/veratools/vera:cuda
```

AMD:

```bash
docker run --rm -i --device=/dev/kfd --device=/dev/dri -v "$(pwd):/workspace" -w /workspace ghcr.io/veratools/vera:rocm
```

Intel:

```bash
docker run --rm -i --device=/dev/dri -v "$(pwd):/workspace" -w /workspace ghcr.io/veratools/vera:openvino
```

## Configure an MCP client

Point the client at `docker` instead of `vera`:

```json
{
  "mcpServers": {
    "vera": {
      "command": "docker",
      "args": ["run", "--rm", "-i", "-v", "/path/to/project:/workspace", "-w", "/workspace", "ghcr.io/veratools/vera:cpu"]
    }
  }
}
```

For a GPU image, add its device flags to `args` (and on Linux hosts where the mounted workspace is owned by your user, add `"--user", "<uid>:<gid>"` and `--group-add` for any required device groups such as `/dev/kfd` and `/dev/dri/renderD128`), for example:

```json
{
  "mcpServers": {
    "vera": {
      "command": "docker",
      "args": ["run", "--rm", "-i", "--gpus", "all", "-v", "/path/to/project:/workspace", "-w", "/workspace", "ghcr.io/veratools/vera:cuda"]
    }
  }
}
```

## Keep downloaded models between runs

Starting with 2.6, the CPU image uses Blink Code. To keep using the Potion Code model, pass `-e VERA_BACKEND=potion-code` to `docker run`. Indexes built before v3.0.0 must be rebuilt with `index .` (or `index --replace .` when switching models on an existing v3 index).

On first use, the CPU image downloads the selected model, and the GPU images download their ONNX models and runtime. Images set `VERA_HOME=/var/cache/vera`, so mount a volume there to reuse downloaded models across runs:

```bash
docker run --rm -i \
  -v "$(pwd):/workspace" -w /workspace \
  -v vera-models:/var/cache/vera \
  ghcr.io/veratools/vera:cpu
```

If you are migrating from an older setup that mounted a volume at `/root/.local/share/vera` or `/root/.vera`, mount that volume at `/var/cache/vera` instead. Because the container now runs as `vera` (UID 10001), it cannot read `/root`, and root-owned directories inside an existing cache volume must be chowned to UID/GID 10001 (for example, `docker run --rm --user 0:0 -v vera-models:/var/cache/vera alpine chown -R 10001:10001 /var/cache/vera`) or run with `--user "$(id -u):$(id -g)"` matching the volume owner. You can set `VERA_HOME` to any writable path inside the container.

## Run other commands

Pass a command after the image name to replace `mcp`:

```bash
docker run --rm -v "$(pwd):/workspace" -w /workspace ghcr.io/veratools/vera:cpu index .
docker run --rm -v "$(pwd):/workspace" -w /workspace ghcr.io/veratools/vera:cpu search "authentication logic"
docker run --rm -v "$(pwd):/workspace" -w /workspace ghcr.io/veratools/vera:cpu stats
```

## GPU requirements

| Image | Host requirements |
|---|---|
| `cuda` | NVIDIA driver that supports CUDA 13.1, and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) |
| `rocm` | AMD GPU with ROCm 6 drivers; `/dev/kfd` and `/dev/dri` accessible (pass numeric host device GIDs such as `--group-add "$(stat -c '%g' /dev/kfd)" --group-add "$(stat -c '%g' /dev/dri/renderD128)"` if host GIDs differ from the image) |
| `openvino` | Intel GPU or iGPU with the Intel compute runtime; `/dev/dri` accessible (pass the numeric host render GID such as `--group-add "$(stat -c '%g' /dev/dri/renderD128)"` if host GIDs differ from the image); Linux x86_64 only |

## Build the images yourself

The Dockerfiles package a prebuilt binary, so build Vera first. It must be a Linux x86_64 build. From the repository root on a Linux x86_64 machine:

```bash
./scripts/bootstrap-vendored-grammars.sh
cargo build --locked --release -p vera-cli
mkdir -p dist && cp target/release/vera dist/

docker build -f docker/Dockerfile.cpu -t vera:cpu .
docker build -f docker/Dockerfile.cuda -t vera:cuda .
docker build -f docker/Dockerfile.rocm -t vera:rocm .
docker build -f docker/Dockerfile.openvino -t vera:openvino .
```

The bootstrap script downloads grammar sources that the build needs. On macOS or Windows, run the build inside a Linux container:

```bash
docker run --rm --platform linux/amd64 -v "$(pwd):/src" -w /src rust:1.92 \
  bash -c './scripts/bootstrap-vendored-grammars.sh && cargo build --locked --release -p vera-cli && mkdir -p dist && cp target/release/vera dist/'
```

The ROCm Dockerfile pulls its base from Vera's GitHub Container Registry mirror, which can require `docker login ghcr.io`.
