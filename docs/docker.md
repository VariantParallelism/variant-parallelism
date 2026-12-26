# Containers

| image | content | platforms |
|---|---|---|
| `ghcr.io/variantparallelism/artifact` | training, evaluation, figures | x86_64 |
| `ghcr.io/variantparallelism/node` | worker and requester | x86_64, arm64 |

## Reproduce a paper

Needs an NVIDIA GPU, a driver for CUDA 12, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
**We have not tested the GPU path of this image.**

```bash
mkdir -p vp-data vp-runs
docker run --rm --gpus all --shm-size 8g --user "$(id -u):$(id -g)" \
  -v "$PWD/vp-data:/data" -v "$PWD/vp-runs:/runs" ghcr.io/variantparallelism/artifact vp
```

Use `vip` for the other paper and `--quick` for a short check, which also works without `--gpus all`.

Redraw our figures, without data or GPU:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/vp-runs:/runs" --entrypoint vp \
  ghcr.io/variantparallelism/artifact figures vp --runs results --out /runs/figures-published/vp
```

## Run a cluster on one machine

```bash
export VP_MODELS=/path/to/tflite-dynamic     # from `vp export` or the release
export VP_SAMPLES=/path/to/samples.npz       # from `vp samples` or the release
docker compose -f docker/compose.yaml up --abort-on-container-exit --exit-code-from requester
```

## Build

```bash
docker build -f docker/node.Dockerfile -t ghcr.io/variantparallelism/node .
docker build -f docker/artifact.Dockerfile -t ghcr.io/variantparallelism/artifact .   # 25 GB of disk space
```

On an ARM machine, add `--platform linux/amd64` for the artifact image.
