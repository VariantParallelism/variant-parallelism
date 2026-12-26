# Containers

| image | content | platforms |
|---|---|---|
| `ghcr.io/variantparallelism/artifact` | training, evaluation, figures; TensorFlow with CUDA | x86_64 |
| `ghcr.io/variantparallelism/node` | worker and requester for edge devices; NumPy and LiteRT | x86_64, arm64 |

## Reproduce a paper

Needs Docker, an NVIDIA GPU with a driver for CUDA 12, and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
mkdir -p vp-data vp-runs
docker run --rm --gpus all --shm-size 8g --user "$(id -u):$(id -g)" \
  -v "$PWD/vp-data:/data" -v "$PWD/vp-runs:/runs" ghcr.io/variantparallelism/artifact vp
```

Use `vip` instead of `vp` for the VIP paper, and add `--quick` for a check that takes minutes. Without a
GPU, leave out `--gpus all`; only `--quick` is practical then. **The GPU path of this image is untested**: we
had no machine with both Docker and an NVIDIA GPU. The same packages were used for `results/` outside a
container. Datasets stay in `vp-data`, models and logs
in `vp-runs`, figures in `vp-runs/figures`. Run the same command again to continue after an
interruption.

To redraw the figures from the published results, without data or GPU:

```bash
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/vp-runs:/runs" --entrypoint vp \
  ghcr.io/variantparallelism/artifact figures vp --runs results --out /runs/figures-published/vp
```

## Run a cluster

On every device: `docker run -d --restart unless-stopped -p 7700:7700 -e VP_TOKEN=choose-a-secret
ghcr.io/variantparallelism/node`. Then follow [devices.md](devices.md) for the requester.

All on one machine, with one container per device:

```bash
export VP_MODELS=/path/to/tflite-dynamic     # folder with manifest.json, from `vp export` or a release
export VP_SAMPLES=/path/to/samples.npz       # from `vp samples` or a release
docker compose -f docker/compose.yaml up --abort-on-container-exit --exit-code-from requester
```

## Build the images

```bash
docker build -f docker/artifact.Dockerfile -t ghcr.io/variantparallelism/artifact .
docker build -f docker/node.Dockerfile -t ghcr.io/variantparallelism/node .
```

The artifact image is large, because TensorFlow's CUDA libraries are several GB; allow 25 GB of
free disk space for the build. Its packages are pinned in `requirements-lock.txt`, the versions used for
`results/`. On an ARM machine, such as a Mac with Apple silicon, add `--platform linux/amd64` for the
artifact image; it then runs emulated and is only good for redrawing figures. For the node image on
several platforms:

```bash
docker buildx build --platform linux/amd64,linux/arm64 -f docker/node.Dockerfile \
  -t ghcr.io/variantparallelism/node --push .
```

## Publish

`.github/workflows/docker.yml` builds both images and pushes them to the GitHub Container Registry
when a tag such as `v0.1.0` is pushed, or when started by hand. By hand from a computer:

```bash
gh auth refresh -s write:packages
gh auth token | docker login ghcr.io -u YOUR_GITHUB_USER --password-stdin
docker push ghcr.io/variantparallelism/artifact
```

New packages are private. An organisation owner makes each one public once, under *Packages →
package → Package settings → Change visibility*.
