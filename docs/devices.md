# Running on real devices

Workers start without a model. The requester sends each one its variant.

## 1. On every worker

Needs Linux or macOS with Python 3.10 or newer. For a Jetson Nano, use the
[container](https://github.com/VariantParallelism/demo#run-it-on-raspberry-pi-and-jetson-nano-boards).

```bash
python3 -m venv ~/vp && . ~/vp/bin/activate
pip install "variant-parallelism[worker] @ git+https://github.com/VariantParallelism/variant-parallelism"
export VP_TOKEN=choose-a-secret
vp worker --threads 4
```

[scripts/vp-worker.service](../scripts/vp-worker.service) starts it at boot.

## 2. On the requester

```bash
vp export runs/vp-cifar10 --quant dynamic
vp samples cifar10 --count 500 --out samples.npz
cp configs/cluster.example.yaml cluster.yaml     # edit hosts and variants
export VP_TOKEN=choose-a-secret
vp requester cluster.yaml --manifest runs/vp-cifar10/tflite-dynamic/manifest.json --images samples.npz
```

Or from Python:

```python
from variant_parallelism.runtime.requester import Requester, load_deployments

nodes = [{"host": "192.168.1.11", "variant": "v1"}, {"host": "192.168.1.12", "variant": "v5"}]
with Requester(load_deployments("manifest.json", nodes)) as requester:
    requester.wait_ready()
    result = requester.infer(image, deadline_ms=100)   # uint8 array, H x W x 3
    print(result.label, result.answered, result.latency_ms)
```

## Good to know

* The requester answers when all live workers have replied, or at the deadline with what it has. Without any answer,
  `infer` raises `NoAnswer`.
* Lost workers are reconnected and get their model again.
* Give the smallest variant to the slowest device. `vp bench manifest.json` measures a device.
* `--delay-ms`, `--jitter-ms` and `--drop-rate` of `vp worker` emulate problems.
* Use a trusted network. The token and the images travel unencrypted.
