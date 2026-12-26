# Running on real devices

A cluster is one **requester** and any number of **workers**. Workers start without a model: the requester
sends each one its variant, so nothing has to be copied by hand.

## 1. On every worker

Any Linux or macOS machine with Python 3.10 or newer (Raspberry Pi OS 64-bit, a normal computer):

```bash
python3 -m venv ~/vp && . ~/vp/bin/activate
pip install "variant-parallelism[worker] @ git+https://github.com/VariantParallelism/variant-parallelism"
export VP_TOKEN=choose-a-secret
vp worker --threads 4
```

The Jetson Nano comes with an older Python. Use the container there, as described in the
[demo](https://github.com/VariantParallelism/demo#run-it-on-raspberry-pi-and-jetson-nano-boards).

This installs NumPy and LiteRT, not TensorFlow. To start it at boot, see
[scripts/vp-worker.service](../scripts/vp-worker.service).

## 2. On the requester

Export the variants, list your devices, and run:

```bash
vp export runs/vp-cifar10 --quant dynamic
vp samples cifar10 --count 500 --out samples.npz
cp configs/cluster.example.yaml cluster.yaml     # edit hosts and variants
export VP_TOKEN=choose-a-secret
vp requester cluster.yaml --manifest runs/vp-cifar10/tflite-dynamic/manifest.json --images samples.npz
```

It prints accuracy, latency percentiles and per-device compute times. From Python:

```python
from variant_parallelism.runtime.requester import Requester, load_deployments

nodes = [{"host": "192.168.1.11", "variant": "v1"}, {"host": "192.168.1.12", "variant": "v5"}]
with Requester(load_deployments("manifest.json", nodes)) as requester:
    requester.wait_ready()
    result = requester.infer(image, deadline_ms=100)   # uint8 array, H x W x 3
    print(result.label, result.answered, result.latency_ms)
```

## Behaviour

* The requester answers when all live workers have replied or the deadline passes, with whatever it has.
* A worker that disconnects is retried twice a second and gets its model again. A silent one (power
  loss) is dropped after three missed heartbeats; until then each request waits for the deadline.
* A worker that falls behind skips to the newest request.
* If no worker answers, `infer` raises `NoAnswer`.
* Give the smallest variant to the slowest device: `vp bench manifest.json` measures a device.

## Security

Use this on a trusted network. The token stops accidental connections, but it and all images travel
unencrypted; use a VPN or SSH tunnels otherwise. Messages are JSON and raw arrays, never pickles.

## Without devices

`scripts/local_cluster.sh MANIFEST samples.npz` starts one process per variant, each on its own core.
`scripts/fault_tolerance.py` also starts them and then kills one after another. `vp worker` can also emulate
problems: `--delay-ms`, `--jitter-ms`, `--drop-rate`.
