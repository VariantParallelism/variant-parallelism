# Datasets

`./reproduce.sh` downloads everything except ImageNet by itself. To fetch datasets beforehand:

```bash
export VP_DATA=~/vp-data        # where datasets live; default: ./data
vp download cifar10 cifar100 mnist fashion_mnist svhn food101
```

`vp download` uses TensorFlow Datasets and then decodes the training images into `$VP_DATA/vp_cache`,
which parallel jobs share. It can be repeated; finished parts are skipped. In the container:

```bash
docker run --rm -v ~/vp-data:/data --entrypoint vp ghcr.io/variantparallelism/artifact \
  download cifar10 cifar100
```

| dataset | used by | download | disk space, all files |
|---|---|---|---|
| CIFAR-10 | VP, VIP | 0.2 GB | 0.5 GB |
| CIFAR-100 | VP, VIP | 0.2 GB | 0.5 GB |
| MNIST, Fashion-MNIST | VP | 0.05 GB | 0.4 GB |
| SVHN (cropped digits) | VP | 1.6 GB | 3.3 GB |
| Food-101 | VP | 4.7 GB | 25 GB |
| ImageNet, validation set | VP Fig. 5–7 (d), Table V | 6.3 GB | 13 GB |
| ImageNet, training set | only to train on ImageNet | 138 GB | about 300 GB |

Sizes are approximate. `$VP_DATA/downloads` can be deleted once a dataset is prepared. SVHN includes
the `extra` split because TensorFlow Datasets always fetches it; it is not used for training.

## ImageNet

ImageNet may not be redistributed. Request access at <https://image-net.org>, download the
ILSVRC 2012 archives and, without unpacking them, put them here:

```
$VP_DATA/downloads/manual/ILSVRC2012_img_val.tar        # 6.3 GB, enough for the VP figures
$VP_DATA/downloads/manual/ILSVRC2012_img_train.tar      # 138 GB, only for --imagenet train
```

* **VP figures without training.** With the validation archive in place, `./reproduce.sh vp` fetches the
  released weights of the March 2023 run and evaluates them. This is what `results/` contains.
* **Training.** `./reproduce.sh vp --imagenet train` and `./reproduce.sh vip --imagenet train` also train
  on ImageNet. We tested this code for a few steps only, never a full training, which takes many
  GPU-days. It is the only way to fill Fig. 4 of the VIP paper.
* Without the archives, the ImageNet panels say "not run"; everything else is unaffected.

To prepare ImageNet by hand after copying the archives: `vp download imagenet`. If you add the
training archive later, delete `$VP_DATA/imagenet2012` first, so that it is prepared again.
