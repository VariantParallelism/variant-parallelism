# Datasets

`./reproduce.sh` downloads everything except ImageNet to `$VP_DATA` (default `./data`). To do it beforehand:

```bash
vp download cifar10 cifar100 mnist fashion_mnist svhn food101
```

| dataset | download | disk space |
|---|---|---|
| CIFAR-10, CIFAR-100 | 0.2 GB each | 0.5 GB each |
| MNIST, Fashion-MNIST | 0.05 GB | 0.4 GB |
| SVHN | 1.6 GB | 3.3 GB |
| Food-101 | 4.7 GB | 25 GB |
| ImageNet, validation set | 6.3 GB | 13 GB |
| ImageNet, training set | 138 GB | about 300 GB |

## ImageNet

Request access at <https://image-net.org> and put the archives here, still packed:

```
$VP_DATA/downloads/manual/ILSVRC2012_img_val.tar        # enough for the VP figures
$VP_DATA/downloads/manual/ILSVRC2012_img_train.tar      # only for training
```

With the validation set, `./reproduce.sh vp` evaluates our released weights. `--imagenet train` trains on ImageNet, which
we tested for a few steps only. If you add the training archive later, delete `$VP_DATA/imagenet2012` first.
