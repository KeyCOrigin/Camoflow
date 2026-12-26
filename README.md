# CamoFlow

CamoFlow refines the prediction of a frozen camouflaged object detector with one velocity-head evaluation. At inference the head receives the frozen decoder feature, the initial probability map, and time zero. The Controlled result blends the clipped full update with the initial probability using α = 0.9.

| Detector ID | Detector input | Decoder feature | Main checkpoint |
|---|---|---|---|
| `zoomnext_b2` | 384², scales 0.5/1/1.5 | `hmu_2`, 64 channels | `camoflow.pth` |
| `zoomnext_b4` | 384², scales 0.5/1/1.5 | `hmu_2`, 64 channels | `camoflow.pth` |
| `sinet_v2` | 352² | `RS3.medium_gra[0]`, 32 channels | `camoflow.pth` |
| `bgnet` | 416² | `reduce1`, 64 channels | `camoflow.pth` |
| `birefnet_v2_cod` | 1024² | `decoder.decoder_blocks[3]`, 96 channels | `camoflow_seed2026.pth` |

## Quick start

For one image, install the [environment](#environment), download the two ZoomNeXt-B2 weight files described below, then run [inference](#single-image-inference). No training data or additional detector repositories are needed for this example.

The head predicts a velocity from decoder features and the frozen probability map at time zero. Each output has the detector's spatial resolution.

| Output | Computation |
|---|---|
| `frozen` | Initial probability p |
| `full` | Clip p + velocity to [0, 1] |
| `controlled` | 0.1 × frozen + 0.9 × full |

## Environment

Use Python 3.10 or 3.11 and a CUDA GPU. The following installs the PyTorch 2.8 pair. Choose the CUDA build supported by your system.

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

The ZoomNeXt implementation used by the experiments is included with its MIT license. Only for other detectors, obtain the corresponding models' source trees at the recorded commits.

```bash
git clone https://github.com/GewelsJI/SINet-V2 third_party/SINet-V2
git -C third_party/SINet-V2 checkout 5b9844c94d10a03b815c7c7039c194166a9a8ba3
git clone https://github.com/thograce/BGNet third_party/BGNet
git -C third_party/BGNet checkout 54e412f5d111075d1d7f59ad8cb01846c38f68f1
git clone https://github.com/ZhengPeng7/BiRefNet-V2 third_party/BiRefNet-V2
git -C third_party/BiRefNet-V2 checkout fe4a684e7fbc2b2740115b5139728d1e6d1364d2
```

Use `--repo` to point to an existing checkout. Download the frozen detector weights following the upstream links and filenames in the [weights guide](weights/README.md). The loader checks the file's SHA-256 and loads the detector and refiner weights strictly. For ZoomNeXt-B2, put the upstream `pvtv2-b2-zoomnext.pth` and `ZoomNeXt-B2-CamoFlow.zip` from [Releases](https://github.com/KeyCOrigin/Camoflow/releases) in `weights/`.

```bash
python scripts/verify_weights.py --detector zoomnext_b2
unzip weights/ZoomNeXt-B2-CamoFlow.zip -d weights
```

## Single-image inference

```bash
python -m camoflow infer --detector zoomnext_b2 \
  --detector-weights weights/pvtv2-b2-zoomnext.pth \
  --head weights/zoomnext_b2/camoflow.pth \
  --image path/to/image.jpg --output outputs/example.npz
```

The archive contains `frozen`, `full`, and `controlled` continuous probability maps on the detector grid. Use the detector ID and matching checkpoint filenames for other models.

## Official test evaluation

Download the COD train/test datasets from the upstream [ZoomNeXt dataset instructions](https://github.com/lartpang/ZoomNeXt#datasets). The bundled CSV manifests list exact image/mask paths relative to `--data-root`. Place or symlink the dataset directories to the listed layout. Training and development use the fixed 3,232/808 split. Official testing excludes seven exact COD10K train/test overlaps, leaving 2,019 COD10K, 250 CAMO, 76 CHAMELEON, and 4,121 NC4K images.

```bash
python -m camoflow evaluate --detector zoomnext_b2 \
  --detector-weights weights/pvtv2-b2-zoomnext.pth \
  --head weights/zoomnext_b2/camoflow.pth \
  --head weights/zoomnext_b2/direct.pth \
  --head weights/zoomnext_b2/dice.pth \
  --data-root . --output outputs/zoomnext_b2 --batch-size 4
```

Evaluation writes per-image scores and equally weighted dataset means. Exp14 evaluation stores predictions as FP16 before scoring. It resizes each prediction to the GT size, applies per-image min-max normalization and uint8 conversion, then uses PySODMetrics 1.7.1 and the auxiliary metrics. The scoring resize uses the original Pillow/SciPy OpenCV compatibility implementation. The BiRefNet detector uses 1024² native OpenCV preprocessing and BF16 autocast, with FP16 probability and feature rounding before the refiner. Use batch size 1 for BiRefNet when reproducing detector cache extraction.

## Recreate training caches and train

```bash
python -m camoflow cache --detector zoomnext_b2 \
  --detector-weights weights/pvtv2-b2-zoomnext.pth --data-root . --batch-size 4
python -m training.train_zoomnext_b2 --group camoflow

python -m camoflow cache --detector sinet_v2 \
  --detector-weights weights/SINet_V2_Net_epoch_best.pth --data-root .
python -m training.train_standard --detector sinet_v2 --method camoflow

python -m camoflow cache --detector birefnet_v2_cod \
  --detector-weights weights/BiRefNet-V2-COD-epoch_12.pth --data-root .
python -m training.train_birefnet --method camoflow --seed 2026
```

For ZoomNeXt-B4 use `training.train_standard` and generate its cache with `--batch-size 1`. For BGNet use the same trainer and the BGNet cache. The standard trainer also supports `--method direct` and `--method dice`. BiRefNet supports `direct` and `camoflow` for seeds 42, 123 and 2026. Cache creation for the four-shard detectors can run one shard at a time using `--shard 0` through `--shard 3`. The full BiRefNet cache requires about 60 GiB of disk space. Train outputs go under `outputs/`.

The primary recipe uses 10 epochs, batch size 16, AdamW at 3e-4, weight decay 1e-4, one epoch of linear warmup followed by cosine decay, gradient norm clipping at 1, and MSE velocity loss plus 0.1 times the initial-state Dice loss. The linear path samples time zero with probability 0.3 and uses uniform times for the remaining samples.

Use only locally generated, trusted training caches. The legacy commands `training.train_b2 --group B0_linear_full` and `training.train_exp14` remain available. Output directories and checkpoint keys retain their original names for compatibility.

## Reproducibility and attribution

See the [verification results and limitations](REPRODUCIBILITY.md), [third-party acknowledgements](THIRD_PARTY.md) and [rights notice](NOTICE.md).
