# CamoFlow

CamoFlow is a lightweight, single-step mask-refinement head for frozen camouflaged-object detectors. The released heads were trained and evaluated with ZoomNeXt-PVTv2-B2, ZoomNeXt-PVTv2-B4, BGNet, SINet-V2, and CamoDiffusion. FPNet is not included because its available COD checkpoint could not be loaded and no FPNet refiner was trained.

For non-diffusion detectors, CamoFlow makes one velocity-head call at transport time t=0. CamoDiffusion retains its original ten denoising calls and adds one CamoFlow call after its official time-ensemble prediction.

## Repository layout

- camoflow/ contains the FlowHead, feature adapters, update functions, and frozen detector adapters.
- models/ contains the upstream model code needed by those adapters. Each upstream license and notice is kept with its source where available.
- configs/ contains detector interfaces, the fixed training/development manifests, and a COD10K overlap audit.
- scripts/cache_features.py extracts the frozen detector feature cache.
- scripts/train_refiner.py trains Dice-only, Direct, or Linear CamoFlow refiners.
- scripts/infer.py runs frozen and refined single-image predictions.
- evaluation/score.py computes the per-image COD metrics.
- weights/ contains the weight manifest and archive checksums. The five local ZIP archives are in weights/archives/.

## Environment

The reference validation used Python 3.9, PyTorch 2.8.0, CUDA 12.1, and an NVIDIA RTX 3090. Install a PyTorch and torchvision pair matching your CUDA driver first. Then install the remaining requirements:

~~~bash
python -m pip install -r requirements.txt
~~~

The ZoomNeXt and CamoDiffusion imports use timm APIs validated with timm 0.6.13. If the installed torchvision package does not register the optional NMS operator, the detector module declares its schema before importing upstream model code.

## Detector weights

CamoFlow ZIP files contain only the trained refiner state, its detector configuration, and a loading note. Frozen detector weights and datasets are intentionally excluded. Download base detector weights from their upstream distribution and check their terms before use.

The archive names, experiment provenance, SHA256 hashes, adapter requirements, and upstream base-weight sources are recorded in weights/weights_manifest.json. FPNet is marked unavailable there. The exact provenance of the user-supplied B4 base detector checkpoint was not recorded in the experiment metadata.

## Cache and training

The cache builder expects the fixed 3,232/808 manifests under configs/. Their image paths are relative to a local historical project data root. Provide the corresponding dataset root and the upstream detector checkpoint:

~~~bash
python scripts/cache_features.py \
  --detector zoomnext_b2 \
  --data-root /path/to/camoflow-project \
  --base-checkpoint /path/to/zoomnext-b2-cod.pth \
  --output cache/zoomnext_b2.pt
~~~

For BGNet and CamoDiffusion, the bundled model source is used automatically. SINet-V2 also uses its bundled source. The training data and model weights are not included.

The feature-channels and adapter settings follow the released detector interfaces:

| Detector | Channels | Adapter |
| --- | ---: | --- |
| ZoomNeXt-PVTv2-B2 | 64 | none |
| ZoomNeXt-PVTv2-B4 | 64 | none |
| BGNet | 64 | none |
| SINet-V2 | 32 | resize_conv1x1 |
| CamoDiffusion | 32 | conv1x1 |

Train the CamoFlow objective for ten epochs:

~~~bash
python scripts/train_refiner.py \
  --cache cache/zoomnext_b2.pt \
  --method camoflow \
  --feature-channels 64 \
  --adapter-mode none \
  --checkpoint-dir checkpoints/zoomnext_b2
~~~

Use --method dice for Dice-only or --method direct for direct residual MSE plus Dice. The training defaults are batch size 16 and ten epochs. The --resume flag resumes an interrupted run from its latest state. The FlowHead receives the same one-step state and time convention used at inference.

## Inference

The single-image command saves raw FP32 .npy probability maps for Frozen, Full, and Controlled predictions:

~~~bash
python scripts/infer.py \
  --detector zoomnext_b2 \
  --image /path/to/image.jpg \
  --base-checkpoint /path/to/zoomnext-b2-cod.pth \
  --camoflow-checkpoint weights/archives/ZoomNeXt-B2-CamoFlow.zip \
  --output-dir outputs/example
~~~

The inference loader accepts the ZIP directly or an extracted checkpoint_epoch10.pth member. The fixed Controlled rule is P0 + 0.9 * (clamp(P0 + V, 0, 1) - P0). CamoDiffusion uses a stable image-specific sampling seed in manifest mode and runs its original ten-step sampler before one FlowHead call.

For manifest inference, provide a CSV with dataset, id, and image_relpath columns. Use --manifest, --data-root, and the same checkpoint arguments.

## Evaluation

The evaluator expects a prediction directory and a ground-truth directory with matching filename stems:

~~~bash
python evaluation/score.py \
  --pred-dir outputs/example/CHAMELEON/controlled \
  --gt-dir /path/to/CHAMELEON/GT \
  --output outputs/example/controlled_metrics.csv
~~~

Predictions are resized to each original GT size and normalized per image before conversion to uint8, following the fixed COD scoring protocol. Reported metrics are S-measure, Weighted F-measure, Mean E-measure, MAE, Pixel AP, IoU@0.5, Boundary F1, Thin Recall, and Near-BG FP rate.

## Reproducibility and limitations

- The checkpoint selected for each published refiner is epoch 10. Training split manifests are the historical fixed 3,232/808 split.
- B2 uses the Exp13B B0_linear_full Flow Matching checkpoint. B4, BGNet, and SINet-V2 use their Exp14 *_camoflow checkpoints. CamoDiffusion uses the Exp15 camodiffusion_camoflow checkpoint.
- Refinement runs use one FlowHead evaluation. CamoDiffusion itself still uses ten denoising evaluations.
- Upstream source license and redistribution conditions are not uniform. See docs/third_party_and_release_notes.md before public redistribution. CamoDiffusion's upstream checkout did not include a project-level license.
- The current evaluation command is per-image. Dataset aggregation and paired bootstrap should be performed with the same sample IDs and the project-specific analysis workflow.

## Citation

Please cite the upstream detector papers and the CamoFlow work when using the corresponding code or weights. Upstream detector references and links are retained in models/*/README.md where available.

