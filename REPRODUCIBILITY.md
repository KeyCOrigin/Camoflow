# Reproducibility

## Original RTX 3090 validation

The frozen detector file hashes matched the release manifest. All 18 packaged heads and the applicable SINet-V2 and BiRefNet adapters loaded strictly. All five ZIP files passed CRC, per-checkpoint SHA-256, and archive SHA-256 checks.

An RTX 3090 single-image smoke test used the existing CHAMELEON image `animal-1` and each detector's main CamoFlow checkpoint. The reference inference routines and the release adapter were evaluated with the same input and runtime. Frozen, Full, and Controlled maps matched exactly after FP16 storage conversion. All metrics from the official evaluator were finite.

| Detector | Output grid | Maximum difference vs. reference code | Controlled mean absolute difference vs. stored experiment prediction |
|---|---:|---:|---:|
| ZoomNeXt-B2 | 384² | 0 | 0.00000787 |
| ZoomNeXt-B4 | 384² | 0 | 0.00000707 |
| SINet-V2 | 352² | 0 | 0.00002435 |
| BGNet | 416² | 0 | 0.00001355 |
| BiRefNet-V2-COD | 1024² | 0 | 0.00006182 |

The BiRefNet stored prediction had a maximum absolute per-pixel discrepancy of 0.04541 on this image. Exact agreement above applies to the matched-runtime smoke test. 

## Environment and limits

The reference runtime used PyTorch 2.8, timm 1.0.30 and a local TorchVision import compatibility workaround. The BiRefNet inference check deferred optional Kornia import errors until use. The release requirements specify the normal dependencies. A fresh environment installation, full training rerun, and full benchmark replay are pending verification.

The supplied manifests resolved to all 3,232 training, 808 development and 6,473 raw test image/mask pairs in the existing dataset. The fixed seven-image overlap exclusion determines the 6,466-image evaluation set.
