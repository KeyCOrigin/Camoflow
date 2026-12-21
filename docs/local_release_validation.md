# Local release validation

The local release package was checked without modifying the historical project tree or uploading anything.

## Model and checkpoint checks

Each of the five ZIP archives passed ZIP integrity validation and its SHA256 entry in `weights/SHA256SUMS.txt`. The archive checkpoint loaded strictly, and each frozen detector checkpoint loaded strictly. For one CHAMELEON sample per detector, the published wrapper returned the expected probability and feature shapes. The backbone remained frozen.

| Detector | P0 shape | Feature shape | Baseline max absolute difference | FlowHead max absolute difference | Controlled output max absolute difference |
| --- | --- | --- | ---: | ---: | ---: |
| ZoomNeXt-PVTv2-B2 | 1 x 1 x 384 x 384 | 1 x 64 x 96 x 96 | 0 | 0 | 0 |
| ZoomNeXt-PVTv2-B4 | 1 x 1 x 384 x 384 | 1 x 64 x 96 x 96 | 0 | 0 | 0 |
| BGNet | 1 x 1 x 416 x 416 | 1 x 64 x 104 x 104 | 0 | 0 | 0 |
| SINet-V2 | 1 x 1 x 352 x 352 | 1 x 32 x 44 x 44 | 0 | 0 | 0 |
| CamoDiffusion | 1 x 1 x 384 x 384 | 1 x 32 x 96 x 96 | 0 | 0 | 0 |

For CamoDiffusion, repeating the same image with the stable sample seed produced zero maximum absolute difference for both P0 and the selected decoder feature. All per-detector details are in `validation/`.

## Training and evaluation entry points

- `pytest -q tests` passed all three tests.
- The cache builder completed a one-sample fixed-manifest cache smoke test for each detector with finite outputs and expected shapes.
- The trainer completed one finite CamoFlow update on a one-sample cache for each detector. The printed initialization hashes matched the corresponding experiment records: `82e62fc0...` for B2, B4, and BGNet, `5719d3e9...` for SINet-V2, and `ac13fac6...` for CamoDiffusion.
- The actual inference CLI wrote Frozen, Full, and Controlled FP32 NPY predictions for a B2 sample using its ZIP directly.
- The release evaluator reproduced the historical PySODMetrics values exactly for one saved CamoDiffusion prediction. The absolute differences were zero for Weighted F, S-measure, Mean E, and MAE.
- Python compilation and the command-line help entry points passed.

These checks verify loading and small-path execution. They are not a new full training run and do not replace the original experiment reports.

## Scope and release conditions

The five archives contain CamoFlow refiners, detector configs, and loading notes. They do not contain detector base checkpoints or datasets. FPNet remains unavailable because its COD checkpoint did not pass loading validation and there is no trained FPNet CamoFlow checkpoint.

The CamoDiffusion upstream checkout had no project-level license, BGNet's README states research and education use only, and the provenance for the B4 base checkpoint was not recorded. Those conditions are documented in `third_party_and_release_notes.md` and `weights/README.md`. Resolve upstream redistribution terms before making the source bundle public.

No commit, Git push, or GitHub Release was created.
