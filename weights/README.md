# Model weights

Download the detector checkpoint from the upstream source and place it in this directory. Extract the matching CamoFlow ZIP from the repository Release here. Verify the ZIP hashes from this directory with `sha256sum -c SHA256SUMS.txt` after placing the ZIPs here.

| Detector | Expected detector filename | Upstream download |
|---|---|---|
| zoomnext_b2 | `pvtv2-b2-zoomnext.pth` | [Download](https://drive.google.com/drive/folders/1Hp3GIqossOrJYs3bRzJICujMKbZy4WxO) |
| zoomnext_b4 | `pvtv2-b4-zoomnext.pth` | [Download](https://drive.google.com/drive/folders/1Hp3GIqossOrJYs3bRzJICujMKbZy4WxO) |
| sinet_v2 | `SINet_V2_Net_epoch_best.pth` | [Download](https://drive.google.com/file/d/1D3RKQ8Nzd0ArV_c47StVKEuaoYTwnclR/view) |
| bgnet | `BGNet.pth` | [Download](https://drive.google.com/file/d/1RQFRgQNtXYfKW4bm5veU4_4ikgPiuEwl/view) |
| birefnet_v2_cod | `BiRefNet-V2-COD-epoch_12.pth` | [Download](https://huggingface.co/ZhengPeng7/BiRefNet-V2-COD) |

The [weights manifest](weights_manifest.json) contains file sizes, hashes, source checkpoints and experiment provenance. The four non-BiRefNet detectors have CamoFlow, Direct and Dice-only heads. BiRefNet-V2-COD has Direct and CamoFlow heads for seeds 42, 123 and 2026. The main BiRefNet result uses `camoflow_seed2026.pth`.

## Refinement archives

Download the matching archive from [Releases](https://github.com/KeyCOrigin/Camoflow/releases). From the repository root, run `python scripts/verify_weights.py --detector zoomnext_b2` before extraction, replacing the detector ID as needed. Omit the flag to verify all five archives.

- `zoomnext_b2` → `ZoomNeXt-B2-CamoFlow.zip`
- `zoomnext_b4` → `ZoomNeXt-B4-CamoFlow.zip`
- `sinet_v2` → `SINet-V2-CamoFlow.zip`
- `bgnet` → `BGNet-CamoFlow.zip`
- `birefnet_v2_cod` → `BiRefNet-V2-COD-CamoFlow.zip`
