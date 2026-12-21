# Released checkpoint provenance

Each ZIP contains the epoch-10 CamoFlow training artifact used in the corresponding experiment. The frozen detector checkpoint is separate and is not part of a CamoFlow archive.

| Detector | Experiment | Training group | Feature interface |
| --- | --- | --- | --- |
| ZoomNeXt-PVTv2-B2 | Exp13B | B0_linear_full | hmu_2, 64 x 96 x 96 |
| ZoomNeXt-PVTv2-B4 | Exp14 | zoomnext_b4_camoflow | hmu_2, 64 x 96 x 96 |
| BGNet | Exp14 | bgnet_camoflow | reduce1, 64 x 104 x 104 |
| SINet-V2 | Exp14 | sinet_v2_camoflow | RS3.medium_gra element 0, 32 x 44 x 44, with the trained 32-to-64 adapter and resize to 88 x 88 |
| CamoDiffusion | Exp15 | camodiffusion_camoflow | Final denoising call input to decode_head.pred, resized to 32 x 96 x 96 and passed through the trained 32-to-64 adapter |

All refiners use the same single-step inference rule. FlowHead evaluates once at t=0. Full=clip(P0+V,0,1), then Controlled=P0+0.9*(Full-P0). CamoDiffusion's original ten-step time-ensemble sampling completes before the refiner call.

The cache and training implementation records the original detector-specific preprocessing. For example, CamoDiffusion caches its official time-ensemble probability with a stable per-sample seed, while ZoomNeXt uses three image scales. The base detector source and checkpoint identities are in each experiment's original audit record, not inferred from the CamoFlow checkpoint.

