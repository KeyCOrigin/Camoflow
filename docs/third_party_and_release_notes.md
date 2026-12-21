# Third-party and local-release notes

This local source bundle includes upstream model code for detector integration. Original notices are retained next to the relevant code.

| Component | Upstream source | Source license or notice | Release note |
| --- | --- | --- | --- |
| ZoomNeXt | https://github.com/lartpang/ZoomNeXt | MIT license copied in models/ZoomNeXt/LICENSE | Base detector weights are not included. |
| SINet-V2 | https://github.com/GewelsJI/SINet-V2 | Apache-2.0 license copied in models/SINet-V2/LICENSE | Base detector weights are not included. |
| BGNet | https://github.com/thograce/BGNet | Apache-2.0 license file is preserved. Its README states research/education use only and asks commercial users to obtain permission. | Do not redistribute a BGNet base checkpoint. Resolve the README restriction before commercial use. |
| CamoDiffusion | https://github.com/Rapisurazurite/CamoDiffusion | No project-level license was present in the inspected upstream checkout. The vendored diffusion dependency retains its MIT notice. | Obtain permission or a license decision before redistributing the CamoDiffusion source publicly. Its base detector checkpoint is not included. |

The B4 base checkpoint was supplied locally and its provenance was not recorded with the experiment. It is excluded from the archives. The source code for the FlowHead and adapters is the CamoFlow implementation in this project.

This is a prepared local directory. No GitHub push or release upload has been performed.

