# CamoFlow weights

The five archives are stored in archives/. They contain an epoch-10 CamoFlow refiner checkpoint, the detector-interface JSON, and model loading notes. They do not include frozen detector checkpoints, training caches, or datasets.

Verify the archives with:

~~~bash
cd weights && sha256sum -c SHA256SUMS.txt
~~~

The model architecture, feature location, input size, adapter, inference time, Controlled update coefficient, experiment group, and checkpoint SHA256 are listed in weights/weights_manifest.json.

FPNet is not packaged. The uploaded FPNet COD checkpoint was incomplete and failed strict loading, and no FPNet CamoFlow head was trained.

Third-party detector weights must be obtained from the upstream sources listed in the manifest. Check each upstream model's license and terms before use or redistribution. In particular, the B4 checkpoint's exact provenance was absent from the training record, BGNet's README limits source use to research and education, and the CamoDiffusion upstream source did not include a project-level license.

