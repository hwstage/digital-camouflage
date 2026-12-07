# Third-party notices

This document records sources. It does not replace upstream licenses or grant a
new license to datasets, weights, assets, or the team's original code.

| Component | Source and handling |
| --- | --- |
| TC-EGA / Adversarial_Texture | [Repository](https://github.com/WhoTHU/Adversarial_Texture), commit `87553e84d21a1ce707d2cd89ffb2a8db32753757`. The MIT license, provenance, and compatibility patch are retained under `src/camouflage/_vendor/tcega/`. Training labels and weights are downloaded separately. |
| YOLOv5 | [Repository](https://github.com/ultralytics/yolov5), commit `915bbf294bb74c859f0b41f1c23bc395014ea679`. Downloaded source retains that revision's license. |
| Ultralytics / YOLO11 | [Repository](https://github.com/ultralytics/ultralytics). Installed as a dependency; refer to its AGPL-3.0 or commercial licensing terms. |
| Penn-Fudan | [Dataset](https://www.cis.upenn.edu/~jshi/ped_html/). Images and masks are not bundled. |
| INRIA Person | Original archive: `ftp://ftp.inrialpes.fr/pub/lear/douze/data/INRIAPerson.tar`. Original split lists and annotations are preserved when installed. |
| OPEDD | [Publisher](https://www.dfki.uni-kl.de/~neigel/offsed.html). Images and annotations are not redistributed. |
| MobimaWoodlands | [DOI: 10.35097/1749](https://doi.org/10.35097/1749), Lukas Michiels, Emilio Rivera Cedeño, Manuel Westermann, Marcus Geimer. The preparation manifest records the source and CC BY-SA 4.0 attribution. |
| AdvCaT assets | [Repository](https://github.com/WhoTHU/Adversarial_camou). Human/clothing UV assets and palette are separate downloads. |
| Poly Haven HDRs | [Poly Haven](https://polyhaven.com/). Input provenance and hashes are recorded by preparation scripts. |
| gsplat, IC-Light, ControlNet, diffusion models | Package versions and model revisions are recorded in the locks and `configs/advtiles-background-revisions.json`. Their licenses remain separate. |
| Clothing segmentation | Historical photo masks used [mattmdjaga/segformer_b2_clothes](https://huggingface.co/mattmdjaga/segformer_b2_clothes). Weights are not included. |

The AdvTiles code is an independent implementation with documented local choices,
not a redistribution of an official author implementation.
