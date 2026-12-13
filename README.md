# HAZMAT Placard & Barrel Detection

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![OpenCV](https://img.shields.io/badge/CV-SIFT%20%2B%20FLANN%20%2B%20HSV-005A9C)
![CI](https://github.com/tastangh/hazmat-barrel-detection/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-Unlicensed-lightgrey)

Classical computer-vision pipeline for detecting industrial red/blue barrels and 15 DOT HAZMAT warning placards (`data/hazmats/*.png`) without deep-learning weights. Combines HSV morphological contour segmentation (`BarrelDetector`) with SIFT feature extraction, FLANN KD-Tree kNN matching (Lowe's ratio test `0.65`), RANSAC homography verification, low-light CLAHE enhancement, and score-descending IoU Non-Maximum Suppression.

## Visual Proof

### Live Barrel + DOT Placard Detection Output
![Hazmat Barrel Detection Demo](docs/assets/hazmat-barrel-detection-demo.png)

### SIFT Keypoints & RANSAC Homography Inliers Across All 15 DOT Placards
![SIFT Template Benchmark](docs/assets/sift-template-keypoints.png)

## System Architecture

```mermaid
flowchart LR
    A["Input BGR Frame"] --> B1["BarrelDetector<br/>HSV Red/Blue + Morphology"]
    A --> B2["HazmatDetector<br/>CLAHE + SIFT + FLANN KD-Tree"]
    B2 --> C["RANSAC Homography<br/>Aspect Ratio & Inlier Gate"]
    C --> D["Score-Descending IoU NMS<br/>iou_threshold=0.25"]
    B1 --> E["HazmatBarrelPipeline<br/>Annotated Frame & CLI"]
    D --> E
```

## Repository Structure

```text
.
├── .github/workflows/ci.yml
├── data/hazmats/                        # 15 reference DOT HAZMAT placard PNGs
├── docs/assets/
│   ├── hazmat-barrel-detection-demo.png
│   └── sift-template-keypoints.png
├── src/hazmat_detection/
│   ├── __init__.py
│   ├── barrel_detector.py
│   ├── cli.py
│   ├── config.py
│   ├── hazmat_detector.py
│   ├── nms.py
│   └── pipeline.py
├── tests/
│   └── test_detectors.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -e .
pytest -v

# Benchmark all 15 DOT HAZMAT templates
PYTHONPATH=src python3 -m hazmat_detection.cli --templates data/hazmats

# Run detection on a single image
PYTHONPATH=src python3 -m hazmat_detection.cli --image docs/assets/hazmat-barrel-detection-demo.png
```

## Verified Results & Benchmarks

Executed on all `15` DOT HAZMAT templates in `data/hazmats/` (`220x220` placard embedded on a `520x520` scene, `knn_ratio=0.65`, `min_ransac_inliers=10`):

| Metric | Measured Result |
| :--- | :---: |
| DOT Placard Templates Loaded | `15 / 15` |
| Self-Recognition Rate (`SIFT + FLANN + RANSAC`) | **100.0% (`15 / 15`)** |
| Median RANSAC Inliers per Matched Placard | `125` (`min=65`, `max=180`) |
| Composite Barrel Demo (`Flammable Gas` + `Radioactive`) | Both barrels + both placards (`117` & `81` inliers) |

## Limitations

- **HSV Sensitivity Under Shifting Illumination:** Fixed HSV bounds for red/blue barrels can degrade under heavy glare, tinted indoor lighting, or non-standard barrel colors.
- **Cross-Placard Diamond Similarity:** Shared diamond borders and typography across DOT placards can occasionally yield low-inlier secondary matches (`10–15` inliers); raising `min_ransac_inliers` (e.g., to `20`) tightens precision in cluttered scenes.

## License

No `LICENSE` file is currently present in this repository. All rights remain with the author unless an open-source license is added.
