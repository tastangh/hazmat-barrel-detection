"""Configuration dataclasses for HAZMAT placard and barrel detection."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class HazmatDetectorConfig:
    """SIFT + FLANN + RANSAC homography matching thresholds."""

    template_dir: Path = Path("data/hazmats")
    knn_ratio: float = 0.65
    min_good_matches: int = 12
    min_ransac_inliers: int = 10
    min_box_size: int = 32
    min_aspect_ratio: float = 0.65
    max_aspect_ratio: float = 1.5
    nms_threshold: float = 0.25
    dark_frame_threshold: float = 50.0


@dataclass(frozen=True)
class BarrelDetectorConfig:
    """HSV color segmentation and contour geometry bounds for barrels."""

    min_area: int = 800
    min_aspect_ratio: float = 0.3
    max_aspect_ratio: float = 0.9
