"""Unit and integration tests for hazmat_detection."""

from pathlib import Path

import cv2
import numpy as np

from hazmat_detection.cli import main as cli_main
from hazmat_detection.config import HazmatDetectorConfig
from hazmat_detection.nms import Detection, calculate_iou, non_max_suppression
from hazmat_detection.pipeline import HazmatBarrelPipeline


def test_nms_preserves_highest_score_detection() -> None:
    d_low = Detection("A", (10, 10, 50, 50), 12.0)
    d_high = Detection("B", (12, 12, 50, 50), 45.0)
    d_far = Detection("C", (200, 200, 50, 50), 20.0)
    kept = non_max_suppression([d_low, d_high, d_far], iou_threshold=0.25)
    assert [d.label for d in kept] == ["B", "C"]
    assert calculate_iou(d_low.bbox, d_high.bbox) > 0.7


def test_barrel_and_placard_pipeline_live_detection() -> None:
    scene = np.full((480, 720, 3), 235, dtype=np.uint8)
    # Draw Red barrel (left) and Blue barrel (right)
    cv2.rectangle(scene, (70, 80), (270, 420), (30, 30, 220), -1)
    cv2.rectangle(scene, (440, 80), (640, 420), (220, 90, 20), -1)
    # Mount real DOT placards onto barrels
    p1 = cv2.resize(cv2.imread("data/hazmats/flammable-gas.png"), (150, 150))
    p2 = cv2.resize(cv2.imread("data/hazmats/radioactive.png"), (150, 150))
    scene[165:315, 95:245] = p1
    scene[165:315, 465:615] = p2

    pipe = HazmatBarrelPipeline(HazmatDetectorConfig(template_dir=Path("data/hazmats")))
    barrels, hazmats = pipe.process_frame(scene)
    assert len(pipe.hazmat_detector.templates) == 15
    assert {"Red Barrel", "Blue Barrel"} <= {b.label for b in barrels}
    assert {"Flammable Gas", "Radioactive"} <= {h.label for h in hazmats}


def test_cli_template_benchmark() -> None:
    assert cli_main([]) == 0
