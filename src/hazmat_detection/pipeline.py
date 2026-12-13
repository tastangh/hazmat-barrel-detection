"""Combined HAZMAT placard + industrial barrel detection pipeline and annotator."""

from __future__ import annotations

import cv2
import numpy as np

from hazmat_detection.barrel_detector import BarrelDetector
from hazmat_detection.config import BarrelDetectorConfig, HazmatDetectorConfig
from hazmat_detection.hazmat_detector import HazmatDetector
from hazmat_detection.nms import Detection


class HazmatBarrelPipeline:
    """Runs HSV barrel detection and SIFT+RANSAC HAZMAT placard matching on a BGR frame."""

    def __init__(
        self,
        hazmat_config: HazmatDetectorConfig | None = None,
        barrel_config: BarrelDetectorConfig | None = None,
    ) -> None:
        self.hazmat_detector = HazmatDetector(hazmat_config)
        self.barrel_detector = BarrelDetector(barrel_config)

    def process_frame(self, frame_bgr: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        return self.barrel_detector.detect(frame_bgr), self.hazmat_detector.detect(frame_bgr)

    @staticmethod
    def annotate(
        frame_bgr: np.ndarray, barrels: list[Detection], hazmats: list[Detection]
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        for det in barrels:
            x, y, w, h = det.bbox
            color = (0, 0, 230) if "Red" in det.label else (230, 120, 0)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 3)
            cv2.putText(canvas, det.label, (x, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        for det in hazmats:
            x, y, w, h = det.bbox
            cv2.rectangle(canvas, (x, y), (x + w, y + h), (0, 200, 0), 3)
            cv2.putText(
                canvas,
                f"{det.label} ({int(det.score)} inliers)",
                (x, max(y - 8, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 180, 0),
                2,
            )
        return canvas
