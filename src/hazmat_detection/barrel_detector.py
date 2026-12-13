"""HSV color-thresholding and morphological contour detector for red/blue barrels."""

from __future__ import annotations

import cv2
import numpy as np

from hazmat_detection.config import BarrelDetectorConfig
from hazmat_detection.nms import Detection


class BarrelDetector:
    """Detects red and blue cylindrical industrial barrels in BGR images."""

    def __init__(self, config: BarrelDetectorConfig | None = None) -> None:
        self.config = config or BarrelDetectorConfig()

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        red_mask = cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 130, 80]), np.array([10, 255, 255])),
            cv2.inRange(hsv, np.array([170, 130, 80]), np.array([179, 255, 255])),
        )
        blue_mask = cv2.inRange(hsv, np.array([98, 150, 60]), np.array([130, 255, 255]))

        kernel = np.ones((5, 5), np.uint8)
        detections: list[Detection] = []
        for mask, label in ((red_mask, "Red Barrel"), (blue_mask, "Blue Barrel")):
            cleaned = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel), cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = float(cv2.contourArea(cnt))
                if area < self.config.min_area:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                if h <= 0:
                    continue
                ar = w / float(h)
                if self.config.min_aspect_ratio <= ar <= self.config.max_aspect_ratio:
                    detections.append(Detection(label=label, bbox=(x, y, w, h), score=area))
        return detections
