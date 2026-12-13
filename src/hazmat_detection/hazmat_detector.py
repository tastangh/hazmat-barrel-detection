"""SIFT + FLANN KD-Tree + RANSAC Homography HAZMAT placard detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from hazmat_detection.config import HazmatDetectorConfig
from hazmat_detection.nms import Detection, non_max_suppression


@dataclass
class PlacardTemplate:
    label: str
    shape: tuple[int, int]
    keypoints: tuple
    descriptors: np.ndarray


class HazmatDetector:
    """Matches 15 DOT HAZMAT placard templates against scenes using SIFT + RANSAC."""

    def __init__(self, config: HazmatDetectorConfig | None = None) -> None:
        self.config = config or HazmatDetectorConfig()
        self.sift = cv2.SIFT_create()
        self.flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=30))
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self.templates: list[PlacardTemplate] = self._load_templates(self.config.template_dir)

    def _load_templates(self, template_dir: Path) -> list[PlacardTemplate]:
        templates: list[PlacardTemplate] = []
        if not template_dir.is_dir():
            return templates
        for path in sorted(template_dir.iterdir()):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            kp, des = self.sift.detectAndCompute(img, None)
            if des is None or len(des) < 2:
                continue
            label = " ".join(part.replace("_", " ").title() for part in path.stem.split("-"))
            templates.append(PlacardTemplate(label=label, shape=img.shape, keypoints=kp, descriptors=des))
        return templates

    def _match_one(
        self, tmpl: PlacardTemplate, kp_frame: tuple, des_frame: np.ndarray
    ) -> Detection | None:
        try:
            raw_matches = self.flann.knnMatch(tmpl.descriptors, des_frame, k=2)
        except cv2.error:
            return None

        good = [m for pair in raw_matches if len(pair) == 2 for m, n in [pair] if m.distance < self.config.knn_ratio * n.distance]
        if len(good) < self.config.min_good_matches:
            return None

        src_pts = np.float32([tmpl.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp_frame[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        homography, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        if homography is None or mask is None:
            return None

        inliers = float(np.sum(mask))
        if inliers < self.config.min_ransac_inliers:
            return None

        h_t, w_t = tmpl.shape
        corners = np.float32([[0, 0], [0, h_t - 1], [w_t - 1, h_t - 1], [w_t - 1, 0]]).reshape(-1, 1, 2)
        try:
            projected = cv2.perspectiveTransform(corners, homography)
        except cv2.error:
            return None

        x, y, w, h = cv2.boundingRect(projected.astype(np.int32))
        if w < self.config.min_box_size or h < self.config.min_box_size or h == 0:
            return None
        ar = w / float(h)
        if not (self.config.min_aspect_ratio <= ar <= self.config.max_aspect_ratio):
            return None
        return Detection(label=tmpl.label, bbox=(x, y, w, h), score=inliers)

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if not self.templates:
            return []
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if float(np.mean(gray)) < self.config.dark_frame_threshold:
            gray = cv2.convertScaleAbs(self.clahe.apply(gray), alpha=1.3, beta=15)
        kp_frame, des_frame = self.sift.detectAndCompute(gray, None)
        if des_frame is None or len(des_frame) < self.config.min_good_matches:
            return []

        raw = [res for tmpl in self.templates if (res := self._match_one(tmpl, kp_frame, des_frame)) is not None]
        return non_max_suppression(raw, iou_threshold=self.config.nms_threshold)
