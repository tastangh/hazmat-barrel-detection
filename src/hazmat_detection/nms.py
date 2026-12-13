"""IoU computation and score-descending Non-Maximum Suppression."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """Unified detection record with label, (x, y, w, h) bbox, and score."""

    label: str
    bbox: tuple[int, int, int, int]
    score: float


def calculate_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[0] + box_a[2], box_b[0] + box_b[2])
    y2 = min(box_a[1] + box_a[3], box_b[1] + box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    denom = float(area_a + area_b - inter)
    return inter / denom if denom > 0.0 else 0.0


def non_max_suppression(detections: list[Detection], iou_threshold: float = 0.25) -> list[Detection]:
    """Greedy NMS preserving highest-confidence detections first."""
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    for cand in ordered:
        if all(calculate_iou(cand.bbox, prev.bbox) <= iou_threshold for prev in kept):
            kept.append(cand)
    return kept
