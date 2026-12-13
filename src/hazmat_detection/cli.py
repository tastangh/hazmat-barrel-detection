"""CLI for benchmarking SIFT HAZMAT templates and running barrel + placard detection."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from hazmat_detection.config import HazmatDetectorConfig
from hazmat_detection.pipeline import HazmatBarrelPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hazmat-detect",
        description="SIFT+FLANN+RANSAC HAZMAT placard and HSV barrel detection CLI.",
    )
    parser.add_argument("--templates", type=Path, default=Path("data/hazmats"))
    parser.add_argument("--image", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pipe = HazmatBarrelPipeline(HazmatDetectorConfig(template_dir=args.templates))
    if args.image is not None:
        img = cv2.imread(str(args.image))
        barrels, hazmats = pipe.process_frame(img)
        print(f"Image {args.image}: barrels={[b.label for b in barrels]}, hazmats={[(h.label, int(h.score)) for h in hazmats]}")
        return 0

    matched = 0
    for tmpl in pipe.hazmat_detector.templates:
        # Place each real template on a neutral canvas and verify SIFT+RANSAC recognition
        raw_path = args.templates / (tmpl.label.lower().replace(" ", "-") + ".png")
        img = cv2.imread(str(raw_path))
        canvas = np.full((520, 520, 3), 235, dtype=np.uint8)
        resized = cv2.resize(img, (220, 220))
        canvas[150:370, 150:370] = resized
        _, dets = pipe.process_frame(canvas)
        hit = any(d.label == tmpl.label for d in dets)
        matched += int(hit)
        top_inliers = int(dets[0].score) if dets else 0
        print(f"{tmpl.label:<28} kp={len(tmpl.keypoints):>4} hit={str(hit):<5} inliers={top_inliers}")
    print(f"Template self-recognition: {matched}/{len(pipe.hazmat_detector.templates)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
