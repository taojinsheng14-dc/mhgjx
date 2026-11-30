"""Offline prototype of the commercial module's verified file-to-match path."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def load(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def measure(image, template, roi, runs, threshold):
    x, y, right, bottom = roi
    h, w = template.shape[:2]
    if not (0 <= x < right <= image.shape[1] and 0 <= y < bottom <= image.shape[0]):
        raise ValueError("ROI outside image")
    if right-x < w or bottom-y < h:
        raise ValueError("ROI smaller than template")
    crop = image[y:bottom, x:right]
    samples = []
    for i in range(runs + 1):
        start = time.perf_counter()
        scores = cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if i:
            samples.append((time.perf_counter()-start)*1000)
    return dict(roi=roi, median_ms=round(float(np.median(samples)), 2),
                p95_ms=round(float(np.percentile(samples, 95)), 2),
                score=round(score, 5), above_threshold=score >= threshold,
                box=[x+dx, y+dy, x+dx+w, y+dy+h])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("template", type=Path)
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=.86)
    args = parser.parse_args()
    if not 1 <= args.runs <= 100 or not 0 <= args.threshold <= 1:
        parser.error("Expected runs in 1..100 and threshold in 0..1")
    start = time.perf_counter()
    image, template = load(args.image), load(args.template)
    decode_ms = round((time.perf_counter()-start)*1000, 2)
    full = (0, 0, image.shape[1], image.shape[0])
    report = dict(decode_ms=decode_ms, full=measure(image, template, full, args.runs, args.threshold))
    if args.roi:
        report["roi"] = measure(image, template, args.roi, args.runs, args.threshold)
        report["same_candidate"] = report["roi"]["box"] == report["full"]["box"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
