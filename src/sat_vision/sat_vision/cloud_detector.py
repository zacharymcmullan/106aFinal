"""Pure-Python cloud (colored cardboard cutout) detector.

No ROS imports, so it can be unit-tested with plain pytest.

Input frames are RGB (HxWx3, uint8). All outputs are normalized to [0, 1]
image coordinates, so results do not depend on camera resolution.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class DetectorParams:
    # OpenCV HSV ranges: H 0-179, S 0-255, V 0-255. Default is saturated blue.
    # If h_min > h_max the hue range wraps around 0 (useful for red).
    '''
    h_min: int = 100
    h_max: int = 130
    s_min: int = 100
    s_max: int = 255
    v_min: int = 60
    v_max: int = 255
    '''
    # For detecting black paper
    h_min: int = 0
    h_max: int = 179
    s_min: int = 0
    s_max: int = 255
    v_min: int = 0
    v_max: int = 90
    # Smallest blob (fraction of the processed frame) that counts as a cloud.
    min_area_frac: float = 0.01
    # Frames wider than this are downscaled before processing.
    process_width: int = 320
    blur_ksize: int = 5
    morph_ksize: int = 5
    poly_epsilon_frac: float = 0.02
    max_candidates: int = 5


@dataclass
class Detection:
    detected: bool = False
    cx: float = 0.0
    cy: float = 0.0
    area_frac: float = 0.0
    bbox: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)  # x, y, w, h
    polygon: List[Tuple[float, float]] = field(default_factory=list)
    candidates: List[List[Tuple[float, float]]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "detected": bool(self.detected),
            "cx": round(self.cx, 4),
            "cy": round(self.cy, 4),
            "area_frac": round(self.area_frac, 5),
            "bbox": [round(v, 4) for v in self.bbox],
            "polygon": [[round(x, 4), round(y, 4)] for x, y in self.polygon],
            "candidates": [
                [[round(x, 4), round(y, 4)] for x, y in poly]
                for poly in self.candidates
            ],
        }


def _odd(k: int) -> int:
    k = max(1, int(k))
    return k if k % 2 == 1 else k + 1


def _downscale(rgb: np.ndarray, target_width: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if target_width <= 0 or w <= target_width:
        return rgb
    scale = target_width / float(w)
    return cv2.resize(rgb, (target_width, max(1, int(round(h * scale)))),
                      interpolation=cv2.INTER_AREA)


def hsv_mask(rgb: np.ndarray, p: DetectorParams) -> np.ndarray:
    """Binary mask (0/255) of pixels inside the HSV range. Input is RGB."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s_lo, s_hi = int(p.s_min), int(p.s_max)
    v_lo, v_hi = int(p.v_min), int(p.v_max)

    def rng(h_lo: int, h_hi: int) -> np.ndarray:
        return cv2.inRange(
            hsv,
            np.array([h_lo, s_lo, v_lo], dtype=np.uint8),
            np.array([h_hi, s_hi, v_hi], dtype=np.uint8),
        )

    if p.h_min <= p.h_max:
        return rng(int(p.h_min), int(p.h_max))
    return cv2.bitwise_or(rng(int(p.h_min), 179), rng(0, int(p.h_max)))


def _clean(mask: np.ndarray, p: DetectorParams) -> np.ndarray:
    k = _odd(p.morph_ksize)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def detect(rgb: np.ndarray,
           params: Optional[DetectorParams] = None) -> Tuple[Detection, np.ndarray]:
    """Find the largest in-range blob. Returns (Detection, cleaned mask).

    The mask is at the processed (possibly downscaled) resolution.
    """
    p = params or DetectorParams()
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("expected an HxWx3 RGB image")

    small = _downscale(rgb, p.process_width)
    k = _odd(p.blur_ksize)
    if k > 1:
        small = cv2.GaussianBlur(small, (k, k), 0)

    mask = _clean(hsv_mask(small, p), p)
    h, w = mask.shape[:2]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return Detection(), mask

    frame_area = float(w * h)
    sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)
    largest_area_frac = cv2.contourArea(sorted_contours[0]) / frame_area
    if largest_area_frac < p.min_area_frac:
        return Detection(area_frac=largest_area_frac), mask

    qualifying = [
        cnt for cnt in sorted_contours
        if (cv2.contourArea(cnt) / frame_area) >= p.min_area_frac
    ][:max(1, int(p.max_candidates))]

    candidates: List[List[Tuple[float, float]]] = []
    for cnt in qualifying:
        eps = p.poly_epsilon_frac * cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        candidates.append([(float(px) / w, float(py) / h) for px, py in approx])

    c = qualifying[0]
    m = cv2.moments(c)
    x, y, bw, bh = cv2.boundingRect(c)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
    else:
        cx, cy = x + bw / 2.0, y + bh / 2.0

    det = Detection(
        detected=True,
        cx=cx / w,
        cy=cy / h,
        area_frac=largest_area_frac,
        bbox=(x / w, y / h, bw / w, bh / h),
        polygon=candidates[0],
        candidates=candidates,
    )
    return det, mask


def draw_debug(rgb: np.ndarray, det: Detection) -> np.ndarray:
    """Return a copy of the RGB frame with the detection drawn on it."""
    out = np.ascontiguousarray(rgb.copy())
    h, w = out.shape[:2]
    thick = max(2, w // 300)
    if det.detected:
        for alt in det.candidates[1:]:
            alt_pts = np.array([[x * w, y * h] for x, y in alt], dtype=np.int32)
            if len(alt_pts) >= 2:
                cv2.polylines(out, [alt_pts], True, (255, 255, 0), max(1, thick // 2))
        pts = np.array([[x * w, y * h] for x, y in det.polygon], dtype=np.int32)
        if len(pts) >= 2:
            cv2.polylines(out, [pts], True, (0, 255, 0), thick)
        cv2.circle(out, (int(det.cx * w), int(det.cy * h)), thick * 3,
                   (255, 0, 0), -1)
        label = "CLOUD  area=%.1f%%" % (det.area_frac * 100.0)
    else:
        label = "no cloud"
    cv2.putText(out, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.6, w / 1000.0), (255, 255, 0), thick)
    return out
