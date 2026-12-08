"""Turn a 2D cloud detection plus an aligned depth image into a 3D obstacle polygon.

No ROS imports, so this can be unit-tested with plain pytest. OpenCV is optional: it is
used to trace the depth-refined outline when available (it is on the robot).

Pipeline (all in the camera's color optical frame: +Z forward, +X right, +Y down):
  1. Rasterize the detector's normalized polygon into a pixel mask.
  2. Collect valid depth pixels inside the mask and drop outliers far from the median
     (edge pixels that see the ceiling behind the cardboard, for example).
  2b. Refine the outline: trace the region formed by the surviving pixels and use it in
     place of the color polygon, which can leak onto similarly colored background.
  3. Back-project those pixels into 3D points with the pinhole model.
  4. Fit a plane to the points (the cardboard is flat).
  5. Cast a camera ray through each polygon vertex and intersect it with that plane.
     Vertex pixels sit on the object's edge, where depth is least reliable, so the plane
     is used instead of reading depth at the vertices directly.
  If the plane fit is poor or seen edge-on, fall back to a flat polygon at the median depth.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .obstruction_geometry import (
    deproject_pixels_at_depth,
    deproject_pixels_to_plane,
    fit_plane,
    points_in_polygon_2d,
)


def depth_to_meters(depth_image: np.ndarray, encoding: str, depth_scale_m: float) -> np.ndarray:
    """Convert a raw depth image into float32 meters."""
    if encoding == "16UC1":
        if depth_scale_m is None or depth_scale_m <= 0.0:
            raise ValueError("depth_scale_m must be a positive number for 16UC1 depth")
        return depth_image.astype(np.float32) * np.float32(depth_scale_m)
    if encoding == "32FC1":
        return depth_image.astype(np.float32)
    raise ValueError(f"Unsupported depth encoding: {encoding}")


def polygon_to_pixels(polygon_norm: Sequence[Sequence[float]], width: int, height: int) -> np.ndarray:
    """Convert normalized [0, 1] polygon coordinates into pixel coordinates (N, 2).

    cloud_detector normalizes by dividing by the processed image width/height, so the
    inverse is a multiplication by the target image's width/height.
    """
    poly = np.asarray(polygon_norm, dtype=float).reshape(-1, 2)
    return np.column_stack((poly[:, 0] * width, poly[:, 1] * height))


def polygon_mask(polygon_px: np.ndarray, height: int, width: int) -> np.ndarray:
    """Boolean (height, width) mask of pixels whose (u, v) index lies inside the polygon."""
    mask = np.zeros((height, width), dtype=bool)
    poly = np.asarray(polygon_px, dtype=float).reshape(-1, 2)
    if len(poly) < 3:
        return mask
    u0 = max(0, int(math.floor(poly[:, 0].min())))
    u1 = min(width - 1, int(math.ceil(poly[:, 0].max())))
    v0 = max(0, int(math.floor(poly[:, 1].min())))
    v1 = min(height - 1, int(math.ceil(poly[:, 1].max())))
    if u0 > u1 or v0 > v1:
        return mask
    uu, vv = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
    inside = points_in_polygon_2d(np.column_stack((uu.ravel(), vv.ravel())), poly)
    mask[v0:v1 + 1, u0:u1 + 1] = inside.reshape(uu.shape)
    return mask


@dataclass(eq=False)
class ObstacleEstimate:
    """3D estimate of one detected cardboard cloud, in the camera optical frame."""

    points: np.ndarray            # (M, 3) filtered depth points on the object
    center: np.ndarray            # median of points
    lower: np.ndarray             # 5th percentile per axis
    upper: np.ndarray             # 95th percentile per axis
    median_depth_m: float
    plane_point: np.ndarray       # a point on the fitted plane
    plane_normal: np.ndarray      # unit normal, pointing back toward the camera
    plane_rms_m: float            # RMS distance of points from the plane (flatness check)
    plane_fallback: bool          # True if the fit was rejected and a flat Z = median was used
    vertices: np.ndarray          # (N, 3) polygon vertices on the plane
    polygon_px: np.ndarray        # (N, 2) polygon in depth-image pixels
    polygon_from_depth: bool = False  # True if polygon_px was traced from depth-filtered pixels

    def to_dict(self) -> dict:
        """JSON-friendly summary (without the raw point cloud)."""
        def r(a) -> list:
            return [round(float(x), 5) for x in np.asarray(a).ravel()]

        return {
            "center_xyz_m": r(self.center),
            "min_xyz_m": r(self.lower),
            "max_xyz_m": r(self.upper),
            "size_xyz_m": r(self.upper - self.lower),
            "median_depth_m": round(float(self.median_depth_m), 5),
            "valid_pixels": int(len(self.points)),
            "plane_point_xyz_m": r(self.plane_point),
            "plane_normal": r(self.plane_normal),
            "plane_rms_m": (round(float(self.plane_rms_m), 5)
                            if math.isfinite(self.plane_rms_m) else None),
            "plane_fallback": bool(self.plane_fallback),
            "vertices_xyz_m": [r(v) for v in self.vertices],
            "polygon_px": [[round(float(x), 2), round(float(y), 2)] for x, y in self.polygon_px],
            "polygon_source": "depth" if self.polygon_from_depth else "color",
        }


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Convex hull of 2D points (Andrew's monotone chain), counter-clockwise, no repeat."""
    pts = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def outline_from_depth_pixels(
    u: np.ndarray,
    v: np.ndarray,
    height: int,
    width: int,
    close_px: int = 5,
    epsilon_px: float = 2.0,
    use_opencv: bool = True,
):
    """Trace the outline of the pixels that passed the depth filter.

    The detector's color polygon can leak onto dark background; the depth-filtered pixels
    cannot, because background at a different distance was removed. This rebuilds the
    polygon from those pixels:
      1. Rasterize the kept (u, v) pixels into a mask.
      2. Morphological close (close_px) to fill small holes where depth was invalid.
      3. Keep the largest connected region (drops stray specks at a similar depth).
      4. Trace its outer contour and simplify it to within epsilon_px pixels.

    Returns (polygon_px (N, 2), keep (len(u),) bool: which input pixels are in that region),
    or None if no usable outline was found. Without OpenCV, falls back to the convex hull of
    all pixels (loses concave notches, keeps every pixel).
    """
    if len(u) < 3:
        return None
    cv2 = None
    if use_opencv:
        try:
            import cv2  # noqa: F811  (optional dependency, present on the robot)
        except ImportError:
            cv2 = None
    if cv2 is None:
        hull = convex_hull_2d(np.column_stack((u, v)))
        if len(hull) < 3:
            return None
        return hull, np.ones(len(u), dtype=bool)

    mask = np.zeros((height, width), dtype=np.uint8)
    mask[v, u] = 255
    k = max(1, int(close_px))
    if k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n_labels < 2:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    region = (labels == best).astype(np.uint8) * 255

    contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    poly = cv2.approxPolyDP(contour, float(epsilon_px), True).reshape(-1, 2).astype(float)
    if len(poly) < 3:
        return None
    return poly, labels[v, u] == best


def estimate_obstacle_3d(
    depth_image: np.ndarray,
    encoding: str,
    polygon_norm: Sequence[Sequence[float]],
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale_m: float = 0.001,
    min_valid_pixels: int = 20,
    min_depth_m: float = 0.05,
    max_depth_m: float = 10.0,
    outlier_tol_m: float = 0.08,
    outlier_tol_frac: float = 0.08,
    max_plane_fit_points: int = 5000,
    max_plane_rms_m: float = 0.05,
    refine_with_depth: bool = True,
    refine_close_px: int = 5,
    refine_epsilon_px: float = 2.0,
    use_opencv: bool = True,
) -> Optional[ObstacleEstimate]:
    """Estimate the detected cloud as a 3D polygon. Returns None if depth is insufficient.

    polygon_norm: the detector's polygon, normalized to [0, 1] image coordinates. It decides
        where to look for depth.
    fx, fy, cx, cy: intrinsics of the *aligned* depth image (same as the color camera).
    Outliers are pixels farther than max(outlier_tol_m, outlier_tol_frac * median) from the
    median depth.
    refine_with_depth: replace the color polygon with the outline of the depth-filtered
        pixels (see outline_from_depth_pixels). Falls back to the color polygon if that fails.
    """
    if len(polygon_norm) < 3:
        return None
    height, width = depth_image.shape[:2]
    poly_px = polygon_to_pixels(polygon_norm, width, height)

    depth_m = depth_to_meters(depth_image, encoding, depth_scale_m)
    valid = (
        polygon_mask(poly_px, height, width)
        & np.isfinite(depth_m)
        & (depth_m > min_depth_m)
        & (depth_m < max_depth_m)
    )
    v, u = np.nonzero(valid)
    z = depth_m[v, u].astype(float)
    if len(z) < min_valid_pixels:
        return None

    median_z = float(np.median(z))
    keep = np.abs(z - median_z) <= max(outlier_tol_m, outlier_tol_frac * median_z)
    u, v, z = u[keep], v[keep], z[keep]
    if len(z) < min_valid_pixels:
        return None

    refined = False
    if refine_with_depth:
        outline = outline_from_depth_pixels(
            u, v, height, width, close_px=refine_close_px, epsilon_px=refine_epsilon_px,
            use_opencv=use_opencv,
        )
        if outline is not None and np.count_nonzero(outline[1]) >= min_valid_pixels:
            poly_px, in_region = outline
            u, v, z = u[in_region], v[in_region], z[in_region]
            refined = True

    points = np.column_stack(((u - cx) * z / fx, (v - cy) * z / fy, z))
    median_z = float(np.median(z))

    # Fit a plane on an evenly spaced subset (SVD cost grows with the point count).
    if len(points) > max_plane_fit_points:
        idx = np.linspace(0, len(points) - 1, max_plane_fit_points).astype(int)
        fit_pts = points[idx]
    else:
        fit_pts = points

    vertices = None
    plane_point = plane_normal = None
    plane_rms = math.inf
    try:
        plane_point, plane_normal, plane_rms = fit_plane(fit_pts)
    except ValueError:
        pass
    if plane_normal is not None and plane_rms <= max_plane_rms_m:
        # Generous bound: only rejects planes seen nearly edge-on (vertices flung far away).
        # Kept separate from the max_depth_m pixel gate, which may be set tight.
        vertices = deproject_pixels_to_plane(
            poly_px, fx, fy, cx, cy, plane_point, plane_normal,
            max_range_m=2.0 * median_z + 1.0,
        )

    fallback = vertices is None
    if fallback:
        plane_point = np.array([0.0, 0.0, median_z])
        plane_normal = np.array([0.0, 0.0, -1.0])
        vertices = deproject_pixels_at_depth(poly_px, fx, fy, cx, cy, median_z)

    return ObstacleEstimate(
        points=points,
        center=np.median(points, axis=0),
        lower=np.percentile(points, 5, axis=0),
        upper=np.percentile(points, 95, axis=0),
        median_depth_m=median_z,
        plane_point=np.asarray(plane_point, dtype=float),
        plane_normal=np.asarray(plane_normal, dtype=float),
        plane_rms_m=float(plane_rms),
        plane_fallback=fallback,
        vertices=vertices,
        polygon_px=poly_px,
        polygon_from_depth=refined,
    )
