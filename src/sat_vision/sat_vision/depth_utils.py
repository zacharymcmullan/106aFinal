"""Turn a 2D cloud detection plus an aligned depth image into a 3D obstacle polygon.

No ROS or OpenCV imports, so this can be unit-tested with plain pytest.

Pipeline (all in the camera's color optical frame: +Z forward, +X right, +Y down):
  1. Rasterize the detector's normalized polygon into a pixel mask.
  2. Collect valid depth pixels inside the mask and drop outliers far from the median
     (edge pixels that see the ceiling behind the cardboard, for example).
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
        }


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
) -> Optional[ObstacleEstimate]:
    """Estimate the detected cloud as a 3D polygon. Returns None if depth is insufficient.

    polygon_norm: the detector's polygon, normalized to [0, 1] image coordinates.
    fx, fy, cx, cy: intrinsics of the *aligned* depth image (same as the color camera).
    Outliers are pixels farther than max(outlier_tol_m, outlier_tol_frac * median) from the
    median depth.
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
        vertices = deproject_pixels_to_plane(
            poly_px, fx, fy, cx, cy, plane_point, plane_normal, max_range_m=max_depth_m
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
    )
