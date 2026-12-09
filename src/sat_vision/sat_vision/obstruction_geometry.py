"""Pure-numpy geometry for the laser-vs-cardboard obstruction check.

No ROS or OpenCV imports, so everything here can be unit-tested with plain pytest.

Conventions
-----------
* Points and vectors are float arrays of shape (3,) or (N, 3), in meters.
* A rigid transform ``T_a_b`` is a 4x4 homogeneous matrix that maps coordinates
  expressed in frame b into frame a:  ``p_a = T_a_b @ p_b``.  This matches what
  ``tf2_ros.Buffer.lookup_transform(target_frame=a, source_frame=b, ...)`` returns.
* Camera pixels follow the pinhole model of the RealSense *optical* frames:
  +Z forward (out of the lens), +X right, +Y down.

The obstacle is modelled as a flat polygon (the cardboard cloud) lying on a plane.
The laser is modelled as a ray: an origin plus a unit direction.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

_EPS = 1e-9


# ---------------------------------------------------------------------------
# Rotations and rigid transforms
# ---------------------------------------------------------------------------

def quaternion_to_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Convert a quaternion (x, y, z, w), as used by ROS, into a 3x3 rotation matrix."""
    q = np.array([x, y, z, w], dtype=float)
    n = np.linalg.norm(q)
    if n < _EPS:
        raise ValueError("zero-length quaternion")
    x, y, z, w = q / n
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ])


def matrix_to_quaternion(R: np.ndarray) -> Tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix into a quaternion (x, y, z, w) with w >= 0."""
    R = np.asarray(R, dtype=float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    if q[3] < 0.0:
        q = -q
    return float(q[0]), float(q[1]), float(q[2]), float(q[3])


def rpy_to_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Fixed-axis roll/pitch/yaw (radians) to a rotation matrix: Rz(yaw) @ Ry(pitch) @ Rx(roll).

    This is the same convention as URDF ``rpy`` and ``static_transform_publisher``.
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def make_transform(rotation: np.ndarray, translation: Sequence[float]) -> np.ndarray:
    """Build a 4x4 homogeneous transform from a 3x3 rotation and a translation."""
    T = np.eye(4)
    T[:3, :3] = np.asarray(rotation, dtype=float)
    T[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return T


def transform_from_quaternion(
    translation: Sequence[float], quaternion_xyzw: Sequence[float]
) -> np.ndarray:
    """Build a 4x4 transform from a translation and a ROS (x, y, z, w) quaternion."""
    return make_transform(quaternion_to_matrix(*quaternion_xyzw), translation)


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Apply a 4x4 rigid transform to points of shape (3,) or (N, 3)."""
    pts = np.asarray(points, dtype=float)
    return pts @ T[:3, :3].T + T[:3, 3]


def transform_vectors(T: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    """Rotate direction vectors of shape (3,) or (N, 3); translation is ignored."""
    return np.asarray(vectors, dtype=float) @ T[:3, :3].T


# ---------------------------------------------------------------------------
# Planes and camera rays
# ---------------------------------------------------------------------------

def fit_plane(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Least-squares plane through 3D points.

    Returns ``(centroid, unit_normal, rms_residual_m)``.  The normal is the direction of
    least spread (smallest singular vector), oriented to point back toward the origin of
    the points' frame, i.e. toward the camera when the points are in a camera frame.

    Raises ValueError if there are fewer than 3 points or they are (nearly) collinear.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(pts) < 3:
        raise ValueError("need at least 3 points to fit a plane")
    centroid = pts.mean(axis=0)
    _, s, vt = np.linalg.svd(pts - centroid, full_matrices=False)
    if s[1] < _EPS:
        raise ValueError("points are collinear; plane is undefined")
    normal = vt[2] / np.linalg.norm(vt[2])
    if np.dot(normal, centroid) > 0.0:
        normal = -normal
    rms = float(s[2] / math.sqrt(len(pts)))
    return centroid, normal, rms


def pixel_rays(pixels: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Camera-frame ray directions (scaled so z = 1) through pixel coordinates (N, 2)."""
    px = np.asarray(pixels, dtype=float).reshape(-1, 2)
    return np.column_stack((
        (px[:, 0] - cx) / fx,
        (px[:, 1] - cy) / fy,
        np.ones(len(px)),
    ))


def deproject_pixels_at_depth(
    pixels: np.ndarray, fx: float, fy: float, cx: float, cy: float, depth_m: float
) -> np.ndarray:
    """Pinhole back-projection of pixels onto the plane Z = depth_m (camera frame)."""
    return pixel_rays(pixels, fx, fy, cx, cy) * float(depth_m)


def deproject_pixels_to_plane(
    pixels: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    plane_point: Sequence[float],
    plane_normal: Sequence[float],
    max_range_m: float = math.inf,
) -> Optional[np.ndarray]:
    """Cast a camera ray through each pixel and intersect it with a plane.

    Returns (N, 3) camera-frame points, or None if any ray misses the plane in front of
    the camera (plane seen edge-on, or behind the camera) or lands beyond max_range_m.
    """
    rays = pixel_rays(pixels, fx, fy, cx, cy)
    n = np.asarray(plane_normal, dtype=float)
    p0 = np.asarray(plane_point, dtype=float)
    denom = rays @ n
    if np.any(np.abs(denom) < _EPS):
        return None
    scale = float(np.dot(n, p0)) / denom
    if np.any(scale <= 0.0):
        return None
    pts = rays * scale[:, None]
    if np.any(np.linalg.norm(pts, axis=1) > max_range_m):
        return None
    return pts


def ray_plane_intersect(
    origin: Sequence[float],
    direction: Sequence[float],
    plane_point: Sequence[float],
    plane_normal: Sequence[float],
) -> Optional[float]:
    """Distance along a ray (in meters, direction is normalized) to a plane.

    Returns None if the ray is parallel to the plane or the plane is behind the origin.
    """
    o = np.asarray(origin, dtype=float)
    d = np.asarray(direction, dtype=float)
    d_norm = np.linalg.norm(d)
    if d_norm < _EPS:
        raise ValueError("ray direction must be non-zero")
    d = d / d_norm
    n = np.asarray(plane_normal, dtype=float)
    denom = float(np.dot(n, d))
    if abs(denom) < _EPS:
        return None
    t = float(np.dot(n, np.asarray(plane_point, dtype=float) - o)) / denom
    if t < 0.0:
        return None
    return t


def plane_basis(normal: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Two orthonormal in-plane axes (u, v) for a plane with the given normal."""
    n = np.asarray(normal, dtype=float)
    n = n / np.linalg.norm(n)
    helper = np.eye(3)[int(np.argmin(np.abs(n)))]
    u = np.cross(n, helper)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v


# ---------------------------------------------------------------------------
# 2D polygon tests
# ---------------------------------------------------------------------------

def points_in_polygon_2d(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Even-odd point-in-polygon test for many points at once.

    points: (M, 2); polygon: (N, 2) vertices in order (open, not repeated at the end).
    Works for concave polygons.  Returns a bool array of shape (M,).
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    poly = np.asarray(polygon, dtype=float).reshape(-1, 2)
    x = pts[:, 0][:, None]
    y = pts[:, 1][:, None]
    x1 = poly[:, 0][None, :]
    y1 = poly[:, 1][None, :]
    x2 = np.roll(poly[:, 0], -1)[None, :]
    y2 = np.roll(poly[:, 1], -1)[None, :]
    straddles = (y1 > y) != (y2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
    crossings = straddles & (x < x_cross)
    return (np.count_nonzero(crossings, axis=1) % 2) == 1


def distance_to_polygon_boundary_2d(point: Sequence[float], polygon: np.ndarray) -> float:
    """Shortest distance from a 2D point to any edge of a polygon (unsigned)."""
    p = np.asarray(point, dtype=float).reshape(2)
    a = np.asarray(polygon, dtype=float).reshape(-1, 2)
    b = np.roll(a, -1, axis=0)
    ab = b - a
    len_sq = np.einsum("ij,ij->i", ab, ab)
    t = np.where(len_sq > _EPS, np.einsum("ij,ij->i", p - a, ab) / np.maximum(len_sq, _EPS), 0.0)
    t = np.clip(t, 0.0, 1.0)
    closest = a + ab * t[:, None]
    return float(np.min(np.linalg.norm(closest - p, axis=1)))


# ---------------------------------------------------------------------------
# The obstacle model
# ---------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class RayHit:
    """Where a ray meets an obstacle polygon."""

    distance_m: float          # along the ray, from its origin to the plane
    point: np.ndarray          # 3D point where the ray meets the obstacle's plane
    inside: bool               # True if strictly inside the polygon (not only within margin)
    edge_distance_m: float     # distance from the hit point to the nearest polygon edge


@dataclass(frozen=True, eq=False)
class PolygonObstacle:
    """A flat obstacle: polygon vertices (N, 3) lying on a plane with a unit normal."""

    vertices: np.ndarray
    normal: np.ndarray

    def __post_init__(self) -> None:
        verts = np.asarray(self.vertices, dtype=float).reshape(-1, 3)
        if len(verts) < 3:
            raise ValueError("a polygon needs at least 3 vertices")
        n = np.asarray(self.normal, dtype=float).reshape(3)
        n_norm = np.linalg.norm(n)
        if n_norm < _EPS:
            raise ValueError("normal must be non-zero")
        object.__setattr__(self, "vertices", verts)
        object.__setattr__(self, "normal", n / n_norm)

    @property
    def centroid(self) -> np.ndarray:
        return self.vertices.mean(axis=0)

    def transformed(self, T: np.ndarray) -> "PolygonObstacle":
        """The same obstacle expressed in another frame (T maps current frame -> new frame).

        A rigid transform keeps a flat polygon flat, so nothing is lost or inflated.
        """
        return PolygonObstacle(
            vertices=transform_points(T, self.vertices),
            normal=transform_vectors(T, self.normal),
        )

    def ray_hit(
        self,
        origin: Sequence[float],
        direction: Sequence[float],
        margin_m: float = 0.0,
        max_range_m: float = math.inf,
    ) -> Optional[RayHit]:
        """Return a RayHit if the ray passes through the polygon (or within margin_m of it).

        Steps: intersect the ray with the obstacle's plane, express the hit point and the
        vertices in 2D in-plane coordinates, then do a point-in-polygon test.
        """
        centroid = self.centroid
        t = ray_plane_intersect(origin, direction, centroid, self.normal)
        if t is None or t > max_range_m:
            return None
        d = np.asarray(direction, dtype=float)
        point = np.asarray(origin, dtype=float) + t * d / np.linalg.norm(d)

        u, v = plane_basis(self.normal)
        rel = self.vertices - centroid
        poly_2d = np.column_stack((rel @ u, rel @ v))
        hit_rel = point - centroid
        hit_2d = np.array([hit_rel @ u, hit_rel @ v])

        inside = bool(points_in_polygon_2d(hit_2d[None, :], poly_2d)[0])
        edge_dist = distance_to_polygon_boundary_2d(hit_2d, poly_2d)
        if not inside and edge_dist > margin_m:
            return None
        return RayHit(distance_m=t, point=point, inside=inside, edge_distance_m=edge_dist)
