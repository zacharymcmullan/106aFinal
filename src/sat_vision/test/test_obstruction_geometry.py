"""Unit tests for sat_vision.obstruction_geometry (pure numpy, no ROS)."""
import math

import numpy as np
import pytest

from sat_vision.obstruction_geometry import (
    PolygonObstacle,
    deproject_pixels_to_plane,
    distance_to_polygon_boundary_2d,
    fit_plane,
    make_transform,
    matrix_to_quaternion,
    points_in_polygon_2d,
    quaternion_to_matrix,
    ray_plane_intersect,
    rpy_to_matrix,
    transform_from_quaternion,
    transform_points,
)

# A 40 cm x 40 cm square of cardboard 2 m in front of the camera, facing it.
SQUARE = np.array([
    [-0.2, -0.2, 2.0],
    [0.2, -0.2, 2.0],
    [0.2, 0.2, 2.0],
    [-0.2, 0.2, 2.0],
])
TOWARD_CAMERA = np.array([0.0, 0.0, -1.0])
FORWARD = np.array([0.0, 0.0, 1.0])


def test_quaternion_matrix_round_trip():
    R = rpy_to_matrix(0.3, -1.1, 2.0)
    q = matrix_to_quaternion(R)
    np.testing.assert_allclose(quaternion_to_matrix(*q), R, atol=1e-12)
    np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-12)


def test_matrix_to_quaternion_handles_180_degree_rotations():
    for R in (np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]), np.diag([-1.0, -1.0, 1.0])):
        np.testing.assert_allclose(quaternion_to_matrix(*matrix_to_quaternion(R)), R, atol=1e-12)


def test_rpy_matches_urdf_convention():
    # Pitch -90 deg about Y maps +X onto +Z: the camera_link mount used in static_tf_node.
    np.testing.assert_allclose(rpy_to_matrix(0.0, -math.pi / 2, 0.0) @ [1, 0, 0], [0, 0, 1],
                               atol=1e-12)


def test_transform_from_quaternion_applies_rotation_then_translation():
    # 90 deg about Z, then shift by +1 m in X.
    T = transform_from_quaternion([1.0, 0.0, 0.0], [0.0, 0.0, math.sin(math.pi / 4),
                                                    math.cos(math.pi / 4)])
    np.testing.assert_allclose(transform_points(T, [1.0, 0.0, 0.0]), [1.0, 1.0, 0.0], atol=1e-12)


def test_fit_plane_recovers_tilted_plane_and_faces_camera():
    rng = np.random.default_rng(0)
    true_n = np.array([0.3, -0.2, -1.0])
    true_n /= np.linalg.norm(true_n)
    p0 = np.array([0.1, 0.0, 1.5])
    # Random points on the plane: p0 + a*u + b*v.
    u = np.cross(true_n, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(true_n, u)
    ab = rng.uniform(-0.3, 0.3, size=(500, 2))
    pts = p0 + ab[:, :1] * u + ab[:, 1:] * v + rng.normal(0, 0.002, size=(500, 1)) * true_n
    centroid, normal, rms = fit_plane(pts)
    assert np.dot(normal, true_n) == pytest.approx(1.0, abs=1e-3)
    assert np.dot(normal, centroid) < 0.0  # points back toward the camera origin
    assert rms == pytest.approx(0.002, rel=0.2)


def test_fit_plane_rejects_collinear_points():
    with pytest.raises(ValueError):
        fit_plane([[0, 0, 1], [0, 0, 2], [0, 0, 3]])


def test_ray_plane_intersect_cases():
    assert ray_plane_intersect([0, 0, 0], FORWARD, [0, 0, 2], TOWARD_CAMERA) == pytest.approx(2.0)
    # Direction length does not matter.
    assert ray_plane_intersect([0, 0, 0], 5 * FORWARD, [0, 0, 2], TOWARD_CAMERA) == pytest.approx(2.0)
    # Plane behind the ray.
    assert ray_plane_intersect([0, 0, 0], -FORWARD, [0, 0, 2], TOWARD_CAMERA) is None
    # Ray parallel to the plane.
    assert ray_plane_intersect([0, 0, 0], [1, 0, 0], [0, 0, 2], TOWARD_CAMERA) is None


def test_deproject_pixels_to_plane():
    fx = fy = 600.0
    cx, cy = 320.0, 240.0
    pts = deproject_pixels_to_plane([[320, 240], [380, 240]], fx, fy, cx, cy,
                                    [0, 0, 2.0], TOWARD_CAMERA)
    np.testing.assert_allclose(pts, [[0, 0, 2.0], [0.2, 0, 2.0]], atol=1e-12)
    # A plane seen exactly edge-on along the optical axis cannot be hit by the centre ray.
    assert deproject_pixels_to_plane([[320, 240]], fx, fy, cx, cy, [0, 0, 2.0], [1, 0, 0]) is None
    # A plane behind the camera.
    assert deproject_pixels_to_plane([[320, 240]], fx, fy, cx, cy, [0, 0, -2.0], FORWARD) is None


def test_points_in_polygon_concave():
    # L shape: the notch at (1.5, 1.5) is outside.
    L = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], dtype=float)
    inside = points_in_polygon_2d([[0.5, 0.5], [1.5, 0.5], [0.5, 1.5], [1.5, 1.5], [3, 3]], L)
    assert inside.tolist() == [True, True, True, False, False]


def test_distance_to_polygon_boundary():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
    assert distance_to_polygon_boundary_2d([0.5, 0.5], square) == pytest.approx(0.5)
    assert distance_to_polygon_boundary_2d([1.3, 0.5], square) == pytest.approx(0.3)
    assert distance_to_polygon_boundary_2d([2.0, 2.0], square) == pytest.approx(math.sqrt(2))


def test_ray_through_centre_hits():
    hit = PolygonObstacle(SQUARE, TOWARD_CAMERA).ray_hit([0, 0, 0], FORWARD)
    assert hit is not None and hit.inside
    assert hit.distance_m == pytest.approx(2.0)
    np.testing.assert_allclose(hit.point, [0, 0, 2.0], atol=1e-12)
    assert hit.edge_distance_m == pytest.approx(0.2)


def test_ray_beside_obstacle_misses_but_margin_catches_it():
    obstacle = PolygonObstacle(SQUARE, TOWARD_CAMERA)
    origin = [0.25, 0.0, 0.0]  # beam 5 cm to the right of the cardboard's edge
    assert obstacle.ray_hit(origin, FORWARD) is None
    hit = obstacle.ray_hit(origin, FORWARD, margin_m=0.06)
    assert hit is not None and not hit.inside
    assert hit.edge_distance_m == pytest.approx(0.05)


def test_ray_pointing_away_or_out_of_range_misses():
    obstacle = PolygonObstacle(SQUARE, TOWARD_CAMERA)
    assert obstacle.ray_hit([0, 0, 0], -FORWARD) is None
    assert obstacle.ray_hit([0, 0, 0], FORWARD, max_range_m=1.5) is None
    # Laser origin already past the cardboard.
    assert obstacle.ray_hit([0, 0, 3.0], FORWARD) is None


def test_offset_laser_parallax():
    # Cardboard whose right edge is at x = 5 cm. Looking straight ahead from the camera
    # origin, it is in the way; the laser, mounted 10 cm to the right and pointing the same
    # direction, passes beside it. This is why the laser's real origin matters.
    card = SQUARE - [0.15, 0.0, 0.0]
    obstacle = PolygonObstacle(card, TOWARD_CAMERA)
    assert obstacle.ray_hit([0.0, 0, 0], FORWARD) is not None
    assert obstacle.ray_hit([0.1, 0, 0], FORWARD) is None


def test_transformed_obstacle_gives_same_answer_in_any_frame():
    obstacle_cam = PolygonObstacle(SQUARE, TOWARD_CAMERA)
    T_base_cam = make_transform(rpy_to_matrix(0.4, -1.2, 2.5), [0.3, -0.5, 1.1])
    obstacle_base = obstacle_cam.transformed(T_base_cam)
    for origin, direction in [([0, 0, 0], FORWARD), ([0.25, 0, 0], FORWARD),
                              ([0.1, 0.1, 0.2], [0.02, -0.03, 1.0])]:
        hit_cam = obstacle_cam.ray_hit(origin, direction)
        hit_base = obstacle_base.ray_hit(
            transform_points(T_base_cam, origin),
            T_base_cam[:3, :3] @ np.asarray(direction, dtype=float),
        )
        assert (hit_cam is None) == (hit_base is None)
        if hit_cam is not None:
            assert hit_base.distance_m == pytest.approx(hit_cam.distance_m)
            np.testing.assert_allclose(hit_base.point, transform_points(T_base_cam, hit_cam.point),
                                       atol=1e-9)


def test_polygon_obstacle_validates_input():
    with pytest.raises(ValueError):
        PolygonObstacle(SQUARE[:2], TOWARD_CAMERA)
    with pytest.raises(ValueError):
        PolygonObstacle(SQUARE, [0, 0, 0])
