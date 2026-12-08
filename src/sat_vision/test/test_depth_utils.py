"""Unit tests for sat_vision.depth_utils using synthetic depth images (no ROS, no camera)."""
import json

import numpy as np
import pytest

from sat_vision.depth_utils import (
    convex_hull_2d,
    depth_to_meters,
    estimate_obstacle_3d,
    polygon_mask,
    polygon_to_pixels,
)
from sat_vision.obstruction_geometry import points_in_polygon_2d

W, H = 640, 480
FX = FY = 600.0
CX, CY = 320.0, 240.0

# Normalized square covering pixels 256..384 (u) and 192..288 (v).
SQUARE_NORM = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]


def _flat_scene(card_depth_m=1.5, ceiling_depth_m=3.0, card_box=(256, 384, 192, 288)):
    """uint16 millimeter depth image: ceiling everywhere, a flat card in card_box."""
    img = np.full((H, W), int(ceiling_depth_m * 1000), dtype=np.uint16)
    u0, u1, v0, v1 = card_box
    img[v0:v1 + 1, u0:u1 + 1] = int(card_depth_m * 1000)
    return img


def test_polygon_to_pixels_and_mask():
    px = polygon_to_pixels(SQUARE_NORM, W, H)
    np.testing.assert_allclose(px, [[256, 192], [384, 192], [384, 288], [256, 288]])
    mask = polygon_mask(px, H, W)
    assert mask[240, 320] and not mask[100, 100]
    # Roughly the square's area (edge pixels may fall either way).
    assert abs(int(mask.sum()) - 128 * 96) < 2 * (128 + 96)


def test_depth_to_meters():
    raw = np.array([[1500]], dtype=np.uint16)
    assert depth_to_meters(raw, "16UC1", 0.001)[0, 0] == pytest.approx(1.5)
    assert depth_to_meters(np.array([[1.5]], dtype=np.float32), "32FC1", 0.001)[0, 0] == 1.5
    with pytest.raises(ValueError):
        depth_to_meters(raw, "8UC1", 0.001)
    with pytest.raises(ValueError):
        depth_to_meters(raw, "16UC1", None)


def test_flat_card_gives_polygon_at_its_depth():
    # refine_with_depth=False keeps the color polygon's vertex order, so indices can be checked.
    est = estimate_obstacle_3d(_flat_scene(), "16UC1", SQUARE_NORM, FX, FY, CX, CY,
                               refine_with_depth=False)
    assert est is not None
    assert not est.plane_fallback
    assert est.median_depth_m == pytest.approx(1.5)
    np.testing.assert_allclose(est.plane_normal, [0, 0, -1], atol=1e-6)
    # Vertex (256, 192) at 1.5 m: X = (256-320)*1.5/600 = -0.16, Y = (192-240)*1.5/600 = -0.12.
    np.testing.assert_allclose(est.vertices[0], [-0.16, -0.12, 1.5], atol=1e-6)
    np.testing.assert_allclose(est.vertices[2], [0.16, 0.12, 1.5], atol=1e-6)
    # Result must serialize to JSON for /sky_vision/obstacle_3d.
    json.dumps(est.to_dict())


def test_background_pixels_inside_polygon_are_filtered():
    # The card is smaller than the detected polygon: the polygon rim sees the 3 m ceiling.
    scene = _flat_scene(card_box=(266, 374, 202, 278))
    est = estimate_obstacle_3d(scene, "16UC1", SQUARE_NORM, FX, FY, CX, CY)
    assert est is not None
    assert np.all(np.abs(est.points[:, 2] - 1.5) < 1e-6)
    assert est.vertices[:, 2] == pytest.approx([1.5] * 4)


def test_tilted_card_recovers_plane():
    n = np.array([0.4, 0.1, -1.0])
    n /= np.linalg.norm(n)
    p0 = np.array([0.0, 0.0, 1.5])
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    rays_dot_n = ((uu - CX) / FX) * n[0] + ((vv - CY) / FY) * n[1] + n[2]
    depth = (np.dot(n, p0) / rays_dot_n).astype(np.float32)  # z of each ray hitting the plane
    est = estimate_obstacle_3d(depth, "32FC1", SQUARE_NORM, FX, FY, CX, CY)
    assert est is not None and not est.plane_fallback
    assert np.dot(est.plane_normal, n) == pytest.approx(1.0, abs=1e-6)
    # Every vertex must lie on the true plane.
    np.testing.assert_allclose((est.vertices - p0) @ n, 0.0, atol=1e-6)


def test_insufficient_depth_returns_none():
    scene = np.zeros((H, W), dtype=np.uint16)  # RealSense reports 0 where depth is invalid
    assert estimate_obstacle_3d(scene, "16UC1", SQUARE_NORM, FX, FY, CX, CY) is None
    assert estimate_obstacle_3d(_flat_scene(), "16UC1", SQUARE_NORM[:2], FX, FY, CX, CY) is None


def test_bumpy_surface_falls_back_to_median_depth():
    rng = np.random.default_rng(1)
    scene = _flat_scene().astype(np.float32) / 1000.0
    scene[192:289, 256:385] += rng.uniform(-0.1, 0.1, size=(97, 129)).astype(np.float32)
    est = estimate_obstacle_3d(scene, "32FC1", SQUARE_NORM, FX, FY, CX, CY,
                               max_plane_rms_m=0.01)
    assert est is not None and est.plane_fallback
    np.testing.assert_allclose(est.vertices[:, 2], est.median_depth_m)
    json.dumps(est.to_dict())


# --------------------------------------------------------------------------- depth refinement

# The card covers u 266..374, v 202..278; the color polygon (SQUARE_NORM) is 10 px bigger on
# every side and leaks onto 3 m background, like black paper merging with a dark room.
CARD_BOX = (266, 374, 202, 278)


def _assert_outline_matches_card(est, tol_px=1.5):
    u0, u1, v0, v1 = CARD_BOX
    px = est.polygon_px
    assert px[:, 0].min() == pytest.approx(u0, abs=tol_px)
    assert px[:, 0].max() == pytest.approx(u1, abs=tol_px)
    assert px[:, 1].min() == pytest.approx(v0, abs=tol_px)
    assert px[:, 1].max() == pytest.approx(v1, abs=tol_px)
    # In 3D: card edges at X = (266-320)*1.5/600 = -0.135 and (374-320)*1.5/600 = 0.135.
    assert est.vertices[:, 0].min() == pytest.approx(-0.135, abs=0.005)
    assert est.vertices[:, 0].max() == pytest.approx(0.135, abs=0.005)


def test_convex_hull_2d():
    pts = [[0, 0], [2, 0], [2, 2], [0, 2], [1, 1], [1, 0]]
    hull = convex_hull_2d(pts)
    assert sorted(map(tuple, hull.tolist())) == [(0, 0), (0, 2), (2, 0), (2, 2)]


def test_refined_outline_without_opencv_hugs_card():
    est = estimate_obstacle_3d(_flat_scene(card_box=CARD_BOX), "16UC1", SQUARE_NORM,
                               FX, FY, CX, CY, use_opencv=False)
    assert est is not None and est.polygon_from_depth
    assert est.to_dict()["polygon_source"] == "depth"
    _assert_outline_matches_card(est)


def test_refine_disabled_keeps_color_polygon():
    est = estimate_obstacle_3d(_flat_scene(card_box=CARD_BOX), "16UC1", SQUARE_NORM,
                               FX, FY, CX, CY, refine_with_depth=False)
    assert not est.polygon_from_depth
    np.testing.assert_allclose(est.polygon_px, polygon_to_pixels(SQUARE_NORM, W, H))


def test_refined_outline_with_opencv_hugs_card():
    pytest.importorskip("cv2")
    est = estimate_obstacle_3d(_flat_scene(card_box=CARD_BOX), "16UC1", SQUARE_NORM,
                               FX, FY, CX, CY)
    assert est is not None and est.polygon_from_depth
    _assert_outline_matches_card(est)


def test_refined_outline_with_opencv_keeps_concave_shape_and_drops_specks():
    pytest.importorskip("cv2")
    scene = np.full((H, W), 3000, dtype=np.uint16)
    # L-shaped card: full-width bottom bar plus a left column; the top-right notch is ceiling.
    scene[240:289, 256:385] = 1500
    scene[192:240, 256:300] = 1500
    # A separate speck at the card's depth, inside the color polygon but not touching the card.
    scene[195:200, 370:375] = 1500
    est = estimate_obstacle_3d(scene, "16UC1", SQUARE_NORM, FX, FY, CX, CY)
    assert est is not None and est.polygon_from_depth
    inside = points_in_polygon_2d([[340, 215], [280, 215], [340, 265]], est.polygon_px)
    assert inside.tolist() == [False, True, True]   # notch excluded, both arms included
    # The speck's pixels were dropped from the point cloud as well.
    assert not np.any((est.points[:, 1] < (200 - CY) * 1.5 / FY) &
                      (est.points[:, 0] > (365 - CX) * 1.5 / FX))
