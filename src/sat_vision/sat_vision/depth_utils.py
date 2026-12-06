import cv2
import numpy as np


def estimate_obstacle_3d(
    depth_image,
    detection,
    encoding,
    fx,
    fy,
    cx,
    cy,
    depth_scale_m=0.001, #needs validation still
    min_valid_pixels=20,
):
    """
    Estimate a detected obstacle's 3D position and extents.

    detection:
        Parsed JSON dictionary from /sky_vision/cloud.
        cx, cy, bbox, polygon are normalized image coordinates.

    Returns:
        3D position and approximate axis-aligned extents
        in camera_color_optical_frame, in meters.
    """

    if not detection.get("detected", False):
        return None

    height, width = depth_image.shape[:2]

    polygon = detection.get("polygon", [])

    if len(polygon) < 3:
        return None

    # Convert normalized polygon coordinates to image pixels.
    points = np.array(
        [
            [
                int(round(point[0] * (width - 1))),
                int(round(point[1] * (height - 1))),
            ]
            for point in polygon
        ],
        dtype=np.int32,
    )

    # Create a mask containing only the detected object.
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 255)

    # Convert depth to meters.
    if encoding == "16UC1":
        if depth_scale_m is None:
            raise ValueError("depth_scale_m must be verified and supplied")
        depth_m = depth_image.astype(np.float32) * depth_scale_m

    elif encoding == "32FC1":
        depth_m = depth_image.astype(np.float32)

    else:
        raise ValueError(f"Unsupported depth encoding: {encoding}")

    # Select valid depth values inside the polygon.
    valid_mask = (
        (mask > 0)
        & np.isfinite(depth_m)
        & (depth_m > 0.05)
        & (depth_m < 10.0)
    )

    v, u = np.where(valid_mask)
    z = depth_m[v, u]

    if len(z) < min_valid_pixels:
        return None

    # Deproject each pixel into camera coordinates.
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    points_3d = np.column_stack((x, y, z))

    # Robust center and extents.
    center = np.median(points_3d, axis=0)
    lower = np.percentile(points_3d, 5, axis=0)
    upper = np.percentile(points_3d, 95, axis=0)

    return {
        "frame_id": "camera_color_optical_frame",
        "center_xyz_m": center.tolist(),
        "min_xyz_m": lower.tolist(),
        "max_xyz_m": upper.tolist(),
        "size_xyz_m": (upper - lower).tolist(),
        "valid_pixels": int(len(z)),
        "depth_median": float(np.median(z)),
    }