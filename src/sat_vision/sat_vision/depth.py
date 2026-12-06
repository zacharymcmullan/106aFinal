import numpy as np


def extract_depth(
    depth_image,
    bbox,
    encoding,
    depth_scale_m=None,
    min_valid_pixels=10,
):
    """
    Extract robust depth statistics from a normalized detection bbox.

    bbox format: [x_min, y_min, width, height]
                 Each coordinate is normalized to [0, 1].

    Returns depth statistics in meters, or None if insufficient
    valid depth pixels are available.
    """

    h, w = depth_image.shape[:2]

    # Convert normalized bounding box to pixel coordinates.
    x, y, box_w, box_h = bbox

    x1 = int(round(x * w))
    y1 = int(round(y * h))
    x2 = int(round((x + box_w) * w))
    y2 = int(round((y + box_h) * h))

    # Clamp to image boundaries.
    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))

    if x1 >= x2 or y1 >= y2:
        return None

    region = depth_image[y1:y2, x1:x2]

    # Convert depth measurements to meters.
    if encoding == "16UC1":
        if depth_scale_m is None:
            raise ValueError(
                "Provide depth_scale_m for 16UC1 depth images."
            )
        depth_m = region.astype(np.float32) * depth_scale_m

    elif encoding == "32FC1":
        depth_m = region.astype(np.float32)

    else:
        raise ValueError(f"Unsupported encoding: {encoding}")

    # Discard invalid measurements.
    valid = depth_m[
        np.isfinite(depth_m)
        & (depth_m > 0.05)
        & (depth_m < 10.0)
    ]

    if len(valid) < min_valid_pixels:
        return None

    return {
        "median_depth_m": float(np.median(valid)),
        "near_depth_m": float(np.percentile(valid, 10)),
        "far_depth_m": float(np.percentile(valid, 90)),
        "valid_pixels": int(len(valid)),
        "total_pixels": int(region.size),
        "bbox_pixels": [x1, y1, x2 - x1, y2 - y1],
    }