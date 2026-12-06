# Satellite Tracking Vision System (`sat_vision`)

## Overview

The `sat_vision` ROS 2 package provides a camera-based obstacle detection and localization pipeline for the satellite tracking project.

Its purpose is to detect physical obstacles (initially cardboard clouds) that obstruct the laser's line of sight to a tracked satellite. When an obstruction is confirmed, the vision system will communicate with the existing `sat_tracker` package to request a new satellite target.

The vision system uses a wrist-mounted Intel RealSense D435i camera on the UR7e robot.

## 1. System Architecture

The project uses two modular ROS 2 packages:

- **`sat_tracker`**: Handles satellite tracking, target selection, satellite propagation, and robot pointing control.
- **`sat_vision`**: Handles camera input, obstacle detection, depth processing, and geometric obstruction checks.

The packages communicate through ROS 2 topics and services rather than directly importing each other's Python modules.

### Planned processing pipeline

1. Capture RGB and depth images from the RealSense camera.
2. Detect cloud-like objects in the RGB image using HSV color segmentation.
3. Extract the corresponding aligned depth pixels.
4. Estimate the obstacle's 3D position and dimensions.
5. Transform the obstacle coordinates into the robot's `base_link` frame.
6. Model the laser as a 3D ray.
7. Determine whether the obstacle intersects the laser's line of sight.
8. If an obstruction is confirmed, request a target change from `sat_tracker`.

## 2. Package Structure

```text
src/
├── sat_tracker/
│   └── ...
│
└── sat_vision/
    ├── package.xml
    ├── setup.py
    ├── setup.cfg
    ├── README.md
    ├── config/
    ├── launch/
    ├── test/
    │
    └── sat_vision/
        ├── __init__.py
        ├── cloud_detector.py
        ├── cloud_detector_node.py
        ├── tuner_node.py
        ├── depth_utils.py
        └── vision_geometry.py
```

The package separates image-processing algorithms from ROS 2 node implementations.

## 3. Implemented Components

### A. RGB Cloud Detection

Files:
- `cloud_detector.py`
- `cloud_detector_node.py`

The detector uses HSV color segmentation and OpenCV contour processing to identify cloud-like objects in RGB images.

It:
- Converts RGB images into HSV.
- Applies configurable color thresholds.
- Uses image processing and morphological operations to clean the segmentation.
- Extracts qualifying contours.
- Computes normalized bounding boxes, centroids, and polygon coordinates.
- Determines whether a qualifying obstacle is present.

The ROS 2 wrapper subscribes to:

```text
/camera/camera/color/image_raw
```

It publishes detection information as JSON:

```text
/sky_vision/cloud
```

The JSON output includes:

| Field | Description |
|---|---|
| `stamp` | Source image timestamp |
| `frame_id` | Camera frame |
| `width`, `height` | Image dimensions |
| `detected` | Detection state |
| `cx`, `cy` | Normalized centroid |
| `area_frac` | Fraction of image occupied by detected region |
| `bbox` | Normalized bounding box |
| `polygon` | Normalized contour coordinates |
| `proc_ms` | Processing time |

Bounding boxes and polygon coordinates are normalized to the range [0, 1].

The detector also publishes an annotated debug image:

```text
/sky_vision/debug_image
```

Debug publishing is enabled by default and runs at approximately 5 Hz.

The node supports live HSV and image-processing parameter adjustments through ROS 2 parameters.

### B. Depth Camera Configuration

The camera is an Intel RealSense D435i mounted on the UR7e wrist.

Relevant topics:

| Topic | Purpose |
|---|---|
| `/camera/camera/color/image_raw` | RGB image |
| `/camera/camera/depth/image_rect_raw` | Original depth image |
| `/camera/camera/aligned_depth_to_color/image_raw` | Depth aligned to RGB |
| `/camera/camera/aligned_depth_to_color/camera_info` | Aligned depth intrinsics |

Depth alignment was enabled:

```bash
ros2 param set /camera/camera align_depth.enable true
```

The aligned depth stream was verified to publish continuously at approximately 28–30 Hz.

The aligned depth image uses:

```text
Encoding: 16UC1
Frame: camera_color_optical_frame
Resolution: 640 x 480
```

The aligned depth camera intrinsics are:

```text
fx = 613.734375
fy = 613.934387
cx = 313.842224
cy = 243.751633
```

These intrinsics correspond to the aligned RGB/depth image. The original depth camera intrinsics should not be used for this aligned stream.

**Depth scale:** A provisional conversion of 0.001 meters per raw depth unit is being used for 16-bit depth images. This assumption still requires validation against an object at a known physical distance.

### C. 3D Depth Processing

File:
- `depth_utils.py`

A depth-processing implementation has been prepared to estimate obstacle geometry from the RGB detection and corresponding aligned depth pixels.

The processing approach:
1. Receives the normalized detection polygon.
2. Converts polygon coordinates into image pixels.
3. Creates a mask for the detected region.
4. Extracts valid depth measurements within that region.
5. Filters invalid and outlier depth values.
6. Converts image pixels into 3D camera coordinates using the camera intrinsics.
7. Estimates the obstacle center and approximate 3D bounds.

The pinhole camera projection is:

```text
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
Z = depth
```

The implementation is intended to publish:

```text
/sky_vision/obstacle_center
/sky_vision/obstacle_3d
```

The center is represented as a `geometry_msgs/PointStamped`, and the additional obstacle information is published as JSON.

The depth processor also associates RGB detections with nearby depth frames using image timestamps.

**Validation status:** The aligned depth stream and camera intrinsics have been verified. The full obstacle localization output still needs to be tested with a detected object.

## 4. Running the Vision Package

Build the package:

```bash
cd ~/final_proj/src
colcon build --packages-select sat_vision --symlink-install
```

Source the workspace:

```bash
source ~/final_proj/src/install/setup.bash
```

Start the cloud detector:

```bash
ros2 run sat_vision cloud_detector
```

Start the depth processor in a separate terminal once its implementation is installed and ready:

```bash
ros2 run sat_vision depth_processor
```

## 5. Debugging and Monitoring

View available vision topics:

```bash
ros2 topic list | grep sky_vision
```

Inspect cloud detections:

```bash
ros2 topic echo /sky_vision/cloud
```

View debug images:

```bash
ros2 run rqt_image_view rqt_image_view
```

Select:

```text
/sky_vision/debug_image
```

Inspect depth-based obstacle estimates:

```bash
ros2 topic echo /sky_vision/obstacle_center
ros2 topic echo /sky_vision/obstacle_3d
```

Inspect camera publishing frequency:

```bash
ros2 topic hz /camera/camera/aligned_depth_to_color/image_raw
```

## 6. Current Development Status


### Remaining Work

- [ ] Transform obstacle coordinates from `camera_color_optical_frame` into `base_link` using TF2.
- [ ] Visualize estimated obstacle positions in RViz.
- [ ] Calibrate the camera-to-laser transform once the laser is mounted.
- [ ] Implement a 3D laser-ray versus obstacle bounding-box intersection test.
- [ ] Publish a reliable obstruction status.
- [ ] Connect confirmed obstruction events to the existing `/sat_tracker/obstruct_target` service.
- [ ] Test target switching and robot movement on physical hardware.
- [ ] Evaluate detection accuracy, false positives, and obstruction response reliability.

## 7. Design Considerations

- The vision system does not need to build a full 3D environment map or perform SLAM.
- Obstacle localization and a simplified 3D ray-intersection test are sufficient for the project's line-of-sight obstruction task.
- The camera and laser are expected to point in approximately the same direction, but their origins may differ. A calibrated camera-to-laser transform is therefore necessary for accurate obstruction checks.
- The camera moves with the robot wrist, so TF2 should be used to obtain the camera's current pose relative to `base_link`.
- The existing satellite selection logic remains inside `sat_tracker`. The vision package should only report confirmed obstruction events, not implement its own satellite selection algorithm.
- A virtual laser ray can be used during development before the physical laser is mounted, but final hardware validation should use the calibrated physical laser geometry.

## 8. Next Milestone

The immediate next milestone is to establish reliable obstacle localization:

**RGB detection → aligned depth extraction → 3D obstacle estimate → TF2 transformation.**

Once the obstacle's position and approximate dimensions are validated in `base_link`, the system can implement geometric line-of-sight obstruction checking and integrate with the satellite tracking controller.
