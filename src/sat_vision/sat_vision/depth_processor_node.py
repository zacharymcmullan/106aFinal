"""ROS 2 node: 2D cloud detection + aligned depth  ->  3D cardboard polygon.

Subscribes
  /sky_vision/cloud                                   std_msgs/String JSON from cloud_detector_node
  /camera/camera/aligned_depth_to_color/image_raw     sensor_msgs/Image (16UC1 or 32FC1)
  /camera/camera/aligned_depth_to_color/camera_info   sensor_msgs/CameraInfo (intrinsics)

Publishes (in the camera's color optical frame, stamped with the RGB image time)
  /sky_vision/obstacle_3d       std_msgs/String JSON: plane, 3D polygon vertices, centre, bounds
  /sky_vision/obstacle_center   geometry_msgs/PointStamped
  /sky_vision/obstacle_points   sensor_msgs/PointCloud2 (downsampled, for RViz)
  /sky_vision/obstacle_marker   visualization_msgs/Marker (polygon outline, for RViz)

The geometry itself lives in depth_utils.py so it can be unit-tested without ROS.
"""
import json
import math
from collections import deque

import numpy as np
import rclpy
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Point, PointStamped
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String
from visualization_msgs.msg import Marker

from .depth_utils import estimate_obstacle_3d


def depth_msg_to_array(msg: Image) -> np.ndarray:
    """Decode a 16UC1 or 32FC1 Image message to a 2D NumPy array without cv_bridge."""
    if msg.encoding == "16UC1":
        dtype = np.dtype("<u2" if not msg.is_bigendian else ">u2")
        elem_bytes = 2
    elif msg.encoding == "32FC1":
        dtype = np.dtype("<f4" if not msg.is_bigendian else ">f4")
        elem_bytes = 4
    else:
        raise ValueError(f"Unsupported depth encoding: {msg.encoding}")

    row_elems = msg.step // elem_bytes
    arr = np.frombuffer(msg.data, dtype=dtype).reshape(msg.height, row_elems)
    return np.ascontiguousarray(arr[:, : msg.width])


def seconds_to_stamp(seconds: float) -> TimeMsg:
    sec = int(math.floor(seconds))
    nanosec = int(round((seconds - sec) * 1e9))
    if nanosec >= 1_000_000_000:
        sec, nanosec = sec + 1, nanosec - 1_000_000_000
    return TimeMsg(sec=sec, nanosec=nanosec)


class DepthProcessorNode(Node):
    def __init__(self):
        super().__init__("depth_processor_node")

        self.declare_parameter("depth_topic", "/camera/camera/aligned_depth_to_color/image_raw")
        self.declare_parameter(
            "camera_info_topic", "/camera/camera/aligned_depth_to_color/camera_info")
        self.declare_parameter("detection_topic", "/sky_vision/cloud")
        # PLACEHOLDER until validated against a target at a measured distance.
        self.declare_parameter("depth_scale_m", 0.001)
        self.declare_parameter("max_sync_dt_s", 0.10)
        self.declare_parameter("min_valid_pixels", 20)
        self.declare_parameter("max_plane_rms_m", 0.05)
        # Depth range gate: pixels outside [min_depth_m, max_depth_m] are ignored entirely.
        # Set max_depth_m below the ceiling distance so the ceiling can never be the obstacle.
        self.declare_parameter("min_depth_m", 0.05)
        self.declare_parameter("max_depth_m", 10.0)
        # Replace the color polygon with the outline of the depth-filtered pixels.
        self.declare_parameter("refine_with_depth", True)
        self.declare_parameter("refine_close_px", 5)
        self.declare_parameter("refine_epsilon_px", 2.0)
        self.declare_parameter("publish_points", True)
        self.declare_parameter("points_stride", 4)
        # Fallback intrinsics, used only until the first CameraInfo arrives.
        self.declare_parameter("fallback_frame_id", "camera_color_optical_frame")
        self.declare_parameter("fallback_fx", 613.734375)
        self.declare_parameter("fallback_fy", 613.934387)
        self.declare_parameter("fallback_cx", 313.842224)
        self.declare_parameter("fallback_cy", 243.751633)

        self.intrinsics = None  # (fx, fy, cx, cy) from CameraInfo
        self.depth_frames = deque(maxlen=15)  # recent depth frames for timestamp matching

        self.create_subscription(
            Image, self.get_parameter("depth_topic").value, self.depth_callback,
            qos_profile_sensor_data)
        self.create_subscription(
            CameraInfo, self.get_parameter("camera_info_topic").value,
            self.camera_info_callback, qos_profile_sensor_data)
        self.create_subscription(
            String, self.get_parameter("detection_topic").value, self.detection_callback, 10)

        self.center_pub = self.create_publisher(PointStamped, "/sky_vision/obstacle_center", 10)
        self.result_pub = self.create_publisher(String, "/sky_vision/obstacle_3d", 10)
        self.points_pub = self.create_publisher(PointCloud2, "/sky_vision/obstacle_points", 5)
        self.marker_pub = self.create_publisher(Marker, "/sky_vision/obstacle_marker", 5)

        self.get_logger().info("Depth processor started")

    @staticmethod
    def stamp_to_seconds(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def camera_info_callback(self, msg: CameraInfo) -> None:
        k = msg.k
        intrinsics = (float(k[0]), float(k[4]), float(k[2]), float(k[5]))
        if self.intrinsics is None:
            self.get_logger().info(
                "Using CameraInfo intrinsics fx=%.2f fy=%.2f cx=%.2f cy=%.2f" % intrinsics)
        self.intrinsics = intrinsics

    def _current_intrinsics(self):
        if self.intrinsics is not None:
            return self.intrinsics
        self.get_logger().warning(
            "No CameraInfo yet; using fallback intrinsics", throttle_duration_sec=5.0)
        g = lambda n: float(self.get_parameter(n).value)  # noqa: E731
        return g("fallback_fx"), g("fallback_fy"), g("fallback_cx"), g("fallback_cy")

    def depth_callback(self, msg: Image) -> None:
        try:
            depth = depth_msg_to_array(msg)
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Depth conversion failed: {exc}")
            return
        self.depth_frames.append({
            "stamp": self.stamp_to_seconds(msg.header.stamp),
            "depth": depth,
            "encoding": msg.encoding,
            "frame_id": msg.header.frame_id
            or self.get_parameter("fallback_frame_id").value,
        })

    def detection_callback(self, msg: String) -> None:
        try:
            detection = json.loads(msg.data)
            if not detection.get("detected", False):
                return
            if not self.depth_frames:
                self.get_logger().warning("No depth frames received yet",
                                          throttle_duration_sec=5.0)
                return

            detection_stamp = float(detection["stamp"])
            frame = min(self.depth_frames, key=lambda f: abs(f["stamp"] - detection_stamp))
            dt = abs(frame["stamp"] - detection_stamp)
            if dt > float(self.get_parameter("max_sync_dt_s").value):
                self.get_logger().warning(
                    f"No sufficiently close depth frame: {dt:.3f}s difference",
                    throttle_duration_sec=2.0)
                return

            fx, fy, cx, cy = self._current_intrinsics()
            candidate_polys = detection.get("candidates") or [detection.get("polygon", [])]
            estimate = None
            for poly in candidate_polys:
                est = estimate_obstacle_3d(
                    frame["depth"],
                    frame["encoding"],
                    poly,
                    fx, fy, cx, cy,
                    depth_scale_m=float(self.get_parameter("depth_scale_m").value),
                    min_valid_pixels=int(self.get_parameter("min_valid_pixels").value),
                    max_plane_rms_m=float(self.get_parameter("max_plane_rms_m").value),
                    min_depth_m=float(self.get_parameter("min_depth_m").value),
                    max_depth_m=float(self.get_parameter("max_depth_m").value),
                    refine_with_depth=bool(self.get_parameter("refine_with_depth").value),
                    refine_close_px=int(self.get_parameter("refine_close_px").value),
                    refine_epsilon_px=float(self.get_parameter("refine_epsilon_px").value),
                )
                if est is not None and (
                    estimate is None or est.median_depth_m < estimate.median_depth_m
                ):
                    estimate = est
            if estimate is None:
                self.get_logger().warning(
                    "Detection received, but insufficient valid depth "
                    "(is the obstacle absorbing the RealSense IR pattern?)",
                    throttle_duration_sec=2.0)
                return

            self.publish_result(estimate, detection_stamp, frame["frame_id"])
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"Detection processing failed: {exc}")

    def publish_result(self, estimate, stamp_s: float, frame_id: str) -> None:
        header = Header()
        header.stamp = seconds_to_stamp(stamp_s)
        header.frame_id = frame_id

        point_msg = PointStamped()
        point_msg.header = header
        point_msg.point.x, point_msg.point.y, point_msg.point.z = (
            float(v) for v in estimate.center)
        self.center_pub.publish(point_msg)

        # The checker needs the exact stamp and frame to look up TF at image time.
        result = estimate.to_dict()
        result["frame_id"] = frame_id
        result["stamp"] = {"sec": header.stamp.sec, "nanosec": header.stamp.nanosec}
        self.result_pub.publish(String(data=json.dumps(result)))

        if self.get_parameter("publish_points").value:
            stride = max(1, int(self.get_parameter("points_stride").value))
            pts = estimate.points[::stride].astype(np.float32)
            self.points_pub.publish(point_cloud2.create_cloud_xyz32(header, pts.tolist()))

        outline = Marker()
        outline.header = header
        outline.ns = "obstacle_polygon"
        outline.id = 0
        outline.type = Marker.LINE_STRIP
        outline.action = Marker.ADD
        outline.pose.orientation.w = 1.0
        outline.scale.x = 0.01
        outline.color.r, outline.color.g, outline.color.b, outline.color.a = 0.0, 0.8, 1.0, 1.0
        outline.lifetime = Duration(seconds=0.5).to_msg()
        loop = list(estimate.vertices) + [estimate.vertices[0]]
        outline.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in loop]
        self.marker_pub.publish(outline)

        self.get_logger().info(
            f"Obstacle at X={point_msg.point.x:.2f} Y={point_msg.point.y:.2f} "
            f"Z={point_msg.point.z:.2f} m, {len(estimate.points)} px, "
            f"plane rms={estimate.plane_rms_m * 100:.1f} cm"
            + (" (FALLBACK flat)" if estimate.plane_fallback else ""),
            throttle_duration_sec=1.0)


def main(args=None):
    rclpy.init(args=args)
    node = DepthProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
