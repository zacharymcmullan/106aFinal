
import json
from collections import deque

import cv2
import numpy as np
import rclpy

from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from geometry_msgs.msg import PointStamped


class DepthProcessorNode(Node):
    def __init__(self):
        super().__init__("depth_processor_node")

        self.bridge = CvBridge()

        # Provisional RealSense 16UC1 scale; validate physically later.
        self.depth_scale_m = 0.001

        # Camera intrinsics from aligned_depth_to_color/camera_info.
        self.fx = 613.734375
        self.fy = 613.934387
        self.cx = 313.842224
        self.cy = 243.751633

        self.frame_id = "camera_color_optical_frame"

        # Keep recent depth frames for timestamp matching.
        self.depth_frames = deque(maxlen=15)

        self.depth_sub = self.create_subscription(
            Image,
            "/camera/camera/aligned_depth_to_color/image_raw",
            self.depth_callback,
            qos_profile_sensor_data,
        )

        self.detection_sub = self.create_subscription(
            String,
            "/sky_vision/cloud",
            self.detection_callback,
            10,
        )

        self.center_pub = self.create_publisher(
            PointStamped,
            "/sky_vision/obstacle_center",
            10,
        )

        self.result_pub = self.create_publisher(
            String,
            "/sky_vision/obstacle_3d",
            10,
        )

        self.get_logger().info("Depth processor started")

    @staticmethod
    def stamp_to_seconds(stamp):
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def depth_callback(self, msg):
        try:
            depth = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding="passthrough"
            )

            stamp = self.stamp_to_seconds(msg.header.stamp)

            self.depth_frames.append({
                "stamp": stamp,
                "depth": depth,
                "encoding": msg.encoding,
            })

        except Exception as exc:
            self.get_logger().error(f"Depth conversion failed: {exc}")

    def detection_callback(self, msg):
        try:
            detection = json.loads(msg.data)

            if not detection.get("detected", False):
                return

            if not self.depth_frames:
                self.get_logger().warning("No depth frames received yet")
                return

            detection_stamp = float(detection["stamp"])

            # Find the closest depth frame to the RGB detection.
            frame = min(
                self.depth_frames,
                key=lambda item: abs(item["stamp"] - detection_stamp),
            )

            time_difference = abs(frame["stamp"] - detection_stamp)

            if time_difference > 0.10:
                self.get_logger().warning(
                    f"No sufficiently close depth frame: "
                    f"{time_difference:.3f}s difference"
                )
                return

            result = self.estimate_obstacle(
                frame["depth"],
                frame["encoding"],
                detection,
            )

            if result is None:
                self.get_logger().warning(
                    "Detection received, but insufficient valid depth"
                )
                return

            self.publish_result(result, detection_stamp)

        except Exception as exc:
            self.get_logger().error(
                f"Detection processing failed: {exc}"
            )

    def estimate_obstacle(self, depth_image, encoding, detection):
        height, width = depth_image.shape[:2]

        polygon = detection.get("polygon", [])

        if len(polygon) < 3:
            return None

        # Convert normalized polygon coordinates to image pixels.
        points = np.array(
            [
                [
                    int(round(p[0] * (width - 1))),
                    int(round(p[1] * (height - 1))),
                ]
                for p in polygon
            ],
            dtype=np.int32,
        )

        # Build a mask containing the detected cloud.
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.fillPoly(mask, [points], 255)

        # Convert depth values to meters.
        if encoding == "16UC1":
            depth_m = (
                depth_image.astype(np.float32) * self.depth_scale_m
            )
        elif encoding == "32FC1":
            depth_m = depth_image.astype(np.float32)
        else:
            self.get_logger().error(
                f"Unsupported depth encoding: {encoding}"
            )
            return None

        valid_mask = (
            (mask > 0)
            & np.isfinite(depth_m)
            & (depth_m > 0.05)
            & (depth_m < 10.0)
        )

        v, u = np.where(valid_mask)
        z = depth_m[v, u]

        if len(z) < 20:
            return None

        # Remove depth outliers relative to the detected object's median.
        median_z = np.median(z)
        tolerance = max(0.08, 0.08 * median_z)

        keep = np.abs(z - median_z) <= tolerance

        u = u[keep]
        v = v[keep]
        z = z[keep]

        if len(z) < 20:
            return None

        # Deproject pixels into camera optical-frame coordinates.
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy

        points_3d = np.column_stack((x, y, z))

        center = np.median(points_3d, axis=0)
        lower = np.percentile(points_3d, 5, axis=0)
        upper = np.percentile(points_3d, 95, axis=0)

        return {
            "frame_id": self.frame_id,
            "center_xyz_m": center.tolist(),
            "min_xyz_m": lower.tolist(),
            "max_xyz_m": upper.tolist(),
            "size_xyz_m": (upper - lower).tolist(),
            "median_depth_m": float(np.median(z)),
            "valid_pixels": int(len(z)),
        }

    def publish_result(self, result, stamp):
        # Publish the obstacle center as a ROS PointStamped.
        point_msg = PointStamped()
        point_msg.header.frame_id = self.frame_id

        sec = int(stamp)
        nanosec = int((stamp - sec) * 1e9)

        point_msg.header.stamp.sec = sec
        point_msg.header.stamp.nanosec = nanosec

        point_msg.point.x = result["center_xyz_m"][0]
        point_msg.point.y = result["center_xyz_m"][1]
        point_msg.point.z = result["center_xyz_m"][2]

        self.center_pub.publish(point_msg)

        # Also publish extents and depth statistics as JSON.
        output = String()
        output.data = json.dumps(result)
        self.result_pub.publish(output)

        self.get_logger().info(
            f"Obstacle at "
            f"X={point_msg.point.x:.2f}m, "
            f"Y={point_msg.point.y:.2f}m, "
            f"Z={point_msg.point.z:.2f}m "
            f"({result['valid_pixels']} depth pixels)"
        )


def main(args=None):
    rclpy.init(args=args)
    node = DepthProcessorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
