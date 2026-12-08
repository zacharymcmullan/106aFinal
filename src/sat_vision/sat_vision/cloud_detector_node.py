"""ROS 2 wrapper around cloud_detector.

Subscribes to a color image (rgb8 or bgr8), publishes one JSON String per
frame on /sky_vision/cloud, and optionally a debug image with the detection
drawn on it. Image decoding is done with numpy, so cv_bridge is not needed.

JSON fields: stamp (image header time, s), frame_id, width, height,
detected, cx, cy, area_frac, bbox [x,y,w,h], polygon [[x,y],...], proc_ms.
All geometry is normalized to [0, 1].

HSV parameters can be changed live: ros2 param set /cloud_detector_node h_min 95
"""
import json
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .cloud_detector import DetectorParams, detect, draw_debug

_DEFAULTS = DetectorParams()


def image_msg_to_rgb(msg: Image) -> np.ndarray:
    if msg.encoding not in ("rgb8", "bgr8"):
        raise ValueError("unsupported encoding: %s" % msg.encoding)
    rows = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)
    img = rows[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
    if msg.encoding == "bgr8":
        img = img[..., ::-1]
    return np.ascontiguousarray(img)


class CloudDetectorNode(Node):
    def __init__(self):
        super().__init__("cloud_detector_node")

        self.declare_parameter("image_topic", "/camera/camera/color/image_raw")
        self.declare_parameter("output_topic", "/sky_vision/cloud")
        self.declare_parameter("debug_topic", "/sky_vision/debug_image")
        self.declare_parameter("publish_debug", True)
        self.declare_parameter("debug_rate_hz", 5.0)
        for name in ("h_min", "h_max", "s_min", "s_max", "v_min", "v_max",
                     "process_width", "blur_ksize", "morph_ksize", "max_candidates"):
            self.declare_parameter(name, int(getattr(_DEFAULTS, name)))
        for name in ("min_area_frac", "poly_epsilon_frac"):
            self.declare_parameter(name, float(getattr(_DEFAULTS, name)))

        image_topic = self.get_parameter("image_topic").value
        self._pub = self.create_publisher(
            String, self.get_parameter("output_topic").value, 10)
        self._debug_pub = self.create_publisher(
            Image, self.get_parameter("debug_topic").value, 1)
        self._sub = self.create_subscription(
            Image, image_topic, self._on_image, qos_profile_sensor_data)

        self._last_debug_t = 0.0
        self._last_detected = None
        self.get_logger().info("cloud_detector_node listening on %s" % image_topic)

    def _params(self) -> DetectorParams:
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        return DetectorParams(
            h_min=int(g("h_min")), h_max=int(g("h_max")),
            s_min=int(g("s_min")), s_max=int(g("s_max")),
            v_min=int(g("v_min")), v_max=int(g("v_max")),
            min_area_frac=float(g("min_area_frac")),
            process_width=int(g("process_width")),
            blur_ksize=int(g("blur_ksize")),
            morph_ksize=int(g("morph_ksize")),
            poly_epsilon_frac=float(g("poly_epsilon_frac")),
            max_candidates=int(g("max_candidates")),
        )

    def _on_image(self, msg: Image) -> None:
        t0 = time.perf_counter()
        try:
            rgb = image_msg_to_rgb(msg)
        except ValueError as exc:
            self.get_logger().warn(str(exc), throttle_duration_sec=5.0)
            return

        det, _ = detect(rgb, self._params())
        proc_ms = (time.perf_counter() - t0) * 1000.0

        out = det.to_dict()
        out.update({
            "stamp": msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            "frame_id": msg.header.frame_id,
            "width": int(msg.width),
            "height": int(msg.height),
            "proc_ms": round(proc_ms, 2),
        })
        self._pub.publish(String(data=json.dumps(out)))

        if det.detected != self._last_detected:
            self._last_detected = det.detected
            self.get_logger().info(
                "cloud %s" % ("DETECTED (area %.1f%%)" % (det.area_frac * 100)
                              if det.detected else "cleared"))

        if self.get_parameter("publish_debug").value:
            now = time.monotonic()
            period = 1.0 / max(0.1, float(self.get_parameter("debug_rate_hz").value))
            if now - self._last_debug_t >= period:
                self._last_debug_t = now
                dbg = draw_debug(rgb, det)
                img = Image()
                img.header = msg.header
                img.height, img.width = dbg.shape[:2]
                img.encoding = "rgb8"
                img.step = img.width * 3
                img.data = dbg.tobytes()
                self._debug_pub.publish(img)


def main(args=None):
    rclpy.init(args=args)
    node = CloudDetectorNode()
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
