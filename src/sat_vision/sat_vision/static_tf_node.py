#!/usr/bin/env python3
"""Publish the fixed camera and laser mounts on the UR7e flange as static TF.

    tool0 --> camera_link    (realsense2_camera then continues camera_link --> camera_color_optical_frame)
    tool0 --> laser_link     (the beam leaves laser_link's origin along its +Z axis)

tool0 is the UR flange frame: +Z points straight out of the flange. In ur_description it has the
same origin and orientation as wrist_3_link, so offsets measured from the flange centre work for
either. sat_tracker's turret IK aims tool0 +Z at the satellite, so with zero laser offsets the
beam is exactly what the tracker is steering.

camera_link uses the ROS body convention (+X forward out of the lens, +Y left, +Z up). The camera
faces the same way as the flange, so the base mount rotation takes camera +X onto tool0 +Z
(pitch -90 deg about Y). The roll/pitch/yaw parameters are small corrections applied on top, in
camera_link's own axes: roll spins the image about the view axis, pitch tilts the view up/down,
yaw turns it left/right.

All numeric values are PLACEHOLDERS to be tuned on the robot (see config/vision_params.yaml).
"""
import math

import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from tf2_ros import StaticTransformBroadcaster

from sat_vision.obstruction_geometry import matrix_to_quaternion, rpy_to_matrix

# camera_link +X (forward) -> tool0 +Z (out of the flange).
_CAMERA_MOUNT = rpy_to_matrix(0.0, -math.pi / 2.0, 0.0)


class StaticTfNode(Node):
    def __init__(self):
        super().__init__("static_tf_node")

        self.declare_parameter("parent_frame", "tool0")
        self.declare_parameter("camera_frame", "camera_link")
        self.declare_parameter("camera_xyz_m", [0.0, 0.0, 0.0])
        self.declare_parameter("camera_roll_deg", 0.0)
        self.declare_parameter("camera_pitch_deg", 0.0)
        self.declare_parameter("camera_yaw_deg", 0.0)
        self.declare_parameter("publish_laser_frame", True)
        self.declare_parameter("laser_frame", "laser_link")
        self.declare_parameter("laser_xyz_m", [0.0, 0.0, 0.0])
        self.declare_parameter("laser_roll_deg", 0.0)
        self.declare_parameter("laser_pitch_deg", 0.0)
        self.declare_parameter("laser_yaw_deg", 0.0)

        parent = self.get_parameter("parent_frame").value
        transforms = []

        cam_correction = rpy_to_matrix(*(math.radians(self._float(f"camera_{a}_deg"))
                                         for a in ("roll", "pitch", "yaw")))
        transforms.append(self._make(
            parent,
            self.get_parameter("camera_frame").value,
            self._xyz("camera_xyz_m"),
            _CAMERA_MOUNT @ cam_correction,
        ))

        if self.get_parameter("publish_laser_frame").value:
            transforms.append(self._make(
                parent,
                self.get_parameter("laser_frame").value,
                self._xyz("laser_xyz_m"),
                rpy_to_matrix(*(math.radians(self._float(f"laser_{a}_deg"))
                                for a in ("roll", "pitch", "yaw"))),
            ))

        # Static transforms are latched: sending once is enough for every current and
        # future listener, so no timer is needed.
        self._broadcaster = StaticTransformBroadcaster(self)
        self._broadcaster.sendTransform(transforms)

        for t in transforms:
            tr, q = t.transform.translation, t.transform.rotation
            self.get_logger().info(
                f"Static TF {t.header.frame_id} -> {t.child_frame_id}: "
                f"xyz=({tr.x:.4f}, {tr.y:.4f}, {tr.z:.4f}) "
                f"quat_xyzw=({q.x:.4f}, {q.y:.4f}, {q.z:.4f}, {q.w:.4f})"
            )

    def _float(self, name):
        return float(self.get_parameter(name).value)

    def _xyz(self, name):
        xyz = [float(v) for v in self.get_parameter(name).value]
        if len(xyz) != 3:
            raise ValueError(f"{name} must have exactly 3 values, got {xyz}")
        return xyz

    def _make(self, parent, child, xyz, rotation):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = parent
        t.child_frame_id = child
        t.transform.translation.x, t.transform.translation.y, t.transform.translation.z = xyz
        qx, qy, qz, qw = matrix_to_quaternion(rotation)
        t.transform.rotation.x = qx
        t.transform.rotation.y = qy
        t.transform.rotation.z = qz
        t.transform.rotation.w = qw
        return t


def main(args=None):
    rclpy.init(args=args)
    node = StaticTfNode()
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
