"""ROS 2 node controlling UR7e 2-DOF turret pointing and laser I/O."""

from __future__ import annotations

import threading
import time

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Vector3Stamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from ur_msgs.srv import SetIO

from sat_tracker.kinematics_utils import (
    UR_JOINT_NAMES,
    ControllerState,
    PointingConfig,
    PointingLimits,
    PointingStateMachine,
    TrajectoryCommand,
    extract_ordered_joints,
)
from sat_tracker.robotiq_gripper import (
    DEFAULT_ROBOTIQ_PORT,
    RobotiqConfig,
    RobotiqGripperClient,
    clamp_u8,
)


def _duration_from_sec(seconds: float) -> Duration:
    sec_total = max(0.0, float(seconds))
    sec_int = int(sec_total)
    nanosec = int(round((sec_total - sec_int) * 1e9))
    if nanosec >= 1_000_000_000:
        sec_int += 1
        nanosec -= 1_000_000_000
    return Duration(sec=sec_int, nanosec=nanosec)


class PointingControllerNode(Node):
    """Maps /sat_tracker/target_vector into UR7e trajectories and laser I/O."""

    def __init__(self) -> None:
        super().__init__("pointing_controller_node")

        # Fallback defaults (overridden by config/tracker_params.yaml)
        self.declare_parameter("base_yaw_offset_deg", 0.0)

        self.declare_parameter("az_min_deg", 310.0)
        self.declare_parameter("az_max_deg", 50.0)
        self.declare_parameter("el_min_deg", 20.0)
        self.declare_parameter("el_max_deg", 82.0)

        self.declare_parameter("pan_min_deg", -160.0)
        self.declare_parameter("pan_max_deg", 160.0)
        self.declare_parameter("tilt_min_deg", -85.0)
        self.declare_parameter("tilt_max_deg", 5.0)

        self.declare_parameter("watchdog_timeout_s", 1.5)
        self.declare_parameter("control_rate_hz", 20.0)
        self.declare_parameter("slew_max_joint_speed_deg_s", 25.0)
        self.declare_parameter("slew_settle_tolerance_deg", 1.0)
        self.declare_parameter("slew_switch_threshold_deg", 5.0)
        self.declare_parameter("tracking_replan_interval_s", 2.0)
        self.declare_parameter("tracking_horizon_s", 3.0)

        self.declare_parameter("dry_run_io", True)
        self.declare_parameter("laser_mode", "robotiq_socket")
        self.declare_parameter("laser_io_fun", 1)
        self.declare_parameter("laser_io_pin", 0)
        self.declare_parameter("gripper_host", "")
        self.declare_parameter("gripper_port", DEFAULT_ROBOTIQ_PORT)
        self.declare_parameter("gripper_release_pos", 100)
        self.declare_parameter("gripper_press_pos", 160)
        self.declare_parameter("gripper_force", 25)
        self.declare_parameter("gripper_speed", 150)
        self.declare_parameter("gripper_timeout_s", 0.5)

        self.declare_parameter(
            "trajectory_topic",
            "/scaled_joint_trajectory_controller/joint_trajectory",
        )
        self.declare_parameter(
            "set_io_service",
            "/io_and_status_controller/set_io",
        )

        # Read parameters
        limits = PointingLimits(
            az_min_deg=float(self.get_parameter("az_min_deg").value),
            az_max_deg=float(self.get_parameter("az_max_deg").value),
            el_min_deg=float(self.get_parameter("el_min_deg").value),
            el_max_deg=float(self.get_parameter("el_max_deg").value),
            pan_min_deg=float(self.get_parameter("pan_min_deg").value),
            pan_max_deg=float(self.get_parameter("pan_max_deg").value),
            tilt_min_deg=float(self.get_parameter("tilt_min_deg").value),
            tilt_max_deg=float(self.get_parameter("tilt_max_deg").value),
        )
        control_rate_hz = max(1.0, float(self.get_parameter("control_rate_hz").value))
        cfg = PointingConfig(
            base_yaw_offset_deg=float(self.get_parameter("base_yaw_offset_deg").value),
            limits=limits,
            watchdog_timeout_s=max(
                0.05, float(self.get_parameter("watchdog_timeout_s").value)
            ),
            control_rate_hz=control_rate_hz,
            slew_max_joint_speed_deg_s=float(
                self.get_parameter("slew_max_joint_speed_deg_s").value
            ),
            slew_settle_tolerance_deg=float(
                self.get_parameter("slew_settle_tolerance_deg").value
            ),
            slew_switch_threshold_deg=float(
                self.get_parameter("slew_switch_threshold_deg").value
            ),
            tracking_replan_interval_s=float(
                self.get_parameter("tracking_replan_interval_s").value
            ),
            tracking_horizon_s=float(
                self.get_parameter("tracking_horizon_s").value
            ),
        )

        self._dry_run_io = bool(self.get_parameter("dry_run_io").value)
        self._laser_mode = str(self.get_parameter("laser_mode").value).strip().lower()
        if self._laser_mode not in ("robotiq_socket", "set_io"):
            raise ValueError(
                f"Unsupported laser_mode={self._laser_mode!r}; expected 'robotiq_socket' or 'set_io'"
            )
        self._laser_io_fun = int(self.get_parameter("laser_io_fun").value)
        self._laser_io_pin = int(self.get_parameter("laser_io_pin").value)
        self._gripper_cfg = RobotiqConfig(
            host=str(self.get_parameter("gripper_host").value),
            port=int(self.get_parameter("gripper_port").value),
            release_pos=clamp_u8(int(self.get_parameter("gripper_release_pos").value)),
            press_pos=clamp_u8(int(self.get_parameter("gripper_press_pos").value)),
            force=clamp_u8(int(self.get_parameter("gripper_force").value)),
            speed=clamp_u8(int(self.get_parameter("gripper_speed").value)),
            timeout_s=max(0.1, float(self.get_parameter("gripper_timeout_s").value)),
        )
        trajectory_topic = str(self.get_parameter("trajectory_topic").value)
        set_io_service = str(self.get_parameter("set_io_service").value)

        self._lock = threading.Lock()
        self._sm = PointingStateMachine(cfg)
        self._last_published_state: ControllerState | None = None
        self._last_laser_on: bool | None = None
        self._last_clamp_warn_mono_s = 0.0
        self._last_io_warn_mono_s = 0.0

        # ROS interfaces
        self._state_pub = self.create_publisher(
            String, "/pointing_controller/state", 10
        )
        self._traj_pub = self.create_publisher(
            JointTrajectory, trajectory_topic, 10
        )
        self._set_io_client = (
            self.create_client(SetIO, set_io_service)
            if self._laser_mode == "set_io"
            else None
        )
        self._gripper_client = (
            RobotiqGripperClient(
                self._gripper_cfg,
                on_error=self._on_gripper_error,
            )
            if self._laser_mode == "robotiq_socket"
            else None
        )

        self._target_sub = self.create_subscription(
            Vector3Stamped,
            "/sat_tracker/target_vector",
            self._on_target_vector,
            10,
        )
        self._joint_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self._on_joint_states,
            10,
        )

        self._control_timer = self.create_timer(
            1.0 / control_rate_hz, self._on_control_timer
        )

        self.get_logger().info(
            f"pointing_controller_node ready: rate={control_rate_hz:.1f}Hz, "
            f"yaw_offset={cfg.base_yaw_offset_deg:.1f}deg, "
            f"pan=[{limits.pan_min_deg}, {limits.pan_max_deg}]deg, "
            f"tilt=[{limits.tilt_min_deg}, {limits.tilt_max_deg}]deg, "
            f"laser_mode={self._laser_mode}, dry_run_io={self._dry_run_io}"
        )

    def _on_target_vector(self, msg: Vector3Stamped) -> None:
        now_mono = time.monotonic()
        vec = (float(msg.vector.x), float(msg.vector.y), float(msg.vector.z))
        stamp_s = float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) * 1e-9
        msg_stamp_s = stamp_s if stamp_s > 0.0 else None
        with self._lock:
            self._sm.update_target_vector(vec, now_mono, msg_stamp_s=msg_stamp_s)

    def _on_joint_states(self, msg: JointState) -> None:
        ordered = extract_ordered_joints(msg.name, msg.position, UR_JOINT_NAMES)
        if ordered is None:
            return
        now_mono = time.monotonic()
        with self._lock:
            self._sm.update_joint_states(ordered, now_mono)

    def _on_control_timer(self) -> None:
        now_mono = time.monotonic()
        with self._lock:
            out = self._sm.step(now_mono)

        if out.state != self._last_published_state:
            self.get_logger().info(
                f"Pointing state: {out.state.value} ({out.reason})"
            )
            self._last_published_state = out.state

        state_msg = String()
        state_msg.data = out.state.value
        self._state_pub.publish(state_msg)

        if out.solution is not None and (
            out.solution.az_el_clamped or out.solution.joints_clamped
        ):
            if (now_mono - self._last_clamp_warn_mono_s) >= 5.0:
                self._last_clamp_warn_mono_s = now_mono
                self.get_logger().warning(
                    f"Target clamped for safety: az={out.solution.enu_az_deg:.1f}deg, "
                    f"el={out.solution.enu_el_deg:.1f}deg, "
                    f"az_el_clamped={out.solution.az_el_clamped}, "
                    f"joints_clamped={out.solution.joints_clamped}"
                )

        # Enforce laser OFF outside TRACKING, ON only in TRACKING
        self._apply_laser_state(out.laser_on, now_mono)

        if out.trajectory is not None:
            self._publish_trajectory(out.trajectory)

    def _publish_trajectory(self, cmd: TrajectoryCommand) -> None:
        msg = JointTrajectory()
        # Stamp = 0 tells scaled_joint_trajectory_controller to start immediately
        msg.header.stamp.sec = 0
        msg.header.stamp.nanosec = 0
        msg.joint_names = list(UR_JOINT_NAMES)

        points = []
        for waypoint in cmd.points:
            pt = JointTrajectoryPoint()
            pt.positions = list(waypoint.positions)
            pt.velocities = list(waypoint.velocities)
            pt.time_from_start = _duration_from_sec(waypoint.time_from_start_s)
            points.append(pt)
        msg.points = points

        self._traj_pub.publish(msg)

    def _on_gripper_error(self, message: str) -> None:
        now_mono = time.monotonic()
        if (now_mono - self._last_io_warn_mono_s) >= 5.0:
            self._last_io_warn_mono_s = now_mono
            self.get_logger().warning(message)

    def _apply_laser_state(self, laser_on: bool, now_mono: float) -> None:
        if laser_on == self._last_laser_on:
            return

        if self._dry_run_io:
            self._last_laser_on = laser_on
            if self._laser_mode == "robotiq_socket":
                pos = (
                    self._gripper_cfg.press_pos
                    if laser_on
                    else self._gripper_cfg.release_pos
                )
                detail = (
                    f"mode=robotiq_socket, pos={pos}, "
                    f"force={self._gripper_cfg.force}"
                )
            else:
                detail = f"mode=set_io, fun={self._laser_io_fun}, pin={self._laser_io_pin}"
            self.get_logger().info(
                f"Laser [DRY-RUN] -> {'ON' if laser_on else 'OFF'} ({detail})"
            )
            return

        if self._laser_mode == "robotiq_socket":
            assert self._gripper_client is not None
            if not self._gripper_client.host:
                if (now_mono - self._last_io_warn_mono_s) >= 5.0:
                    self._last_io_warn_mono_s = now_mono
                    self.get_logger().warning(
                        "Cannot actuate laser gripper: gripper_host is empty and "
                        "EE106_UR_ROBOT_IP is unset"
                    )
                return
            pos = (
                self._gripper_cfg.press_pos
                if laser_on
                else self._gripper_cfg.release_pos
            )
            self._last_laser_on = laser_on
            self._gripper_client.send_move_async(pos)
            self.get_logger().info(
                f"Laser (gripper) -> {'ON' if laser_on else 'OFF'} "
                f"(pos={pos}, force={self._gripper_cfg.force})"
            )
            return

        assert self._set_io_client is not None
        if not self._set_io_client.service_is_ready():
            if (now_mono - self._last_io_warn_mono_s) >= 5.0:
                self._last_io_warn_mono_s = now_mono
                self.get_logger().warning(
                    "SetIO service not ready; cannot switch laser "
                    f"to {'ON' if laser_on else 'OFF'}"
                )
            return

        req = SetIO.Request()
        req.fun = int(self._laser_io_fun)
        req.pin = int(self._laser_io_pin)
        req.state = 1.0 if laser_on else 0.0

        self._last_laser_on = laser_on
        future = self._set_io_client.call_async(req)
        future.add_done_callback(
            lambda fut, desired=laser_on: self._on_set_io_done(fut, desired)
        )

    def _on_set_io_done(self, future, desired_on: bool) -> None:
        try:
            resp = future.result()
        except Exception as exc:  # pragma: no cover - defensive ROS guard
            self.get_logger().error(f"SetIO call failed: {exc}")
            self._last_laser_on = None
            return

        if not resp.success:
            self.get_logger().warning(
                f"SetIO rejected request for laser {'ON' if desired_on else 'OFF'}"
            )
            self._last_laser_on = None
        else:
            self.get_logger().info(f"Laser -> {'ON' if desired_on else 'OFF'}")

    def shutdown_laser(self) -> None:
        """Best-effort laser shutoff (and gripper release) when the node shuts down."""
        try:
            if self._dry_run_io:
                if self._last_laser_on:
                    self.get_logger().info("Laser [DRY-RUN] -> OFF (shutdown)")
                self._last_laser_on = False
                return

            if self._laser_mode == "robotiq_socket":
                if self._gripper_client is not None and self._gripper_client.host:
                    self._gripper_client.send_move_sync(self._gripper_cfg.release_pos)
                    self.get_logger().info(
                        f"Laser (gripper) -> OFF (shutdown release pos={self._gripper_cfg.release_pos})"
                    )
                self._last_laser_on = False
                return

            if self._set_io_client is not None and self._set_io_client.service_is_ready():
                req = SetIO.Request()
                req.fun = int(self._laser_io_fun)
                req.pin = int(self._laser_io_pin)
                req.state = 0.0
                future = self._set_io_client.call_async(req)
                self._last_laser_on = False
                if rclpy.ok():
                    try:
                        rclpy.spin_until_future_complete(self, future, timeout_sec=0.3)
                    except Exception:  # pragma: no cover - best-effort shutdown guard
                        pass
        finally:
            if self._gripper_client is not None:
                self._gripper_client.close()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PointingControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_laser()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
