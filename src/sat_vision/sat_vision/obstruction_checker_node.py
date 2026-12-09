"""ROS 2 node: decide whether the laser beam is blocked, and ask sat_tracker to switch if so.

For each obstacle estimate from depth_processor_node:
  1. Gate:      ignore it unless /pointing_controller/state is TRACKING (laser on, beam steady).
  2. Transform: look up base_link <- camera frame at the *image's* timestamp and move the 3D
                polygon into base_link (step 5).
  3. Laser ray: look up base_link <- laser_link at the same timestamp; the beam is that frame's
                origin and +Z axis (step 6).
  4. Test:      ray vs. polygon intersection, with a safety margin (step 7).
  5. Confirm:   require N consecutive hits, then call /sat_tracker/obstruct_target (step 8).
                sat_tracker blacklists the satellite and enforces its own cooldown.

Subscribes
  /sky_vision/obstacle_3d       std_msgs/String JSON from depth_processor_node
  /pointing_controller/state    std_msgs/String (IDLE | SLEWING | TRACKING | FAULT)
Publishes
  /sky_vision/obstruction           std_msgs/String JSON status on every timer tick; its "reason"
                                    says what happened (no_obstacle, waiting_for_tf, clear, hit...)
  /sky_vision/obstruction_markers   visualization_msgs/MarkerArray in base_link: the beam (always,
                                    from the latest laser pose), plus the polygon and hit point
Calls
  /sat_tracker/obstruct_target  std_srvs/Trigger

TF lookups never block: an obstacle whose transforms have not arrived yet is retried on the
next timer tick until it is older than max_obstacle_age_s.
"""
import json

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from .obstruction_geometry import PolygonObstacle, transform_from_quaternion

def transform_msg_to_matrix(tf_msg) -> np.ndarray:
    t = tf_msg.transform.translation
    q = tf_msg.transform.rotation
    return transform_from_quaternion([t.x, t.y, t.z], [q.x, q.y, q.z, q.w])


class ObstructionCheckerNode(Node):
    def __init__(self):
        super().__init__("obstruction_checker_node")

        self.declare_parameter("obstacle_topic", "/sky_vision/obstacle_3d")
        self.declare_parameter("state_topic", "/pointing_controller/state")
        self.declare_parameter("obstruct_service", "/sat_tracker/obstruct_target")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("laser_frame", "laser_link")
        self.declare_parameter("check_rate_hz", 20.0)
        self.declare_parameter("hit_margin_m", 0.02)
        self.declare_parameter("max_range_m", 10.0)
        self.declare_parameter("hits_to_confirm", 1)
        self.declare_parameter("max_hit_gap_s", 0.5)
        self.declare_parameter("max_obstacle_age_s", 1.0)
        self.declare_parameter("trigger_holdoff_s", 3.0)
        self.declare_parameter("require_tracking", True)
        self.declare_parameter("publish_markers", True)
        self.declare_parameter("beam_marker_length_m", 3.0)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.create_subscription(
            String, self.get_parameter("obstacle_topic").value, self._on_obstacle, 10)
        self.create_subscription(
            String, self.get_parameter("state_topic").value, self._on_state, 10)
        self.status_pub = self.create_publisher(String, "/sky_vision/obstruction", 10)
        self.marker_pub = self.create_publisher(
            MarkerArray, "/sky_vision/obstruction_markers", 5)
        self.client = self.create_client(Trigger, self.get_parameter("obstruct_service").value)

        self.controller_state = None
        self.pending = None            # latest obstacle not yet evaluated
        self.consecutive_hits = 0
        self.last_hit_stamp_s = None
        self.holdoff_until = None      # rclpy Time; no new triggers before this
        self.call_in_flight = False
        self.last_tf_error = None      # most recent TF failure, reported if an obstacle is dropped

        period = 1.0 / max(1.0, float(self.get_parameter("check_rate_hz").value))
        self.create_timer(period, self._tick)
        self.get_logger().info(
            "Obstruction checker: beam = %s +Z, checked in %s"
            % (self.get_parameter("laser_frame").value, self.get_parameter("target_frame").value))

    # ------------------------------------------------------------------ inputs

    def _on_state(self, msg: String) -> None:
        if msg.data != self.controller_state:
            self.controller_state = msg.data
            self._reset_hits()

    def _on_obstacle(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            # Same clock type as the node clock (ROS_TIME), or comparing it to now() raises.
            # rclpy's Time() defaults to SYSTEM_TIME.
            stamp = Time(seconds=int(data["stamp"]["sec"]),
                         nanoseconds=int(data["stamp"]["nanosec"]),
                         clock_type=self.get_clock().clock_type)
            obstacle = PolygonObstacle(
                vertices=np.asarray(data["vertices_xyz_m"], dtype=float),
                normal=np.asarray(data["plane_normal"], dtype=float),
            )
            frame_id = str(data["frame_id"])
        except (KeyError, TypeError, ValueError) as exc:
            self.get_logger().warning(f"Bad obstacle message: {exc}", throttle_duration_sec=5.0)
            return
        self.pending = {"stamp": stamp, "frame_id": frame_id, "obstacle": obstacle}

    # ------------------------------------------------------------------ main loop

    def _lookup(self, target: str, source: str, stamp: Time) -> np.ndarray:
        """TF lookup as a 4x4 matrix. Never blocks; raises TransformException if unavailable."""
        return transform_msg_to_matrix(self.tf_buffer.lookup_transform(target, source, stamp))

    def _tick(self) -> None:
        now = self.get_clock().now()
        target = self.get_parameter("target_frame").value
        laser = self.get_parameter("laser_frame").value

        # Latest laser pose, used to draw the beam even when there is no obstacle to check.
        try:
            T_laser_latest = self._lookup(target, laser, Time())
        except TransformException as exc:
            T_laser_latest = None
            self.get_logger().warning(
                f"Cannot look up {target} -> {laser}: {exc}", throttle_duration_sec=5.0)

        if self.pending is None:
            if (
                self.last_hit_stamp_s is not None
                and (now.nanoseconds * 1e-9 - self.last_hit_stamp_s)
                > float(self.get_parameter("max_hit_gap_s").value)
            ):
                self._reset_hits()
            self._publish("no_obstacle", now, T_laser_latest)
            return

        stamp = self.pending["stamp"]
        age_s = (now - stamp).nanoseconds * 1e-9
        max_age_s = float(self.get_parameter("max_obstacle_age_s").value)
        if age_s > max_age_s:
            reason = (f"obstacle_dropped: {age_s:.2f}s old (> max_obstacle_age_s); "
                      f"last TF error: {self.last_tf_error}")
            self.get_logger().warning(reason, throttle_duration_sec=5.0)
            self.pending = None
            self._publish(reason, now, T_laser_latest)
            return

        try:
            # Both lookups at the image timestamp so the arm pose matches what the camera saw.
            T_base_cam = self._lookup(target, self.pending["frame_id"], stamp)
            T_base_laser = self._lookup(target, laser, stamp)
        except TransformException as exc:
            # Often just "not arrived yet" for the newest joint_states; retry next tick.
            self.last_tf_error = str(exc)
            self.get_logger().warning(
                f"Waiting for TF at image time: {exc}", throttle_duration_sec=2.0)
            self._publish(f"waiting_for_tf: {exc}", now, T_laser_latest)
            return

        self.last_tf_error = None
        pending, self.pending = self.pending, None
        obstacle_base = pending["obstacle"].transformed(T_base_cam)        # step 5
        beam_origin = T_base_laser[:3, 3]                                   # step 6
        beam_dir = T_base_laser[:3, 2]
        hit = obstacle_base.ray_hit(                                        # step 7
            beam_origin, beam_dir,
            margin_m=float(self.get_parameter("hit_margin_m").value),
            max_range_m=float(self.get_parameter("max_range_m").value),
        )
        self._update_and_maybe_trigger(hit, stamp, now)                    # step 8
        self._publish("hit" if hit else "clear", stamp, T_base_laser, hit, obstacle_base)

    def _update_and_maybe_trigger(self, hit, stamp: Time, now: Time) -> None:
        tracking = self.controller_state == "TRACKING"
        counts = hit is not None and (tracking or not self.get_parameter("require_tracking").value)
        if not counts:
            self._reset_hits()
            return

        stamp_s = stamp.nanoseconds * 1e-9
        max_gap = float(self.get_parameter("max_hit_gap_s").value)
        if self.last_hit_stamp_s is not None and stamp_s - self.last_hit_stamp_s > max_gap:
            self.consecutive_hits = 0
        self.consecutive_hits += 1
        self.last_hit_stamp_s = stamp_s

        if self.consecutive_hits < int(self.get_parameter("hits_to_confirm").value):
            return
        if self.call_in_flight or (self.holdoff_until is not None and now < self.holdoff_until):
            return
        if not self.client.service_is_ready():
            self.get_logger().warning(
                "Obstruction confirmed but %s is not available"
                % self.get_parameter("obstruct_service").value, throttle_duration_sec=2.0)
            return

        self.get_logger().info(
            f"Beam OBSTRUCTED ({self.consecutive_hits} hits, "
            f"{hit.distance_m:.2f} m from laser): requesting a new satellite")
        self.call_in_flight = True
        self.holdoff_until = now + Duration(
            seconds=float(self.get_parameter("trigger_holdoff_s").value))
        self._reset_hits()
        self.client.call_async(Trigger.Request()).add_done_callback(self._on_trigger_done)

    def _on_trigger_done(self, future) -> None:
        self.call_in_flight = False
        try:
            resp = future.result()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"obstruct_target call failed: {exc}")
            return
        log = self.get_logger().info if resp.success else self.get_logger().warning
        log(f"obstruct_target -> success={resp.success}: {resp.message}")

    def _reset_hits(self) -> None:
        self.consecutive_hits = 0
        self.last_hit_stamp_s = None

    # ------------------------------------------------------------------ outputs

    def _publish(self, reason: str, stamp: Time, T_base_laser, hit=None, obstacle=None) -> None:
        """Publish status (every tick) and RViz markers.

        reason: no_obstacle | waiting_for_tf: ... | obstacle_dropped: ... | clear | hit
        T_base_laser: laser pose in target_frame (None if TF is unavailable: no beam drawn).
        hit / obstacle: only set when an obstacle was actually evaluated.
        """
        sec, nanosec = stamp.seconds_nanoseconds()
        status = {
            "stamp": {"sec": sec, "nanosec": nanosec},
            "reason": reason,
            "controller_state": self.controller_state,
            "obstacle_evaluated": obstacle is not None,
            "beam_hits_obstacle": hit is not None,
            "inside_polygon": bool(hit.inside) if hit else False,
            "distance_m": round(hit.distance_m, 4) if hit else None,
            "edge_distance_m": round(hit.edge_distance_m, 4) if hit else None,
            "consecutive_hits": self.consecutive_hits,
            "trigger_pending": self.call_in_flight,
        }
        self.status_pub.publish(String(data=json.dumps(status)))

        if not self.get_parameter("publish_markers").value:
            return
        frame = self.get_parameter("target_frame").value
        tracking = self.controller_state == "TRACKING"
        if hit is None:
            color = (0.1, 0.9, 0.1)                    # green: clear / nothing to check
        elif tracking:
            color = (1.0, 0.1, 0.1)                    # red: blocked while tracking
        else:
            color = (1.0, 0.7, 0.0)                    # orange: would block, but not tracking

        markers = []
        if T_base_laser is not None:
            origin = T_base_laser[:3, 3]
            direction = T_base_laser[:3, 2]            # beam = laser_link +Z
            length = (hit.distance_m if hit
                      else float(self.get_parameter("beam_marker_length_m").value))
            end = origin + direction / np.linalg.norm(direction) * length
            beam = self._marker(frame, stamp, "beam", Marker.LINE_LIST, color, 0.01)
            beam.points = [self._pt(origin), self._pt(end)]
            markers.append(beam)
        if obstacle is not None:
            outline = self._marker(frame, stamp, "obstacle", Marker.LINE_STRIP,
                                   (0.0, 0.8, 1.0), 0.01)
            verts = list(obstacle.vertices) + [obstacle.vertices[0]]
            outline.points = [self._pt(p) for p in verts]
            markers.append(outline)
        if hit is not None:
            dot = self._marker(frame, stamp, "hit", Marker.SPHERE, color, 0.04)
            dot.pose.position = self._pt(hit.point)
            dot.scale.y = dot.scale.z = 0.04
            markers.append(dot)
        else:
            # Clear an old hit sphere.
            dot = self._marker(frame, stamp, "hit", Marker.SPHERE, color, 0.04)
            dot.action = Marker.DELETE
            markers.append(dot)
        self.marker_pub.publish(MarkerArray(markers=markers))

    @staticmethod
    def _pt(p) -> Point:
        return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))

    @staticmethod
    def _marker(frame, stamp: Time, ns, mtype, rgb, width) -> Marker:
        m = Marker()
        m.header.frame_id = frame
        m.header.stamp = stamp.to_msg()
        m.ns = ns
        m.id = 0
        m.type = mtype
        m.action = Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x = width
        m.color.r, m.color.g, m.color.b = rgb
        m.color.a = 1.0
        m.lifetime = Duration(seconds=1.0).to_msg()
        return m


def main(args=None):
    rclpy.init(args=args)
    node = ObstructionCheckerNode()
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
