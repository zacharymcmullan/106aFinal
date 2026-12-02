"""Pure-Python, ROS-free UR7e 2-DOF Alt-Az turret kinematics and pointing state machine."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

from sat_tracker.satellite_selector import enu_from_az_el

UR_JOINT_NAMES: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)

# Elevated turret posture for unused joints (shoulder_lift, elbow, wrist_2, wrist_3)
# Keeps upper arm vertical (+Z), forearm forward (+X), and wrist_1 pitching tool0 +Z upward.
DEFAULT_ELEVATED_POSTURE_RAD: tuple[float, float, float, float] = (
    -math.pi / 2.0,
    math.pi / 2.0,
    math.pi / 2.0,
    0.0,
)


class ControllerState(str, Enum):
    """Operational states for pointing_controller_node."""

    IDLE = "IDLE"
    SLEWING = "SLEWING"
    TRACKING = "TRACKING"
    FAULT = "FAULT"


@dataclass(frozen=True)
class PointingLimits:
    """Independent Az/El workspace limits and conservative UR7e joint limits."""

    az_min_deg: float = 310.0
    az_max_deg: float = 50.0
    el_min_deg: float = 20.0
    el_max_deg: float = 82.0
    pan_min_deg: float = -160.0
    pan_max_deg: float = 160.0
    tilt_min_deg: float = -85.0
    tilt_max_deg: float = 5.0

    def __post_init__(self) -> None:
        if self.el_min_deg > self.el_max_deg:
            raise ValueError("el_min_deg must be <= el_max_deg")
        if self.el_min_deg < -90.0 or self.el_max_deg > 90.0:
            raise ValueError("el bounds must lie within [-90, 90] deg")
        if self.pan_min_deg > self.pan_max_deg:
            raise ValueError("pan_min_deg must be <= pan_max_deg")
        if self.tilt_min_deg > self.tilt_max_deg:
            raise ValueError("tilt_min_deg must be <= tilt_max_deg")


@dataclass(frozen=True)
class PointingConfig:
    """Kinematics, watchdog, and motion tuning for pointing_controller_node."""

    base_yaw_offset_deg: float = 0.0
    limits: PointingLimits = field(default_factory=PointingLimits)
    watchdog_timeout_s: float = 1.5
    control_rate_hz: float = 20.0
    slew_max_joint_speed_deg_s: float = 45.0
    max_target_angular_speed_deg_s: float = 15.0
    slew_settle_tolerance_deg: float = 1.0
    slew_switch_threshold_deg: float = 5.0
    slew_interrupt_threshold_deg: float = 15.0
    slew_stall_timeout_s: float = 0.5
    min_slew_duration_s: float = 0.25
    tracking_replan_interval_s: float = 2.0
    tracking_horizon_s: float = 3.0
    tracking_step_s: float = 0.5
    tracking_replan_error_deg: float = 1.5
    velocity_smoothing_alpha: float = 0.25


@dataclass(frozen=True)
class TurretSolution:
    """Result of solving 2-DOF Alt-Az turret joint targets for an ENU vector."""

    joint_positions: tuple[float, float, float, float, float, float]
    pan_rad: float
    tilt_rad: float
    enu_az_deg: float
    enu_el_deg: float
    az_el_clamped: bool
    joints_clamped: bool


@dataclass(frozen=True)
class TrajectoryPoint:
    """Single waypoint inside a TrajectoryCommand."""

    positions: tuple[float, float, float, float, float, float]
    velocities: tuple[float, float, float, float, float, float]
    time_from_start_s: float


@dataclass(frozen=True)
class TrajectoryCommand:
    """Pure-Python representation of a multi-point JointTrajectory."""

    points: tuple[TrajectoryPoint, ...]


@dataclass(frozen=True)
class ControllerTickOutput:
    """Output of a single PointingStateMachine step."""

    state: ControllerState
    laser_on: bool
    trajectory: TrajectoryCommand | None
    solution: TurretSolution | None
    reason: str


def _wrap_pi(angle_rad: float) -> float:
    return math.atan2(math.sin(angle_rad), math.cos(angle_rad))


def _angular_diff_deg(a_deg: float, b_deg: float) -> float:
    return ((a_deg - b_deg + 180.0) % 360.0) - 180.0


def az_el_from_enu(v_enu: Sequence[float]) -> tuple[float, float] | None:
    """Convert a non-zero ENU vector to (az_deg [0, 360), el_deg [-90, 90])."""
    e, n, u = float(v_enu[0]), float(v_enu[1]), float(v_enu[2])
    norm = math.sqrt(e * e + n * n + u * u)
    if norm < 1e-6 or not math.isfinite(norm):
        return None
    en, nn, un = e / norm, n / norm, u / norm
    az_deg = math.degrees(math.atan2(en, nn)) % 360.0
    el_deg = math.degrees(math.asin(max(-1.0, min(1.0, un))))
    return az_deg, el_deg


def clamp_az_el(
    az_deg: float, el_deg: float, limits: PointingLimits, eps_deg: float = 1e-9
) -> tuple[float, float, bool]:
    """Clamp (az_deg, el_deg) into PointingLimits, supporting 360/0 wraparound."""
    clamped = False
    el = el_deg
    if el < limits.el_min_deg:
        if (limits.el_min_deg - el) > eps_deg:
            clamped = True
        el = limits.el_min_deg
    elif el > limits.el_max_deg:
        if (el - limits.el_max_deg) > eps_deg:
            clamped = True
        el = limits.el_max_deg

    az = az_deg % 360.0
    if (limits.az_max_deg - limits.az_min_deg) >= 360.0:
        return az, el, clamped

    az_min = limits.az_min_deg % 360.0
    az_max = limits.az_max_deg % 360.0
    if az_min <= az_max:
        in_az = az_min <= az <= az_max
    else:
        in_az = az >= az_min or az <= az_max

    if not in_az:
        d_min = abs(_angular_diff_deg(az, az_min))
        d_max = abs(_angular_diff_deg(az, az_max))
        if min(d_min, d_max) > eps_deg:
            clamped = True
        az = az_min if d_min <= d_max else az_max

    return az, el, clamped


def enu_to_base_link(
    v_enu: Sequence[float], base_yaw_offset_deg: float
) -> tuple[float, float, float]:
    """Rotate unit ENU vector into UR7e base_link using base_yaw_offset_deg.

    Convention: base_yaw_offset_deg is the CCW yaw angle of UR7e base_link +X
    measured from ENU +X (East) toward ENU +Y (North). For example, if +X_base
    faces North, base_yaw_offset_deg = 90.0.
    """
    yaw = math.radians(base_yaw_offset_deg)
    c = math.cos(yaw)
    s = math.sin(yaw)
    e, n, u = float(v_enu[0]), float(v_enu[1]), float(v_enu[2])
    xb = c * e + s * n
    yb = -s * e + c * n
    zb = u
    norm = math.sqrt(xb * xb + yb * yb + zb * zb)
    if norm <= 0.0:
        return (0.0, 0.0, 0.0)
    return (xb / norm, yb / norm, zb / norm)


def select_nearest_pan_rad(
    raw_pan_rad: float,
    current_pan_rad: float | None,
    pan_min_rad: float,
    pan_max_rad: float,
) -> tuple[float, bool]:
    """Choose equivalent pan angle within [pan_min_rad, pan_max_rad] nearest current_pan."""
    base = _wrap_pi(raw_pan_rad)
    candidates: list[float] = []
    for k in (-1, 0, 1):
        cand = base + 2.0 * math.pi * k
        if pan_min_rad - 1e-9 <= cand <= pan_max_rad + 1e-9:
            candidates.append(max(pan_min_rad, min(pan_max_rad, cand)))

    if candidates:
        ref = 0.0 if current_pan_rad is None else current_pan_rad
        best = min(candidates, key=lambda c: abs(c - ref))
        return best, False

    # Target falls inside cable-keepout deadzone: clamp to nearest angular boundary
    d_min = abs(_wrap_pi(base - pan_min_rad))
    d_max = abs(_wrap_pi(base - pan_max_rad))
    if abs(d_min - d_max) < 1e-9 and current_pan_rad is not None:
        chosen = (
            pan_min_rad
            if abs(pan_min_rad - current_pan_rad) <= abs(pan_max_rad - current_pan_rad)
            else pan_max_rad
        )
    else:
        chosen = pan_min_rad if d_min <= d_max else pan_max_rad
    return chosen, True


def solve_turret_ik(
    v_enu: Sequence[float],
    base_yaw_offset_deg: float,
    limits: PointingLimits,
    current_pan_rad: float | None = None,
    elevated_posture_rad: tuple[float, float, float, float] = DEFAULT_ELEVATED_POSTURE_RAD,
) -> TurretSolution | None:
    """Map an ENU pointing vector to clamped 6-DOF UR7e turret joint positions."""
    az_el = az_el_from_enu(v_enu)
    if az_el is None:
        return None

    az_deg, el_deg = az_el
    clamped_az, clamped_el, az_el_clamped = clamp_az_el(az_deg, el_deg, limits)
    v_enu_safe = enu_from_az_el(clamped_az, clamped_el)
    v_base = enu_to_base_link(v_enu_safe, base_yaw_offset_deg)

    raw_pan_rad = math.atan2(v_base[1], v_base[0])
    horiz = math.hypot(v_base[0], v_base[1])
    el_base_rad = math.atan2(v_base[2], horiz)
    raw_tilt_rad = -el_base_rad

    pan_min_rad = math.radians(limits.pan_min_deg)
    pan_max_rad = math.radians(limits.pan_max_deg)
    tilt_min_rad = math.radians(limits.tilt_min_deg)
    tilt_max_rad = math.radians(limits.tilt_max_deg)

    pan_rad, pan_clamped = select_nearest_pan_rad(
        raw_pan_rad, current_pan_rad, pan_min_rad, pan_max_rad
    )

    tilt_clamped = False
    tilt_rad = raw_tilt_rad
    if tilt_rad < tilt_min_rad:
        tilt_rad = tilt_min_rad
        tilt_clamped = True
    elif tilt_rad > tilt_max_rad:
        tilt_rad = tilt_max_rad
        tilt_clamped = True

    lift_rad, elbow_rad, w2_rad, w3_rad = elevated_posture_rad
    joints = (pan_rad, lift_rad, elbow_rad, tilt_rad, w2_rad, w3_rad)
    return TurretSolution(
        joint_positions=joints,
        pan_rad=pan_rad,
        tilt_rad=tilt_rad,
        enu_az_deg=clamped_az,
        enu_el_deg=clamped_el,
        az_el_clamped=az_el_clamped,
        joints_clamped=pan_clamped or tilt_clamped,
    )


def max_joint_error_deg(q_a: Sequence[float], q_b: Sequence[float]) -> float:
    """Return the maximum absolute per-joint difference in degrees."""
    return math.degrees(max(abs(a - b) for a, b in zip(q_a, q_b)))


def compute_slew_duration_s(
    q_current: Sequence[float],
    q_target: Sequence[float],
    max_speed_deg_s: float,
    min_duration_s: float = 0.25,
) -> float:
    """Compute a speed-limited trajectory duration from current to target joints."""
    max_err_deg = max_joint_error_deg(q_current, q_target)
    speed = max(1.0, float(max_speed_deg_s))
    return max(float(min_duration_s), max_err_deg / speed)


def extract_ordered_joints(
    names: Sequence[str],
    positions: Sequence[float],
    joint_order: Sequence[str] = UR_JOINT_NAMES,
) -> tuple[float, float, float, float, float, float] | None:
    """Reorder a JointState name/position pair into UR_JOINT_NAMES order."""
    if len(names) != len(positions):
        return None
    mapping: Mapping[str, float] = {n: float(p) for n, p in zip(names, positions)}
    try:
        ordered = tuple(mapping[name] for name in joint_order)
    except KeyError:
        return None
    if len(ordered) != 6:
        return None
    return (ordered[0], ordered[1], ordered[2], ordered[3], ordered[4], ordered[5])


def ur7e_tool0_z_in_base(q: Sequence[float]) -> tuple[float, float, float]:
    """Exact UR5e/UR7e forward kinematics for tool0 +Z unit axis in base_link."""
    d = (0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996)
    a = (0.0, -0.425, -0.3922, 0.0, 0.0, 0.0)
    alpha = (math.pi / 2.0, 0.0, 0.0, math.pi / 2.0, -math.pi / 2.0, 0.0)

    # base_link -> base_link_inertia has R_z(pi)
    r = [
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    for qi, _di, _ai, ali in zip(q, d, a, alpha):
        ct, st = math.cos(qi), math.sin(qi)
        ca, sa = math.cos(ali), math.sin(ali)
        step = [
            [ct, -st * ca, st * sa],
            [st, ct * ca, -ct * sa],
            [0.0, sa, ca],
        ]
        nxt = [[0.0, 0.0, 0.0] for _ in range(3)]
        for i in range(3):
            for j in range(3):
                nxt[i][j] = r[i][0] * step[0][j] + r[i][1] * step[1][j] + r[i][2] * step[2][j]
        r = nxt
    return (r[0][2], r[1][2], r[2][2])


def rodrigues_rotate(
    v: Sequence[float], omega_rad_s: Sequence[float], dt_s: float
) -> tuple[float, float, float]:
    """Rotate unit vector v around angular velocity vector omega_rad_s over dt_s."""
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    wx, wy, wz = float(omega_rad_s[0]), float(omega_rad_s[1]), float(omega_rad_s[2])
    speed = math.sqrt(wx * wx + wy * wy + wz * wz)
    if speed < 1e-9 or dt_s <= 0.0:
        return (vx, vy, vz)
    phi = speed * dt_s
    kx, ky, kz = wx / speed, wy / speed, wz / speed
    c = math.cos(phi)
    s = math.sin(phi)
    k_dot_v = kx * vx + ky * vy + kz * vz
    cx = ky * vz - kz * vy
    cy = kz * vx - kx * vz
    cz = kx * vy - ky * vx
    rx = vx * c + cx * s + kx * k_dot_v * (1.0 - c)
    ry = vy * c + cy * s + ky * k_dot_v * (1.0 - c)
    rz = vz * c + cz * s + kz * k_dot_v * (1.0 - c)
    norm = math.sqrt(rx * rx + ry * ry + rz * rz)
    if norm <= 0.0:
        return (vx, vy, vz)
    return (rx / norm, ry / norm, rz / norm)


@dataclass
class PointingStateMachine:
    """State machine managing IDLE / SLEWING / TRACKING / FAULT and laser gating."""

    config: PointingConfig
    state: ControllerState = ControllerState.IDLE
    _last_joint_positions: tuple[float, float, float, float, float, float] | None = None
    _last_joint_mono_s: float | None = None
    _last_target_enu: tuple[float, float, float] | None = None
    _last_target_mono_s: float | None = None
    _last_target_sample_s: float | None = None
    _last_target_seq: int = 0
    _last_processed_target_seq: int = 0
    _prev_target_unit_enu: tuple[float, float, float] | None = None
    _prev_target_unit_sample_s: float | None = None
    _filtered_omega_enu: tuple[float, float, float] = (0.0, 0.0, 0.0)
    _active_slew_deadline_mono_s: float | None = None
    _active_slew_target: tuple[float, float, float, float, float, float] | None = None
    _slew_motion_ref_joints: tuple[float, float, float, float, float, float] | None = None
    _slew_motion_ref_mono_s: float | None = None
    _last_track_cmd_mono_s: float | None = None

    def update_joint_states(
        self,
        positions: tuple[float, float, float, float, float, float],
        now_mono_s: float,
    ) -> None:
        self._last_joint_positions = positions
        self._last_joint_mono_s = now_mono_s

    def update_target_vector(
        self,
        v_enu: tuple[float, float, float],
        now_mono_s: float,
        msg_stamp_s: float | None = None,
    ) -> None:
        self._last_target_enu = v_enu
        self._last_target_mono_s = now_mono_s
        self._last_target_sample_s = (
            msg_stamp_s if msg_stamp_s is not None else now_mono_s
        )
        self._last_target_seq += 1

    def _reset_motion_history(self) -> None:
        self._prev_target_unit_enu = None
        self._prev_target_unit_sample_s = None
        self._filtered_omega_enu = (0.0, 0.0, 0.0)
        self._active_slew_deadline_mono_s = None
        self._active_slew_target = None
        self._slew_motion_ref_joints = None
        self._slew_motion_ref_mono_s = None
        self._last_track_cmd_mono_s = None

    def _issue_slew(
        self,
        q_current: tuple[float, float, float, float, float, float],
        q_target: tuple[float, float, float, float, float, float],
        now_mono_s: float,
    ) -> TrajectoryCommand:
        duration = compute_slew_duration_s(
            q_current,
            q_target,
            max_speed_deg_s=self.config.slew_max_joint_speed_deg_s,
            min_duration_s=self.config.min_slew_duration_s,
        )
        self._active_slew_target = q_target
        self._active_slew_deadline_mono_s = now_mono_s + duration
        self._slew_motion_ref_joints = q_current
        self._slew_motion_ref_mono_s = now_mono_s
        self._last_track_cmd_mono_s = None
        return TrajectoryCommand(
            points=(
                TrajectoryPoint(
                    positions=q_target,
                    velocities=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                    time_from_start_s=duration,
                ),
            )
        )

    def _build_tracking_trajectory(
        self,
        v_unit_enu: tuple[float, float, float],
        q_current: tuple[float, float, float, float, float, float],
        now_mono_s: float,
    ) -> TrajectoryCommand:
        assert self._last_target_mono_s is not None
        step_s = max(0.1, self.config.tracking_step_s)
        horizon_s = max(step_s * 2.0, self.config.tracking_horizon_s)
        n_steps = max(2, int(round(horizon_s / step_s)))
        age_s = max(0.0, min(0.25, now_mono_s - self._last_target_mono_s))
        max_speed_rad_s = math.radians(max(1.0, self.config.slew_max_joint_speed_deg_s))

        knots: list[tuple[float, float, float, float, float, float]] = []
        prev_pan = q_current[0]
        for k in range(n_steps + 1):
            t_k = k * step_s
            v_pred = rodrigues_rotate(v_unit_enu, self._filtered_omega_enu, age_s + t_k)
            sol_k = solve_turret_ik(
                v_enu=v_pred,
                base_yaw_offset_deg=self.config.base_yaw_offset_deg,
                limits=self.config.limits,
                current_pan_rad=prev_pan,
            )
            assert sol_k is not None
            knots.append(sol_k.joint_positions)
            prev_pan = sol_k.pan_rad

        points: list[TrajectoryPoint] = []
        for k in range(1, n_steps + 1):
            if k < n_steps:
                raw_vel = [
                    (knots[k + 1][j] - knots[k - 1][j]) / (2.0 * step_s)
                    for j in range(6)
                ]
            else:
                raw_vel = [
                    (knots[k][j] - knots[k - 1][j]) / step_s for j in range(6)
                ]
            clamped_vel = [
                max(-max_speed_rad_s, min(max_speed_rad_s, raw_vel[j]))
                if j in (0, 3)
                else 0.0
                for j in range(6)
            ]
            points.append(
                TrajectoryPoint(
                    positions=knots[k],
                    velocities=(
                        clamped_vel[0],
                        clamped_vel[1],
                        clamped_vel[2],
                        clamped_vel[3],
                        clamped_vel[4],
                        clamped_vel[5],
                    ),
                    time_from_start_s=k * step_s,
                )
            )
        return TrajectoryCommand(points=tuple(points))

    def step(self, now_mono_s: float) -> ControllerTickOutput:
        """Advance state machine by one control tick using monotonic time."""
        timeout = self.config.watchdog_timeout_s

        # 1. Startup wait before initial messages arrive
        if self._last_joint_positions is None or self._last_joint_mono_s is None:
            self.state = ControllerState.IDLE
            self._reset_motion_history()
            return ControllerTickOutput(
                state=self.state,
                laser_on=False,
                trajectory=None,
                solution=None,
                reason="waiting_for_joint_states",
            )

        if (now_mono_s - self._last_joint_mono_s) > timeout:
            self.state = ControllerState.FAULT
            self._reset_motion_history()
            return ControllerTickOutput(
                state=self.state,
                laser_on=False,
                trajectory=None,
                solution=None,
                reason="joint_states_timeout",
            )

        if self._last_target_enu is None or self._last_target_mono_s is None:
            self.state = ControllerState.IDLE
            self._reset_motion_history()
            return ControllerTickOutput(
                state=self.state,
                laser_on=False,
                trajectory=None,
                solution=None,
                reason="waiting_for_target_vector",
            )

        if (now_mono_s - self._last_target_mono_s) > timeout:
            self.state = ControllerState.FAULT
            self._reset_motion_history()
            return ControllerTickOutput(
                state=self.state,
                laser_on=False,
                trajectory=None,
                solution=None,
                reason="target_vector_timeout",
            )

        q_current = self._last_joint_positions
        solution = solve_turret_ik(
            v_enu=self._last_target_enu,
            base_yaw_offset_deg=self.config.base_yaw_offset_deg,
            limits=self.config.limits,
            current_pan_rad=q_current[0],
        )

        # Zero / invalid target vector -> IDLE (laser strictly OFF)
        if solution is None:
            self.state = ControllerState.IDLE
            self._reset_motion_history()
            return ControllerTickOutput(
                state=self.state,
                laser_on=False,
                trajectory=None,
                solution=None,
                reason="zero_target_vector",
            )

        q_desired = solution.joint_positions
        err_deg = max_joint_error_deg(q_current, q_desired)
        v_unit_enu = enu_from_az_el(solution.enu_az_deg, solution.enu_el_deg)

        # Estimate and EMA-smooth 3D ENU angular velocity only when a fresh target arrives
        max_ang_rad_s = math.radians(max(0.5, self.config.max_target_angular_speed_deg_s))
        if self._last_target_seq != self._last_processed_target_seq:
            sample_s = self._last_target_sample_s
            self._last_processed_target_seq = self._last_target_seq
            if self._prev_target_unit_enu is None or self._prev_target_unit_sample_s is None:
                self._prev_target_unit_enu = v_unit_enu
                self._prev_target_unit_sample_s = sample_s
            elif sample_s is not None:
                dt = sample_s - self._prev_target_unit_sample_s
                vp = self._prev_target_unit_enu
                vc = v_unit_enu
                dot = max(-1.0, min(1.0, vp[0] * vc[0] + vp[1] * vc[1] + vp[2] * vc[2]))
                cx = vp[1] * vc[2] - vp[2] * vc[1]
                cy = vp[2] * vc[0] - vp[0] * vc[2]
                cz = vp[0] * vc[1] - vp[1] * vc[0]
                sin_theta = math.sqrt(cx * cx + cy * cy + cz * cz)
                theta = math.atan2(sin_theta, dot)

                if math.degrees(theta) > self.config.slew_switch_threshold_deg:
                    self._filtered_omega_enu = (0.0, 0.0, 0.0)
                    self._prev_target_unit_enu = v_unit_enu
                    self._prev_target_unit_sample_s = sample_s
                elif dt >= 0.02:
                    alpha = max(0.01, min(1.0, self.config.velocity_smoothing_alpha))
                    if sin_theta > 1e-9:
                        ang_speed = min(max_ang_rad_s, theta / dt)
                        ox = (cx / sin_theta) * ang_speed
                        oy = (cy / sin_theta) * ang_speed
                        oz = (cz / sin_theta) * ang_speed
                    else:
                        ox, oy, oz = 0.0, 0.0, 0.0
                    fx, fy, fz = self._filtered_omega_enu
                    self._filtered_omega_enu = (
                        alpha * ox + (1.0 - alpha) * fx,
                        alpha * oy + (1.0 - alpha) * fy,
                        alpha * oz + (1.0 - alpha) * fz,
                    )
                    self._prev_target_unit_enu = v_unit_enu
                    self._prev_target_unit_sample_s = sample_s

        # 2. State transitions: SLEWING vs TRACKING
        if self.state in (ControllerState.IDLE, ControllerState.FAULT):
            if err_deg <= self.config.slew_settle_tolerance_deg:
                self.state = ControllerState.TRACKING
            else:
                self.state = ControllerState.SLEWING
                traj = self._issue_slew(q_current, q_desired, now_mono_s)
                return ControllerTickOutput(
                    state=self.state,
                    laser_on=False,
                    trajectory=traj,
                    solution=solution,
                    reason="start_slew",
                )

        elif self.state == ControllerState.SLEWING:
            if err_deg <= self.config.slew_settle_tolerance_deg:
                self.state = ControllerState.TRACKING
                self._active_slew_deadline_mono_s = None
                self._active_slew_target = None
                self._slew_motion_ref_joints = None
                self._slew_motion_ref_mono_s = None
            else:
                if (
                    self._slew_motion_ref_joints is None
                    or max_joint_error_deg(q_current, self._slew_motion_ref_joints)
                    > 0.15
                ):
                    self._slew_motion_ref_joints = q_current
                    self._slew_motion_ref_mono_s = now_mono_s

                stalled_or_finished = (
                    self._slew_motion_ref_mono_s is not None
                    and (now_mono_s - self._slew_motion_ref_mono_s)
                    >= self.config.slew_stall_timeout_s
                    and (
                        self._active_slew_deadline_mono_s is None
                        or now_mono_s >= self._active_slew_deadline_mono_s
                    )
                )
                target_switched = (
                    self._active_slew_target is None
                    or max_joint_error_deg(self._active_slew_target, q_desired)
                    > self.config.slew_interrupt_threshold_deg
                )
                need_reissue = target_switched or stalled_or_finished
                traj = (
                    self._issue_slew(q_current, q_desired, now_mono_s)
                    if need_reissue
                    else None
                )
                return ControllerTickOutput(
                    state=self.state,
                    laser_on=False,
                    trajectory=traj,
                    solution=solution,
                    reason="slewing_update" if traj is not None else "slewing",
                )

        elif self.state == ControllerState.TRACKING:
            if err_deg > self.config.slew_switch_threshold_deg:
                # Target jumped (e.g., obstruction failover): drop laser immediately & slew
                self.state = ControllerState.SLEWING
                traj = self._issue_slew(q_current, q_desired, now_mono_s)
                return ControllerTickOutput(
                    state=self.state,
                    laser_on=False,
                    trajectory=traj,
                    solution=solution,
                    reason="target_jump_slew",
                )

        # 3. TRACKING: laser ON + continuous multi-point great-circle spline
        replan_interval_s = max(0.25, self.config.tracking_replan_interval_s)
        due_for_refresh = (
            self._last_track_cmd_mono_s is None
            or (now_mono_s - self._last_track_cmd_mono_s) >= (replan_interval_s - 1e-4)
            or err_deg > self.config.tracking_replan_error_deg
        )
        if not due_for_refresh:
            return ControllerTickOutput(
                state=ControllerState.TRACKING,
                laser_on=True,
                trajectory=None,
                solution=solution,
                reason="tracking",
            )

        self._last_track_cmd_mono_s = now_mono_s
        traj = self._build_tracking_trajectory(
            v_unit_enu=v_unit_enu,
            q_current=q_current,
            now_mono_s=now_mono_s,
        )
        return ControllerTickOutput(
            state=ControllerState.TRACKING,
            laser_on=True,
            trajectory=traj,
            solution=solution,
            reason="tracking",
        )
