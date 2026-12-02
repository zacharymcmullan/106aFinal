"""Unit tests for pure-Python kinematics_utils and PointingStateMachine."""

from __future__ import annotations

import math

import pytest

from sat_tracker.kinematics_utils import (
    DEFAULT_ELEVATED_POSTURE_RAD,
    UR_JOINT_NAMES,
    ControllerState,
    PointingConfig,
    PointingLimits,
    PointingStateMachine,
    az_el_from_enu,
    clamp_az_el,
    enu_to_base_link,
    extract_ordered_joints,
    select_nearest_pan_rad,
    solve_turret_ik,
    ur7e_tool0_z_in_base,
)
from sat_tracker.satellite_selector import angular_separation_deg, enu_from_az_el


def test_enu_to_base_link_yaw_offset() -> None:
    north_enu = (0.0, 1.0, 0.0)
    # If base_link +X faces North (yaw = +90 deg CCW from East), North maps to +X_base
    v_base = enu_to_base_link(north_enu, base_yaw_offset_deg=90.0)
    assert math.isclose(v_base[0], 1.0, abs_tol=1e-9)
    assert math.isclose(v_base[1], 0.0, abs_tol=1e-9)
    assert math.isclose(v_base[2], 0.0, abs_tol=1e-9)

    east_enu = (1.0, 0.0, 0.0)
    # East is 90 deg clockwise of North -> -Y_base
    v_base_e = enu_to_base_link(east_enu, base_yaw_offset_deg=90.0)
    assert math.isclose(v_base_e[0], 0.0, abs_tol=1e-9)
    assert math.isclose(v_base_e[1], -1.0, abs_tol=1e-9)


def test_turret_ik_matches_ur7e_forward_kinematics() -> None:
    limits = PointingLimits(
        az_min_deg=310.0,
        az_max_deg=50.0,
        el_min_deg=20.0,
        el_max_deg=82.0,
        pan_min_deg=-160.0,
        pan_max_deg=160.0,
        tilt_min_deg=-85.0,
        tilt_max_deg=5.0,
    )
    # Base +X faces North (yaw = 90 deg) so North workspace sits near pan = 0 deg
    yaw_offset = 90.0
    for az_deg in (315.0, 355.0, 0.0, 20.0, 45.0):
        for el_deg in (20.0, 45.0, 75.0, 82.0):
            v_enu = enu_from_az_el(az_deg, el_deg)
            sol = solve_turret_ik(
                v_enu=v_enu,
                base_yaw_offset_deg=yaw_offset,
                limits=limits,
                current_pan_rad=0.0,
            )
            assert sol is not None
            assert not sol.az_el_clamped
            assert not sol.joints_clamped

            v_base_expected = enu_to_base_link(v_enu, yaw_offset)
            v_tool0_fk = ur7e_tool0_z_in_base(sol.joint_positions)
            err_deg = angular_separation_deg(v_base_expected, v_tool0_fk)
            assert err_deg < 1e-6


def test_independent_az_el_and_joint_clamping() -> None:
    limits = PointingLimits(
        az_min_deg=310.0,
        az_max_deg=50.0,
        el_min_deg=20.0,
        el_max_deg=82.0,
        pan_min_deg=-160.0,
        pan_max_deg=160.0,
        tilt_min_deg=-85.0,
        tilt_max_deg=5.0,
    )
    # Azimuth 70 deg is closer to 50 than 310; el 10 deg clamps up to 20 deg
    az_c, el_c, was_clamped = clamp_az_el(70.0, 10.0, limits)
    assert was_clamped
    assert math.isclose(az_c, 50.0, abs_tol=1e-9)
    assert math.isclose(el_c, 20.0, abs_tol=1e-9)

    # Azimuth 280 deg is closer to 310 than 50; el 89 deg clamps down to 82 deg
    az_c2, el_c2, was_clamped2 = clamp_az_el(280.0, 89.0, limits)
    assert was_clamped2
    assert math.isclose(az_c2, 310.0, abs_tol=1e-9)
    assert math.isclose(el_c2, 82.0, abs_tol=1e-9)

    # Pan deadzone clamping when full 360 az is open but pan is limited to [-160, 160]
    pan_rad, pan_clamped = select_nearest_pan_rad(
        raw_pan_rad=math.radians(175.0),
        current_pan_rad=math.radians(150.0),
        pan_min_rad=math.radians(-160.0),
        pan_max_rad=math.radians(160.0),
    )
    assert pan_clamped
    assert math.isclose(math.degrees(pan_rad), 160.0, abs_tol=1e-6)


def test_pan_wraparound_picks_shortest_safe_path() -> None:
    pan_min = math.radians(-160.0)
    pan_max = math.radians(160.0)

    # Raw pan = -150 deg is valid directly; if current pan is -140 deg, stay at -150 deg
    chosen, clamped = select_nearest_pan_rad(
        raw_pan_rad=math.radians(-150.0),
        current_pan_rad=math.radians(-140.0),
        pan_min_rad=pan_min,
        pan_max_rad=pan_max,
    )
    assert not clamped
    assert math.isclose(math.degrees(chosen), -150.0, abs_tol=1e-6)

    # With wider limits [-200, 200], raw pan +170 deg has -190 deg equivalent near -160 deg
    chosen_wrap, clamped_wrap = select_nearest_pan_rad(
        raw_pan_rad=math.radians(170.0),
        current_pan_rad=math.radians(-165.0),
        pan_min_rad=math.radians(-200.0),
        pan_max_rad=math.radians(200.0),
    )
    assert not clamped_wrap
    assert math.isclose(math.degrees(chosen_wrap), -190.0, abs_tol=1e-6)


def test_extract_ordered_joints_reorders_arbitrary_names() -> None:
    reversed_names = list(reversed(UR_JOINT_NAMES))
    reversed_pos = [0.6, 0.5, 0.4, 0.3, 0.2, 0.1]
    ordered = extract_ordered_joints(reversed_names, reversed_pos)
    assert ordered == (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)

    assert extract_ordered_joints(["shoulder_pan_joint"], [0.0]) is None
    assert az_el_from_enu((0.0, 0.0, 0.0)) is None


def test_state_machine_slew_track_failover_and_watchdog() -> None:
    cfg = PointingConfig(
        base_yaw_offset_deg=90.0,
        limits=PointingLimits(),
        watchdog_timeout_s=0.5,
        control_rate_hz=20.0,
        slew_max_joint_speed_deg_s=45.0,
        slew_settle_tolerance_deg=1.0,
        slew_switch_threshold_deg=5.0,
        min_slew_duration_s=0.25,
    )
    sm = PointingStateMachine(cfg)

    # Startup without messages -> IDLE, laser OFF
    out0 = sm.step(now_mono_s=1.0)
    assert out0.state == ControllerState.IDLE
    assert out0.laser_on is False
    assert out0.trajectory is None

    # Arm starts at all-zeros; target at North (az=0, el=45) arrives
    q_home = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    v_target1 = enu_from_az_el(0.0, 45.0)
    sm.update_joint_states(q_home, now_mono_s=1.05)
    sm.update_target_vector(v_target1, now_mono_s=1.05)

    out1 = sm.step(now_mono_s=1.10)
    assert out1.state == ControllerState.SLEWING
    assert out1.laser_on is False
    assert out1.trajectory is not None
    assert len(out1.trajectory.points) == 1
    assert out1.trajectory.points[0].time_from_start_s >= 1.5  # >=90 deg move at 45 deg/s

    # Simulate robot reaching target within settle tolerance -> TRACKING, laser ON
    lift, elbow, w2, w3 = DEFAULT_ELEVATED_POSTURE_RAD
    q_settled = (0.0, lift, elbow, math.radians(-45.0), w2, w3)
    sm.update_joint_states(q_settled, now_mono_s=3.20)
    sm.update_target_vector(v_target1, now_mono_s=3.20)

    out2 = sm.step(now_mono_s=3.25)
    assert out2.state == ControllerState.TRACKING
    assert out2.laser_on is True
    assert out2.trajectory is not None
    assert len(out2.trajectory.points) == 6

    # Obstruction failover jump (~35 deg away) -> immediately SLEWING with laser OFF
    v_target2 = enu_from_az_el(40.0, 45.0)
    sm.update_joint_states(q_settled, now_mono_s=3.30)
    sm.update_target_vector(v_target2, now_mono_s=3.30)

    out3 = sm.step(now_mono_s=3.30)
    assert out3.state == ControllerState.SLEWING
    assert out3.laser_on is False
    assert out3.trajectory is not None

    # Watchdog timeout on target_vector -> FAULT, laser OFF, no trajectory
    sm.update_joint_states(q_settled, now_mono_s=4.00)
    out4 = sm.step(now_mono_s=4.05)  # last target_vector was at 3.30 (> 0.5s ago)
    assert out4.state == ControllerState.FAULT
    assert out4.laser_on is False
    assert out4.trajectory is None
    assert out4.reason == "target_vector_timeout"

    # Zero target vector recovers cleanly to IDLE with laser OFF
    sm.update_target_vector((0.0, 0.0, 0.0), now_mono_s=4.10)
    out5 = sm.step(now_mono_s=4.15)
    assert out5.state == ControllerState.IDLE
    assert out5.laser_on is False


def test_tracking_velocity_smoothing_avoids_zero_spikes() -> None:
    cfg = PointingConfig(
        base_yaw_offset_deg=59.0,
        limits=PointingLimits(
            az_min_deg=211.0,
            az_max_deg=31.0,
            el_min_deg=50.0,
            el_max_deg=82.0,
            pan_min_deg=0.0,
            pan_max_deg=180.0,
        ),
        control_rate_hz=20.0,
        tracking_replan_interval_s=0.25,
        tracking_horizon_s=3.0,
        tracking_step_s=0.5,
        velocity_smoothing_alpha=0.25,
    )
    sm = PointingStateMachine(cfg)
    lift, elbow, w2, w3 = DEFAULT_ELEVATED_POSTURE_RAD

    # Move smoothly from az=10 deg to az=0 deg at 10 deg/s
    t = 1.0
    for step_idx in range(6):
        az = 10.0 - step_idx * 0.5
        pan = math.radians(90.0 - 59.0 - az)
        q_cur = (pan, lift, elbow, math.radians(-60.0), w2, w3)
        sm.update_joint_states(q_cur, now_mono_s=t)
        sm.update_target_vector(enu_from_az_el(az, 60.0), now_mono_s=t)
        out = sm.step(now_mono_s=t + 0.01)
        t += 0.05

    assert out.state == ControllerState.TRACKING
    assert len(out.trajectory.points) == 6
    # Great-circle spline advances pan smoothly across all 6 waypoints
    pans = [pt.positions[0] for pt in out.trajectory.points]
    assert all(pans[i + 1] > pans[i] for i in range(len(pans) - 1))
    pan_vel_before = out.trajectory.points[0].velocities[0]
    assert pan_vel_before > 0.05

    # Control tick runs +0.25s later BEFORE next target_vector arrives: velocity must NOT drop to 0!
    sm.update_joint_states(q_cur, now_mono_s=t + 0.21)
    out_stale = sm.step(now_mono_s=t + 0.21)
    assert out_stale.state == ControllerState.TRACKING
    assert out_stale.trajectory.points[0].velocities[0] > 0.05
    assert out_stale.trajectory.points[0].positions[0] > out.trajectory.points[0].positions[0]


def test_slew_single_shot_and_tracking_replan_interval() -> None:
    cfg = PointingConfig(
        base_yaw_offset_deg=59.0,
        limits=PointingLimits(
            az_min_deg=211.0,
            az_max_deg=31.0,
            el_min_deg=50.0,
            el_max_deg=82.0,
            pan_min_deg=0.0,
            pan_max_deg=180.0,
        ),
        control_rate_hz=20.0,
        slew_max_joint_speed_deg_s=45.0,
        tracking_replan_interval_s=2.0,
        tracking_horizon_s=3.0,
        tracking_step_s=0.5,
        tracking_replan_error_deg=1.5,
    )
    sm = PointingStateMachine(cfg)
    lift, elbow, w2, w3 = DEFAULT_ELEVATED_POSTURE_RAD
    v_target = enu_from_az_el(0.0, 60.0)  # pan = 31 deg

    # Start at pan = 121 deg (90 deg away -> 2.0s nominal duration, 2.5s with grace buffer)
    sm.update_joint_states((math.radians(121.0), lift, elbow, math.radians(-60.0), w2, w3), 1.0)
    sm.update_target_vector(v_target, 1.0)
    out_start = sm.step(1.0)
    assert out_start.state == ControllerState.SLEWING
    assert out_start.trajectory is not None

    # During the slew + 0.5s grace buffer -> must NOT re-issue!
    for i in range(1, 25):
        t = 1.0 + i * 0.1  # up to 3.4s (< 1.0 + 2.0 + 0.5 = 3.5s)
        pan_now = 121.0 - i * 3.5
        sm.update_joint_states((math.radians(pan_now), lift, elbow, math.radians(-60.0), w2, w3), t)
        sm.update_target_vector(v_target, t)
        out_mid = sm.step(t)
        assert out_mid.state == ControllerState.SLEWING
        assert out_mid.trajectory is None

    # Once settled -> TRACKING, emits 3.0s multi-point spline (6 points)
    sm.update_joint_states((math.radians(31.0), lift, elbow, math.radians(-60.0), w2, w3), 5.0)
    sm.update_target_vector(v_target, 5.0)
    out_t0 = sm.step(5.0)
    assert out_t0.state == ControllerState.TRACKING
    assert out_t0.trajectory is not None
    assert len(out_t0.trajectory.points) == 6
    assert out_t0.trajectory.points[-1].time_from_start_s == pytest.approx(3.0)

    # Next 1.5s stays TRACKING with laser ON and sends ZERO interrupting trajectories
    for dt in (0.1, 0.5, 1.0, 1.5):
        sm.update_joint_states((math.radians(31.0), lift, elbow, math.radians(-60.0), w2, w3), 5.0 + dt)
        sm.update_target_vector(v_target, 5.0 + dt)
        out_wait = sm.step(5.0 + dt)
        assert out_wait.state == ControllerState.TRACKING
        assert out_wait.laser_on is True
        assert out_wait.trajectory is None

    # At +2.0s -> seamlessly issues next 3.0s spline
    sm.update_joint_states((math.radians(31.0), lift, elbow, math.radians(-60.0), w2, w3), 7.0)
    sm.update_target_vector(v_target, 7.0)
    out_t2 = sm.step(7.0)
    assert out_t2.state == ControllerState.TRACKING
    assert out_t2.trajectory is not None


def test_queued_target_burst_does_not_spike_angular_velocity() -> None:
    cfg = PointingConfig(
        base_yaw_offset_deg=59.0,
        limits=PointingLimits(
            az_min_deg=211.0,
            az_max_deg=31.0,
            el_min_deg=50.0,
            el_max_deg=82.0,
            pan_min_deg=0.0,
            pan_max_deg=180.0,
        ),
        max_target_angular_speed_deg_s=15.0,
        tracking_replan_interval_s=0.25,
    )
    sm = PointingStateMachine(cfg)
    lift, elbow, w2, w3 = DEFAULT_ELEVATED_POSTURE_RAD
    q_cur = (math.radians(31.0), lift, elbow, math.radians(-60.0), w2, w3)

    sm.update_joint_states(q_cur, 1.0)
    sm.update_target_vector(enu_from_az_el(0.0, 60.0), now_mono_s=1.0, msg_stamp_s=100.00)
    sm.step(1.0)

    # Burst callback arrives 1 ms later in wall time, with real stamp only 1 ms apart too
    sm.update_joint_states(q_cur, 1.001)
    sm.update_target_vector(enu_from_az_el(0.5, 60.0), now_mono_s=1.001, msg_stamp_s=100.001)
    sm.step(1.002)
    assert sm._filtered_omega_enu == (0.0, 0.0, 0.0)

    # Next replan tick (+0.26s) still has zero velocity (no burst spike)
    sm.update_joint_states(q_cur, 1.26)
    out = sm.step(1.26)
    assert out.state == ControllerState.TRACKING
    assert out.trajectory is not None
    assert abs(out.trajectory.points[0].velocities[0]) < 1e-6


def test_backward_target_stamp_resets_velocity_filter_cleanly() -> None:
    cfg = PointingConfig(
        base_yaw_offset_deg=59.0,
        limits=PointingLimits(
            az_min_deg=211.0,
            az_max_deg=31.0,
            el_min_deg=50.0,
            el_max_deg=82.0,
            pan_min_deg=0.0,
            pan_max_deg=180.0,
        ),
        tracking_replan_interval_s=0.25,
    )
    sm = PointingStateMachine(cfg)
    lift, elbow, w2, w3 = DEFAULT_ELEVATED_POSTURE_RAD
    q_cur = (math.radians(31.0), lift, elbow, math.radians(-60.0), w2, w3)

    # Seed non-zero velocity at stamp=100.0 -> 100.1
    sm.update_joint_states(q_cur, 1.0)
    sm.update_target_vector(enu_from_az_el(0.0, 60.0), now_mono_s=1.0, msg_stamp_s=100.0)
    sm.step(1.0)
    sm.update_joint_states(q_cur, 1.1)
    sm.update_target_vector(enu_from_az_el(359.5, 60.0), now_mono_s=1.1, msg_stamp_s=100.1)
    sm.step(1.1)
    assert sm._filtered_omega_enu != (0.0, 0.0, 0.0)

    # Backward stamp jump (e.g. publisher restarted at stamp=10.0) resets cleanly instead of wedging
    sm.update_joint_states(q_cur, 1.2)
    sm.update_target_vector(enu_from_az_el(359.5, 60.0), now_mono_s=1.2, msg_stamp_s=10.0)
    sm.step(1.2)
    assert sm._filtered_omega_enu == (0.0, 0.0, 0.0)

    # Subsequent forward sample from stamp=10.0 -> 10.1 resumes velocity estimation
    sm.update_joint_states(q_cur, 1.3)
    sm.update_target_vector(enu_from_az_el(359.0, 60.0), now_mono_s=1.3, msg_stamp_s=10.1)
    sm.step(1.3)
    assert sm._filtered_omega_enu != (0.0, 0.0, 0.0)
