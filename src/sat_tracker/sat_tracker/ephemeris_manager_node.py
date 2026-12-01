"""ROS 2 node managing offline-first CelesTrak OMM propagation and target failover."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone

import rclpy
from geometry_msgs.msg import Vector3Stamped
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger

from sat_tracker.satellite_selector import (
    DEFAULT_CELESTRAK_URL,
    ObserverConfig,
    SelectionConfig,
    TargetManager,
    WorkspaceBounds,
    build_shortlist,
    create_offline_timescale,
    ensure_omm_csv,
    load_omm_catalog,
)


class EphemerisManagerNode(Node):
    """Publishes 20 Hz ENU pointing vectors and handles /sat_tracker/obstruct_target."""

    def __init__(self) -> None:
        super().__init__("ephemeris_manager_node")

        # Declare parameters matching config/tracker_params.yaml
        self.declare_parameter("observer_lat_deg", 37.8719)
        self.declare_parameter("observer_lon_deg", -122.2585)
        self.declare_parameter("observer_elevation_m", 50.0)

        self.declare_parameter("celestrak_url", DEFAULT_CELESTRAK_URL)
        self.declare_parameter("cache_file_path", "~/.cache/sat_tracker/starlink.csv")
        self.declare_parameter("cache_ttl_hours", 12.0)
        self.declare_parameter("download_timeout_s", 10.0)
        self.declare_parameter("offline_only", False)

        self.declare_parameter("el_min_deg", 20.0)
        self.declare_parameter("el_max_deg", 82.0)
        self.declare_parameter("az_min_deg", 310.0)
        self.declare_parameter("az_max_deg", 50.0)

        self.declare_parameter("lookahead_window_s", 1200.0)
        self.declare_parameter("lookahead_samples", 61)
        self.declare_parameter("shortlist_refresh_interval_s", 120.0)
        self.declare_parameter("min_remaining_arc_s", 30.0)
        self.declare_parameter("arc_estimate_horizon_s", 600.0)
        self.declare_parameter("arc_estimate_step_s", 5.0)

        self.declare_parameter("blacklist_ttl_s", 120.0)
        self.declare_parameter("obstruct_cooldown_s", 2.5)
        self.declare_parameter("failover_min_separation_deg", 25.0)
        self.declare_parameter("zenith_avoidance_deg", 75.0)
        self.declare_parameter("weight_remaining_duration", 1.0)
        self.declare_parameter("weight_slew_angle", 0.5)
        self.declare_parameter("weight_zenith_penalty", 0.5)
        self.declare_parameter("weight_failover_separation", 2.0)

        self.declare_parameter("publish_rate_hz", 20.0)
        self.declare_parameter("status_rate_hz", 2.0)

        self.declare_parameter("use_sim_time_offset", False)
        self.declare_parameter("sim_time_offset_s", 0.0)
        self.declare_parameter("time_scale", 1.0)

        # Read parameters
        self._observer_cfg = ObserverConfig(
            lat_deg=float(self.get_parameter("observer_lat_deg").value),
            lon_deg=float(self.get_parameter("observer_lon_deg").value),
            elevation_m=float(self.get_parameter("observer_elevation_m").value),
        )
        self._celestrak_url = str(self.get_parameter("celestrak_url").value)
        self._cache_file_path = str(self.get_parameter("cache_file_path").value)
        self._cache_ttl_hours = float(self.get_parameter("cache_ttl_hours").value)
        self._download_timeout_s = float(self.get_parameter("download_timeout_s").value)
        self._offline_only = bool(self.get_parameter("offline_only").value)

        self._bounds = WorkspaceBounds(
            el_min_deg=float(self.get_parameter("el_min_deg").value),
            el_max_deg=float(self.get_parameter("el_max_deg").value),
            az_min_deg=float(self.get_parameter("az_min_deg").value),
            az_max_deg=float(self.get_parameter("az_max_deg").value),
        )

        self._selection_cfg = SelectionConfig(
            lookahead_window_s=float(self.get_parameter("lookahead_window_s").value),
            lookahead_samples=int(self.get_parameter("lookahead_samples").value),
            min_remaining_arc_s=float(self.get_parameter("min_remaining_arc_s").value),
            arc_estimate_horizon_s=float(
                self.get_parameter("arc_estimate_horizon_s").value
            ),
            arc_estimate_step_s=float(self.get_parameter("arc_estimate_step_s").value),
            blacklist_ttl_s=float(self.get_parameter("blacklist_ttl_s").value),
            obstruct_cooldown_s=float(self.get_parameter("obstruct_cooldown_s").value),
            failover_min_separation_deg=float(
                self.get_parameter("failover_min_separation_deg").value
            ),
            zenith_avoidance_deg=float(self.get_parameter("zenith_avoidance_deg").value),
            weight_remaining_duration=float(
                self.get_parameter("weight_remaining_duration").value
            ),
            weight_slew_angle=float(self.get_parameter("weight_slew_angle").value),
            weight_zenith_penalty=float(
                self.get_parameter("weight_zenith_penalty").value
            ),
            weight_failover_separation=float(
                self.get_parameter("weight_failover_separation").value
            ),
        )

        self._shortlist_refresh_interval_s = float(
            self.get_parameter("shortlist_refresh_interval_s").value
        )
        self._publish_rate_hz = max(
            1.0, float(self.get_parameter("publish_rate_hz").value)
        )
        self._status_rate_hz = max(
            0.2, float(self.get_parameter("status_rate_hz").value)
        )

        self._use_sim_time_offset = bool(
            self.get_parameter("use_sim_time_offset").value
        )
        self._sim_time_offset_s = float(self.get_parameter("sim_time_offset_s").value)
        self._time_scale = max(0.01, float(self.get_parameter("time_scale").value))

        # Clocks for rehearsal time-warp vs real-time cooldown
        self._wall_start_s = time.time()
        self._mono_start_s = time.monotonic()

        self._ts = create_offline_timescale()
        self._manager = TargetManager(
            observer_config=self._observer_cfg,
            bounds=self._bounds,
            config=self._selection_cfg,
            ts=self._ts,
        )
        self._lock = threading.Lock()
        self._refresh_in_progress = False
        self._cache_source = "uninitialized"
        self._last_refresh_mono_s = 0.0
        self._last_refresh_sim_s = 0.0
        self._last_status_mono_s = 0.0
        self._last_event = "startup"

        # Load catalog and build initial shortlist synchronously at startup
        self._load_and_build_shortlist(initial=True)

        # Publishers & services
        self._vector_pub = self.create_publisher(
            Vector3Stamped, "/sat_tracker/target_vector", 10
        )
        self._status_pub = self.create_publisher(
            String, "/sat_tracker/status", 10
        )
        self._obstruct_srv = self.create_service(
            Trigger, "/sat_tracker/obstruct_target", self._on_obstruct_target
        )

        # Main 20 Hz tracking timer
        self._track_timer = self.create_timer(
            1.0 / self._publish_rate_hz, self._on_track_timer
        )

        self.get_logger().info(
            f"ephemeris_manager_node ready: rate={self._publish_rate_hz:.1f}Hz, "
            f"bounds az=[{self._bounds.az_min_deg}, {self._bounds.az_max_deg}] deg, "
            f"el=[{self._bounds.el_min_deg}, {self._bounds.el_max_deg}] deg, "
            f"sim_offset={self._use_sim_time_offset} "
            f"(offset={self._sim_time_offset_s}s, scale={self._time_scale}x)"
        )

    def _current_sim_unix_s(self) -> float:
        if not self._use_sim_time_offset:
            return time.time()
        elapsed = time.monotonic() - self._mono_start_s
        return self._wall_start_s + self._sim_time_offset_s + elapsed * self._time_scale

    def _skyfield_time(self, unix_s: float):
        dt = datetime.fromtimestamp(unix_s, tz=timezone.utc)
        return self._ts.from_datetime(dt)

    def _load_and_build_shortlist(self, initial: bool = False) -> None:
        now_mono = time.monotonic()
        sim_unix = self._current_sim_unix_s()
        t_now = self._skyfield_time(sim_unix)

        csv_path, cache_source = ensure_omm_csv(
            cache_path=self._cache_file_path,
            url=self._celestrak_url,
            ttl_hours=self._cache_ttl_hours,
            timeout_s=self._download_timeout_s,
            offline_only=self._offline_only,
        )
        catalog = load_omm_catalog(csv_path, self._ts)
        shortlist = build_shortlist(
            catalog=catalog,
            observer=self._observer_cfg.to_topos(),
            bounds=self._bounds,
            ts=self._ts,
            t_now=t_now,
            lookahead_window_s=self._selection_cfg.lookahead_window_s,
            lookahead_samples=self._selection_cfg.lookahead_samples,
        )

        with self._lock:
            self._manager.set_catalog_and_shortlist(catalog, shortlist)
            self._cache_source = cache_source
            self._last_refresh_mono_s = now_mono
            self._last_refresh_sim_s = sim_unix

        log_fn = self.get_logger().info if initial else self.get_logger().debug
        log_fn(
            f"Catalog loaded ({cache_source}): {len(catalog)} satellites -> "
            f"{len(shortlist)} in {self._selection_cfg.lookahead_window_s:.0f}s shortlist"
        )

    def _trigger_async_shortlist_refresh(self) -> None:
        with self._lock:
            if self._refresh_in_progress:
                return
            self._refresh_in_progress = True

        def _worker() -> None:
            try:
                self._load_and_build_shortlist(initial=False)
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                self.get_logger().warning(f"Shortlist refresh failed: {exc}")
            finally:
                with self._lock:
                    self._refresh_in_progress = False

        threading.Thread(target=_worker, daemon=True).start()

    def _on_track_timer(self) -> None:
        now_mono = time.monotonic()
        sim_unix = self._current_sim_unix_s()
        t_now = self._skyfield_time(sim_unix)

        with self._lock:
            prev_id = self._manager.active_norad_id
            result = self._manager.step(t_now=t_now, now_sim_s=sim_unix)
            shortlist_count = len(self._manager.shortlist)
            catalog_count = len(self._manager.catalog)
            cache_source = self._cache_source
            need_refresh = (
                not self._refresh_in_progress
                and (
                    (now_mono - self._last_refresh_mono_s)
                    >= self._shortlist_refresh_interval_s
                    or abs(sim_unix - self._last_refresh_sim_s)
                    >= (0.5 * self._selection_cfg.lookahead_window_s)
                )
            )

        if need_refresh:
            self._trigger_async_shortlist_refresh()

        # Publish /sat_tracker/target_vector
        vec_msg = Vector3Stamped()
        vec_msg.header.stamp = self.get_clock().now().to_msg()
        vec_msg.header.frame_id = "enu"
        vec_msg.vector.x = float(result.enu_vector[0])
        vec_msg.vector.y = float(result.enu_vector[1])
        vec_msg.vector.z = float(result.enu_vector[2])
        self._vector_pub.publish(vec_msg)

        new_id = result.observation.norad_id if result.observation else None
        switched = new_id != prev_id
        if switched:
            if result.observation is not None:
                self.get_logger().info(
                    f"Target switched ({result.event}): NORAD {new_id} "
                    f"({result.observation.name}) az={result.observation.az_deg:.1f} "
                    f"el={result.observation.el_deg:.1f} "
                    f"rem={result.remaining_arc_s or 0.0:.0f}s"
                )
            else:
                self.get_logger().warning(
                    f"No valid satellite target in bounds ({result.event})"
                )

        if switched or (now_mono - self._last_status_mono_s) >= (
            1.0 / self._status_rate_hz
        ):
            self._last_status_mono_s = now_mono
            self._last_event = result.event
            self._publish_status(
                sim_unix=sim_unix,
                obs=result.observation,
                enu_vector=result.enu_vector,
                remaining_arc_s=result.remaining_arc_s,
                event=result.event,
                blacklisted_ids=result.active_blacklist,
                shortlist_count=shortlist_count,
                catalog_count=catalog_count,
                cache_source=cache_source,
            )

    def _on_obstruct_target(
        self, _request: Trigger.Request, response: Trigger.Response
    ) -> Trigger.Response:
        now_mono = time.monotonic()
        sim_unix = self._current_sim_unix_s()
        t_now = self._skyfield_time(sim_unix)

        with self._lock:
            outcome = self._manager.handle_obstruct(
                t_now=t_now, now_sim_s=sim_unix, now_mono_s=now_mono
            )
            blacklisted = self._manager.active_blacklist_ids(sim_unix)
            shortlist_count = len(self._manager.shortlist)
            catalog_count = len(self._manager.catalog)
            cache_source = self._cache_source

        if not outcome.accepted:
            if outcome.reason == "cooldown":
                response.success = False
                response.message = (
                    f"Obstruction trigger in cooldown "
                    f"({outcome.cooldown_remaining_s:.2f}s remaining)"
                )
                self.get_logger().info(response.message)
                return response

            response.success = False
            response.message = "No active satellite target to obstruct"
            self.get_logger().info(response.message)
            return response

        if outcome.new_observation is not None:
            sep_str = (
                f"{outcome.separation_deg:.1f} deg"
                if outcome.separation_deg is not None
                else "n/a"
            )
            response.success = True
            response.message = (
                f"Blacklisted NORAD {outcome.previous_norad_id}; "
                f"switched to NORAD {outcome.new_observation.norad_id} "
                f"({outcome.new_observation.name}), separation {sep_str}"
            )
            self.get_logger().info(response.message)
        else:
            response.success = True
            response.message = (
                f"Blacklisted NORAD {outcome.previous_norad_id}; "
                "no valid backup currently in bounds"
            )
            self.get_logger().warning(response.message)

        # Immediately publish updated status telemetry
        enu = (
            outcome.new_observation.enu_vector
            if outcome.new_observation is not None
            else (0.0, 0.0, 0.0)
        )
        self._last_status_mono_s = now_mono
        self._publish_status(
            sim_unix=sim_unix,
            obs=outcome.new_observation,
            enu_vector=enu,
            remaining_arc_s=outcome.remaining_arc_s,
            event=f"obstruction_{outcome.reason}",
            blacklisted_ids=blacklisted,
            shortlist_count=shortlist_count,
            catalog_count=catalog_count,
            cache_source=cache_source,
        )
        return response

    def _publish_status(
        self,
        sim_unix: float,
        obs,
        enu_vector: tuple[float, float, float],
        remaining_arc_s: float | None,
        event: str,
        blacklisted_ids: list[int],
        shortlist_count: int,
        catalog_count: int,
        cache_source: str,
    ) -> None:
        payload = {
            "timestamp_utc": datetime.fromtimestamp(
                sim_unix, tz=timezone.utc
            ).isoformat(),
            "has_target": obs is not None,
            "active_norad_id": obs.norad_id if obs is not None else None,
            "active_name": obs.name if obs is not None else None,
            "az_deg": round(obs.az_deg, 3) if obs is not None else None,
            "el_deg": round(obs.el_deg, 3) if obs is not None else None,
            "distance_km": round(obs.distance_km, 2) if obs is not None else None,
            "enu_vector": [round(v, 6) for v in enu_vector],
            "remaining_arc_s": (
                round(remaining_arc_s, 1) if remaining_arc_s is not None else None
            ),
            "shortlist_count": shortlist_count,
            "catalog_count": catalog_count,
            "cache_source": cache_source,
            "blacklisted_ids": blacklisted_ids,
            "selection_reason": event,
            "use_sim_time_offset": self._use_sim_time_offset,
            "time_scale": self._time_scale,
        }
        msg = String()
        msg.data = json.dumps(payload)
        self._status_pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = EphemerisManagerNode()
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
