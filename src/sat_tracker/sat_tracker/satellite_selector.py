"""Pure-Python, ROS-free satellite ephemeris caching, filtering, and failover logic."""

from __future__ import annotations

import csv
import dataclasses
import logging
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from skyfield.api import EarthSatellite, load, wgs84
from skyfield.timelib import Time, Timescale
from skyfield.toposlib import GeographicPosition

logger = logging.getLogger(__name__)

DEFAULT_CELESTRAK_URL = (
    "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=csv"
)


@dataclass(frozen=True)
class WorkspaceBounds:
    """Local ENU Azimuth/Elevation bounds supporting 360/0 degree North wraparound."""

    el_min_deg: float
    el_max_deg: float
    az_min_deg: float
    az_max_deg: float

    def __post_init__(self) -> None:
        if self.el_min_deg > self.el_max_deg:
            raise ValueError(
                f"el_min_deg ({self.el_min_deg}) must be <= el_max_deg ({self.el_max_deg})"
            )
        if self.el_min_deg < -90.0 or self.el_max_deg > 90.0:
            raise ValueError("Elevation bounds must lie within [-90, 90] degrees")

    @property
    def is_full_azimuth(self) -> bool:
        """Return True if the azimuth window covers the full 360-degree circle."""
        return (self.az_max_deg - self.az_min_deg) >= 360.0

    def contains(self, az_deg: float, el_deg: float) -> bool:
        """Return True if a single (az, el) pair in degrees falls inside bounds."""
        if el_deg < self.el_min_deg or el_deg > self.el_max_deg:
            return False
        if self.is_full_azimuth:
            return True
        az = az_deg % 360.0
        az_min = self.az_min_deg % 360.0
        az_max = self.az_max_deg % 360.0
        if az_min <= az_max:
            return az_min <= az <= az_max
        return az >= az_min or az <= az_max

    def contains_array(self, az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
        """Vectorized bounds check for NumPy arrays of azimuth and elevation in degrees."""
        el_ok = (el_deg >= self.el_min_deg) & (el_deg <= self.el_max_deg)
        if self.is_full_azimuth:
            return el_ok
        az = np.mod(az_deg, 360.0)
        az_min = self.az_min_deg % 360.0
        az_max = self.az_max_deg % 360.0
        if az_min <= az_max:
            az_ok = (az >= az_min) & (az <= az_max)
        else:
            az_ok = (az >= az_min) | (az <= az_max)
        return el_ok & az_ok


@dataclass(frozen=True)
class ObserverConfig:
    """Geodetic coordinates of the ground-based laser setup."""

    lat_deg: float
    lon_deg: float
    elevation_m: float = 0.0

    def to_topos(self) -> GeographicPosition:
        return wgs84.latlon(
            latitude_degrees=self.lat_deg,
            longitude_degrees=self.lon_deg,
            elevation_m=self.elevation_m,
        )


@dataclass(frozen=True)
class SelectionConfig:
    """Tuning parameters for the two-stage funnel, ranking, and failover."""

    lookahead_window_s: float = 1200.0
    lookahead_samples: int = 61
    min_remaining_arc_s: float = 30.0
    arc_estimate_horizon_s: float = 600.0
    arc_estimate_step_s: float = 5.0
    blacklist_ttl_s: float = 120.0
    obstruct_cooldown_s: float = 2.5
    failover_min_separation_deg: float = 25.0
    zenith_avoidance_deg: float = 75.0
    weight_remaining_duration: float = 1.0
    weight_slew_angle: float = 0.5
    weight_zenith_penalty: float = 0.5
    weight_failover_separation: float = 2.0
    empty_rescan_interval_s: float = 1.0


@dataclass(frozen=True)
class SatelliteObservation:
    """Instantaneous topocentric observation in local ENU frame."""

    norad_id: int
    name: str
    az_deg: float
    el_deg: float
    distance_km: float
    enu_vector: tuple[float, float, float]


@dataclass(frozen=True)
class CandidateInfo:
    """Evaluated candidate satellite for selection or failover."""

    observation: SatelliteObservation
    remaining_arc_s: float
    peak_el_deg: float
    slew_angle_deg: float
    separation_from_obstructed_deg: float | None
    meets_failover_separation: bool
    score: float


@dataclass(frozen=True)
class StepResult:
    """Output of a single 20 Hz TargetManager update."""

    observation: SatelliteObservation | None
    enu_vector: tuple[float, float, float]
    remaining_arc_s: float | None
    event: str
    active_blacklist: list[int]


@dataclass(frozen=True)
class ObstructResult:
    """Outcome of handling an obstruction failover trigger."""

    accepted: bool
    reason: str
    previous_norad_id: int | None
    new_observation: SatelliteObservation | None
    remaining_arc_s: float | None
    separation_deg: float | None
    cooldown_remaining_s: float = 0.0


def enu_from_az_el(az_deg: float, el_deg: float) -> tuple[float, float, float]:
    """Convert topocentric azimuth (deg CW from N) and elevation (deg) to unit ENU."""
    az_rad = math.radians(az_deg)
    el_rad = math.radians(el_deg)
    cos_el = math.cos(el_rad)
    e = cos_el * math.sin(az_rad)
    n = cos_el * math.cos(az_rad)
    u = math.sin(el_rad)
    norm = math.sqrt(e * e + n * n + u * u)
    if norm <= 0.0:
        return (0.0, 0.0, 0.0)
    return (e / norm, n / norm, u / norm)


def angular_separation_deg(
    v1: Sequence[float], v2: Sequence[float]
) -> float:
    """Return the angle in degrees [0, 180] between two unit 3D vectors."""
    dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
    dot = max(-1.0, min(1.0, dot))
    return math.degrees(math.acos(dot))


def create_offline_timescale() -> Timescale:
    """Create a Skyfield Timescale using bundled tables only (zero network access)."""
    return load.timescale(builtin=True)


def _validate_omm_csv_bytes(payload: bytes) -> None:
    """Verify downloaded bytes represent a non-empty CelesTrak OMM CSV."""
    text = payload.decode("utf-8-sig", errors="replace")
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames:
        raise ValueError("Downloaded CSV has no header row")
    fields = set(reader.fieldnames)
    if "NORAD_CAT_ID" not in fields or "MEAN_MOTION" not in fields:
        raise ValueError(
            f"Downloaded CSV missing OMM columns; got {sorted(fields)[:8]}"
        )
    try:
        first_row = next(reader)
    except StopIteration as exc:
        raise ValueError("Downloaded CSV contains header only and zero rows") from exc
    if not first_row.get("NORAD_CAT_ID"):
        raise ValueError("First OMM row is missing NORAD_CAT_ID")


def ensure_omm_csv(
    cache_path: str | Path,
    url: str = DEFAULT_CELESTRAK_URL,
    ttl_hours: float = 12.0,
    timeout_s: float = 10.0,
    offline_only: bool = False,
    now_unix: float | None = None,
) -> tuple[Path, str]:
    """Ensure a local CelesTrak OMM CSV cache exists, refreshing only if stale.

    Returns (resolved_cache_path, source_status) where source_status is one of:
    'fresh_cache', 'offline_cache', 'downloaded', or 'stale_cache_fallback'.
    """
    path = Path(cache_path).expanduser()
    now = time.time() if now_unix is None else now_unix
    has_cache = path.is_file() and path.stat().st_size > 0

    if has_cache:
        age_s = max(0.0, now - path.stat().st_mtime)
        if offline_only:
            return path, "offline_cache"
        if age_s <= ttl_hours * 3600.0:
            return path, "fresh_cache"

    if offline_only:
        raise RuntimeError(
            f"offline_only=True and no cached OMM CSV exists at {path}"
        )

    tmp_path = path.with_name(f"{path.name}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "sat_tracker/0.1 (ROS2-offline-cache)"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = resp.read()
        _validate_omm_csv_bytes(payload)
        tmp_path.write_bytes(payload)
        os.replace(tmp_path, path)
        return path, "downloaded"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        if has_cache:
            logger.warning(
                "Failed to refresh OMM CSV from %s (%s); using stale cache at %s",
                url,
                exc,
                path,
            )
            return path, "stale_cache_fallback"
        raise RuntimeError(
            f"Failed to download OMM CSV from {url} and no cache exists at {path}: {exc}"
        ) from exc


def load_omm_catalog(
    csv_path: str | Path, ts: Timescale
) -> dict[int, EarthSatellite]:
    """Load OMM CSV rows via csv.DictReader and EarthSatellite.from_omm."""
    path = Path(csv_path).expanduser()
    catalog: dict[int, EarthSatellite] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            raw_id = (row.get("NORAD_CAT_ID") or "").strip()
            if not raw_id:
                continue
            try:
                norad_id = int(raw_id)
                sat = EarthSatellite.from_omm(ts, row)
            except (ValueError, KeyError, TypeError):
                continue
            catalog[norad_id] = sat
    return catalog


def observe_satellite(
    sat: EarthSatellite,
    norad_id: int,
    observer: GeographicPosition,
    t_now: Time,
) -> SatelliteObservation:
    """Propagate a single satellite at t_now into local ENU az/el/vector."""
    alt, az, distance = (sat - observer).at(t_now).altaz()
    az_deg = float(az.degrees) % 360.0
    el_deg = float(alt.degrees)
    dist_km = float(distance.km)
    return SatelliteObservation(
        norad_id=norad_id,
        name=(sat.name or f"NORAD-{norad_id}").strip(),
        az_deg=az_deg,
        el_deg=el_deg,
        distance_km=dist_km,
        enu_vector=enu_from_az_el(az_deg, el_deg),
    )


def build_shortlist(
    catalog: Mapping[int, EarthSatellite],
    observer: GeographicPosition,
    bounds: WorkspaceBounds,
    ts: Timescale,
    t_now: Time,
    lookahead_window_s: float = 1200.0,
    lookahead_samples: int = 61,
) -> dict[int, EarthSatellite]:
    """Stage 1 funnel: scan catalog over lookahead window to find satellites entering bounds."""
    if not catalog:
        return {}
    samples = max(2, int(lookahead_samples))
    t_end = ts.tt_jd(t_now.tt + lookahead_window_s / 86400.0)
    t_grid = ts.linspace(t_now, t_end, samples)

    shortlist: dict[int, EarthSatellite] = {}
    for norad_id, sat in catalog.items():
        alt, az, _ = (sat - observer).at(t_grid).altaz()
        if bounds.contains_array(az.degrees, alt.degrees).any():
            shortlist[norad_id] = sat
    return shortlist


def estimate_remaining_arc(
    sat: EarthSatellite,
    norad_id: int,
    observer: GeographicPosition,
    bounds: WorkspaceBounds,
    ts: Timescale,
    t_now: Time,
    horizon_s: float = 600.0,
    step_s: float = 5.0,
) -> tuple[SatelliteObservation, float, float] | None:
    """Evaluate a satellite at t_now and estimate remaining contiguous time in bounds.

    Returns (current_observation, remaining_arc_s, peak_el_deg) if currently in bounds,
    or None if the satellite is outside bounds at t_now.
    """
    n_steps = max(2, int(math.ceil(horizon_s / step_s)) + 1)
    offsets_days = np.arange(n_steps, dtype=float) * (step_s / 86400.0)
    t_grid = ts.tt_jd(t_now.tt + offsets_days)

    alt, az, distance = (sat - observer).at(t_grid).altaz()
    az_arr = az.degrees
    el_arr = alt.degrees
    in_bounds = bounds.contains_array(az_arr, el_arr)

    if not bool(in_bounds[0]):
        return None

    # Find first index where satellite leaves bounds
    exits = np.flatnonzero(~in_bounds)
    if exits.size == 0:
        last_in_idx = n_steps - 1
    else:
        last_in_idx = int(exits[0]) - 1

    remaining_arc_s = float(last_in_idx) * step_s
    peak_el_deg = float(np.max(el_arr[: last_in_idx + 1]))

    az0 = float(az_arr[0]) % 360.0
    el0 = float(el_arr[0])
    dist0 = float(distance.km[0])
    obs = SatelliteObservation(
        norad_id=norad_id,
        name=(sat.name or f"NORAD-{norad_id}").strip(),
        az_deg=az0,
        el_deg=el0,
        distance_km=dist0,
        enu_vector=enu_from_az_el(az0, el0),
    )
    return obs, remaining_arc_s, peak_el_deg


def score_candidate(
    obs: SatelliteObservation,
    remaining_arc_s: float,
    peak_el_deg: float,
    config: SelectionConfig,
    current_enu: Sequence[float] | None = None,
    obstructed_enu: Sequence[float] | None = None,
) -> CandidateInfo:
    """Compute selection score for an in-bounds candidate."""
    duration_norm = min(remaining_arc_s, config.arc_estimate_horizon_s) / max(
        1.0, config.arc_estimate_horizon_s
    )

    slew_deg = 0.0
    if current_enu is not None:
        slew_deg = angular_separation_deg(obs.enu_vector, current_enu)
    slew_norm = slew_deg / 180.0

    # Penalize passes near 90 deg zenith (harder for Az/El turret + high angular rate)
    zenith_ref = min(89.0, config.zenith_avoidance_deg)
    if peak_el_deg > zenith_ref:
        zenith_penalty = (peak_el_deg - zenith_ref) / (90.0 - zenith_ref)
    else:
        zenith_penalty = 0.0

    sep_deg: float | None = None
    meets_sep = True
    sep_bonus = 0.0
    if obstructed_enu is not None:
        sep_deg = angular_separation_deg(obs.enu_vector, obstructed_enu)
        meets_sep = sep_deg >= config.failover_min_separation_deg
        sep_bonus = config.weight_failover_separation * min(sep_deg, 90.0) / 90.0
        # Strong tier bonus so any candidate >= failover_min_separation_deg outranks closer ones
        if meets_sep:
            sep_bonus += 10.0

    score = (
        config.weight_remaining_duration * duration_norm
        - config.weight_slew_angle * slew_norm
        - config.weight_zenith_penalty * zenith_penalty
        + sep_bonus
    )

    return CandidateInfo(
        observation=obs,
        remaining_arc_s=remaining_arc_s,
        peak_el_deg=peak_el_deg,
        slew_angle_deg=slew_deg,
        separation_from_obstructed_deg=sep_deg,
        meets_failover_separation=meets_sep,
        score=score,
    )


def select_best_candidate(
    shortlist: Mapping[int, EarthSatellite],
    observer: GeographicPosition,
    bounds: WorkspaceBounds,
    ts: Timescale,
    t_now: Time,
    config: SelectionConfig,
    excluded_ids: set[int] | None = None,
    current_enu: Sequence[float] | None = None,
    obstructed_enu: Sequence[float] | None = None,
) -> CandidateInfo | None:
    """Rank all valid in-bounds shortlisted satellites and return the top candidate."""
    excluded = excluded_ids or set()
    candidates: list[CandidateInfo] = []

    for norad_id, sat in shortlist.items():
        if norad_id in excluded:
            continue
        # Fast single-instant check before evaluating the multi-minute arc grid
        obs_now = observe_satellite(sat, norad_id, observer, t_now)
        if not bounds.contains(obs_now.az_deg, obs_now.el_deg):
            continue
        est = estimate_remaining_arc(
            sat=sat,
            norad_id=norad_id,
            observer=observer,
            bounds=bounds,
            ts=ts,
            t_now=t_now,
            horizon_s=config.arc_estimate_horizon_s,
            step_s=config.arc_estimate_step_s,
        )
        if est is None:
            continue
        obs, remaining_arc_s, peak_el_deg = est
        if remaining_arc_s < config.min_remaining_arc_s:
            continue
        candidates.append(
            score_candidate(
                obs=obs,
                remaining_arc_s=remaining_arc_s,
                peak_el_deg=peak_el_deg,
                config=config,
                current_enu=current_enu,
                obstructed_enu=obstructed_enu,
            )
        )

    if not candidates:
        return None
    candidates.sort(key=lambda c: c.score, reverse=True)
    return candidates[0]


@dataclass
class TargetManager:
    """Stateful satellite tracker managing shortlist, active target, blacklist, and cooldown."""

    observer_config: ObserverConfig
    bounds: WorkspaceBounds
    config: SelectionConfig
    ts: Timescale = field(default_factory=create_offline_timescale)
    catalog: dict[int, EarthSatellite] = field(default_factory=dict)
    shortlist: dict[int, EarthSatellite] = field(default_factory=dict)

    active_norad_id: int | None = None
    active_obs: SatelliteObservation | None = None
    active_exit_sim_s: float | None = None
    blacklist: dict[int, float] = field(default_factory=dict)
    last_obstruct_mono_s: float | None = None
    last_empty_scan_sim_s: float | None = None
    observer_topos: GeographicPosition = field(init=False)

    def __post_init__(self) -> None:
        self.observer_topos = self.observer_config.to_topos()

    def set_catalog_and_shortlist(
        self,
        catalog: dict[int, EarthSatellite],
        shortlist: dict[int, EarthSatellite],
    ) -> None:
        """Replace catalog and shortlist atomically."""
        self.catalog = catalog
        self.shortlist = shortlist
        # Keep active_norad_id valid if it's still in catalog
        if self.active_norad_id is not None and self.active_norad_id in catalog:
            if self.active_norad_id not in shortlist:
                self.shortlist[self.active_norad_id] = catalog[self.active_norad_id]

    def set_shortlist(self, shortlist: dict[int, EarthSatellite]) -> None:
        """Replace shortlist while keeping any currently tracked satellite."""
        self.shortlist = shortlist
        if (
            self.active_norad_id is not None
            and self.active_norad_id in self.catalog
            and self.active_norad_id not in self.shortlist
        ):
            self.shortlist[self.active_norad_id] = self.catalog[self.active_norad_id]

    def _prune_blacklist(self, now_sim_s: float) -> None:
        expired = [nid for nid, exp in self.blacklist.items() if exp <= now_sim_s]
        for nid in expired:
            del self.blacklist[nid]

    def active_blacklist_ids(self, now_sim_s: float) -> list[int]:
        self._prune_blacklist(now_sim_s)
        return sorted(self.blacklist.keys())

    def _activate_candidate(
        self, candidate: CandidateInfo | None, now_sim_s: float
    ) -> None:
        if candidate is None:
            self.active_norad_id = None
            self.active_obs = None
            self.active_exit_sim_s = None
        else:
            self.active_norad_id = candidate.observation.norad_id
            self.active_obs = candidate.observation
            self.active_exit_sim_s = now_sim_s + candidate.remaining_arc_s

    def _remaining_s(self, now_sim_s: float) -> float | None:
        if self.active_exit_sim_s is None:
            return None
        return max(0.0, self.active_exit_sim_s - now_sim_s)

    def step(self, t_now: Time, now_sim_s: float) -> StepResult:
        """Advance tracking by one tick (20 Hz fast path propagates only active satellite)."""
        self._prune_blacklist(now_sim_s)

        prev_enu: tuple[float, float, float] | None = None
        event = "tracking"

        if self.active_norad_id is not None:
            sat = self.shortlist.get(self.active_norad_id) or self.catalog.get(
                self.active_norad_id
            )
            if sat is not None and self.active_norad_id not in self.blacklist:
                obs = observe_satellite(
                    sat, self.active_norad_id, self.observer_topos, t_now
                )
                if self.bounds.contains(obs.az_deg, obs.el_deg):
                    self.active_obs = obs
                    return StepResult(
                        observation=obs,
                        enu_vector=obs.enu_vector,
                        remaining_arc_s=self._remaining_s(now_sim_s),
                        event="tracking",
                        active_blacklist=sorted(self.blacklist.keys()),
                    )
                prev_enu = obs.enu_vector
                event = "exit_bounds"
            else:
                event = "target_invalidated"

            self.active_norad_id = None
            self.active_obs = None
            self.active_exit_sim_s = None
        else:
            event = "startup"

        # Rate-limit scanning shortlist when no target is currently overhead
        if (
            event == "startup"
            and self.last_empty_scan_sim_s is not None
            and abs(now_sim_s - self.last_empty_scan_sim_s)
            < self.config.empty_rescan_interval_s
        ):
            return StepResult(
                observation=None,
                enu_vector=(0.0, 0.0, 0.0),
                remaining_arc_s=None,
                event="no_target",
                active_blacklist=sorted(self.blacklist.keys()),
            )

        best = select_best_candidate(
            shortlist=self.shortlist,
            observer=self.observer_topos,
            bounds=self.bounds,
            ts=self.ts,
            t_now=t_now,
            config=self.config,
            excluded_ids=set(self.blacklist.keys()),
            current_enu=prev_enu,
            obstructed_enu=None,
        )
        self._activate_candidate(best, now_sim_s)

        if best is None:
            self.last_empty_scan_sim_s = now_sim_s
            return StepResult(
                observation=None,
                enu_vector=(0.0, 0.0, 0.0),
                remaining_arc_s=None,
                event="no_target" if event == "startup" else f"{event}_no_target",
                active_blacklist=sorted(self.blacklist.keys()),
            )

        self.last_empty_scan_sim_s = None
        return StepResult(
            observation=best.observation,
            enu_vector=best.observation.enu_vector,
            remaining_arc_s=best.remaining_arc_s,
            event=f"selected_{event}",
            active_blacklist=sorted(self.blacklist.keys()),
        )

    def handle_obstruct(
        self,
        t_now: Time,
        now_sim_s: float,
        now_mono_s: float,
    ) -> ObstructResult:
        """Blacklist the active target and fail over to a spatially separated backup."""
        self._prune_blacklist(now_sim_s)

        if self.last_obstruct_mono_s is not None:
            elapsed = now_mono_s - self.last_obstruct_mono_s
            if elapsed < self.config.obstruct_cooldown_s:
                remaining = self.config.obstruct_cooldown_s - elapsed
                return ObstructResult(
                    accepted=False,
                    reason="cooldown",
                    previous_norad_id=self.active_norad_id,
                    new_observation=self.active_obs,
                    remaining_arc_s=self._remaining_s(now_sim_s),
                    separation_deg=None,
                    cooldown_remaining_s=remaining,
                )

        if self.active_norad_id is None:
            return ObstructResult(
                accepted=False,
                reason="no_active_target",
                previous_norad_id=None,
                new_observation=None,
                remaining_arc_s=None,
                separation_deg=None,
            )

        self.last_obstruct_mono_s = now_mono_s
        prev_id = self.active_norad_id
        obstructed_enu = self.active_obs.enu_vector if self.active_obs else None

        # Refresh exact obstructed pointing vector at t_now if possible
        sat = self.shortlist.get(prev_id) or self.catalog.get(prev_id)
        if sat is not None:
            obstructed_enu = observe_satellite(
                sat, prev_id, self.observer_topos, t_now
            ).enu_vector

        self.blacklist[prev_id] = now_sim_s + self.config.blacklist_ttl_s
        self.active_norad_id = None
        self.active_obs = None
        self.active_exit_sim_s = None

        best = select_best_candidate(
            shortlist=self.shortlist,
            observer=self.observer_topos,
            bounds=self.bounds,
            ts=self.ts,
            t_now=t_now,
            config=self.config,
            excluded_ids=set(self.blacklist.keys()),
            current_enu=obstructed_enu,
            obstructed_enu=obstructed_enu,
        )
        self._activate_candidate(best, now_sim_s)

        if best is None:
            return ObstructResult(
                accepted=True,
                reason="no_backup_available",
                previous_norad_id=prev_id,
                new_observation=None,
                remaining_arc_s=None,
                separation_deg=None,
            )

        return ObstructResult(
            accepted=True,
            reason="switched",
            previous_norad_id=prev_id,
            new_observation=best.observation,
            remaining_arc_s=best.remaining_arc_s,
            separation_deg=best.separation_from_obstructed_deg,
        )
