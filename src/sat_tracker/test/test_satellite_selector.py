"""Unit tests for the pure-Python satellite_selector module."""

from __future__ import annotations

import math
import os
import time
import urllib.error
from datetime import datetime, timezone

import numpy as np
import pytest

from sat_tracker.satellite_selector import (
    ObserverConfig,
    SatelliteObservation,
    SelectionConfig,
    TargetManager,
    WorkspaceBounds,
    angular_separation_deg,
    build_shortlist,
    create_offline_timescale,
    ensure_omm_csv,
    enu_from_az_el,
    load_omm_catalog,
    score_candidate,
)

SAMPLE_OMM_HEADER = (
    "OBJECT_NAME,OBJECT_ID,EPOCH,MEAN_MOTION,ECCENTRICITY,INCLINATION,"
    "RA_OF_ASC_NODE,ARG_OF_PERICENTER,MEAN_ANOMALY,EPHEMERIS_TYPE,"
    "CLASSIFICATION_TYPE,NORAD_CAT_ID,ELEMENT_SET_NO,REV_AT_EPOCH,"
    "BSTAR,MEAN_MOTION_DOT,MEAN_MOTION_DDOT"
)

# Synthetic LEO satellites at ~550 km altitude
SAMPLE_OMM_ROWS = [
    (
        "STARLINK-1001,2020-001A,2026-12-01T12:00:00.000000,15.05500000,"
        "0.0001500,53.0000,10.0000,90.0000,0.0000,0,U,44713,999,1000,"
        "0.00010000,0.00001000,0"
    ),
    (
        "STARLINK-1002,2020-001B,2026-12-01T12:00:00.000000,15.05500000,"
        "0.0001500,53.0000,10.0000,90.0000,180.0000,0,U,44714,999,1000,"
        "0.00010000,0.00001000,0"
    ),
]


def _write_sample_csv(path) -> None:
    content = "\n".join([SAMPLE_OMM_HEADER, *SAMPLE_OMM_ROWS]) + "\n"
    path.write_text(content, encoding="utf-8")


def test_workspace_bounds_standard_and_wraparound() -> None:
    bounds_wrap = WorkspaceBounds(
        el_min_deg=20.0, el_max_deg=82.0, az_min_deg=310.0, az_max_deg=50.0
    )
    assert bounds_wrap.contains(359.0, 45.0)
    assert bounds_wrap.contains(0.0, 45.0)
    assert bounds_wrap.contains(310.0, 20.0)
    assert bounds_wrap.contains(50.0, 82.0)
    assert not bounds_wrap.contains(51.0, 45.0)
    assert not bounds_wrap.contains(309.0, 45.0)
    assert not bounds_wrap.contains(0.0, 19.9)
    assert not bounds_wrap.contains(0.0, 82.1)

    az_arr = np.array([310.0, 0.0, 50.0, 180.0, 10.0])
    el_arr = np.array([30.0, 30.0, 30.0, 30.0, 10.0])
    mask = bounds_wrap.contains_array(az_arr, el_arr)
    assert mask.tolist() == [True, True, True, False, False]

    bounds_full = WorkspaceBounds(
        el_min_deg=10.0, el_max_deg=85.0, az_min_deg=0.0, az_max_deg=360.0
    )
    assert bounds_full.is_full_azimuth
    assert bounds_full.contains(180.0, 50.0)


def test_enu_and_angular_separation() -> None:
    north = enu_from_az_el(0.0, 0.0)
    east = enu_from_az_el(90.0, 0.0)
    zenith = enu_from_az_el(123.0, 90.0)

    assert math.isclose(north[0], 0.0, abs_tol=1e-9)
    assert math.isclose(north[1], 1.0, abs_tol=1e-9)
    assert math.isclose(north[2], 0.0, abs_tol=1e-9)

    assert math.isclose(east[0], 1.0, abs_tol=1e-9)
    assert math.isclose(east[1], 0.0, abs_tol=1e-9)

    assert math.isclose(zenith[2], 1.0, abs_tol=1e-9)

    assert math.isclose(angular_separation_deg(north, east), 90.0, abs_tol=1e-6)
    assert math.isclose(angular_separation_deg(north, north), 0.0, abs_tol=1e-6)
    assert math.isclose(angular_separation_deg(north, zenith), 90.0, abs_tol=1e-6)


def test_ensure_omm_csv_cache_and_offline_fallback(tmp_path, monkeypatch) -> None:
    cache_file = tmp_path / "starlink.csv"
    _write_sample_csv(cache_file)

    now = time.time()
    # Fresh cache should not attempt any network request
    def _fail_urlopen(*args, **kwargs):
        raise AssertionError("Network should not be called when cache is fresh")

    monkeypatch.setattr("urllib.request.urlopen", _fail_urlopen)
    resolved, status = ensure_omm_csv(
        cache_file, ttl_hours=12.0, now_unix=now
    )
    assert resolved == cache_file
    assert status == "fresh_cache"

    # Make cache stale (24h old) and simulate offline failure -> stale fallback
    old_mtime = now - 24.0 * 3600.0
    os.utime(cache_file, (old_mtime, old_mtime))

    def _offline_urlopen(*args, **kwargs):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", _offline_urlopen)
    resolved, status = ensure_omm_csv(
        cache_file, ttl_hours=12.0, now_unix=now
    )
    assert resolved == cache_file
    assert status == "stale_cache_fallback"

    # Missing cache + offline_only=True should raise
    with pytest.raises(RuntimeError):
        ensure_omm_csv(tmp_path / "missing.csv", offline_only=True)


def test_score_candidate_prefers_failover_separation() -> None:
    cfg = SelectionConfig(
        failover_min_separation_deg=25.0,
        zenith_avoidance_deg=75.0,
    )
    obstructed_vec = enu_from_az_el(0.0, 45.0)

    # Close candidate (only ~10 deg away, even with longer remaining arc)
    obs_close = SatelliteObservation(
        norad_id=1,
        name="CLOSE",
        az_deg=10.0,
        el_deg=45.0,
        distance_km=600.0,
        enu_vector=enu_from_az_el(10.0, 45.0),
    )
    # Separated candidate (~45 deg away, shorter remaining arc)
    obs_far = SatelliteObservation(
        norad_id=2,
        name="FAR",
        az_deg=65.0,
        el_deg=45.0,
        distance_km=600.0,
        enu_vector=enu_from_az_el(65.0, 45.0),
    )

    cand_close = score_candidate(
        obs_close, 500.0, 50.0, cfg, current_enu=obstructed_vec, obstructed_enu=obstructed_vec
    )
    cand_far = score_candidate(
        obs_far, 120.0, 50.0, cfg, current_enu=obstructed_vec, obstructed_enu=obstructed_vec
    )

    assert not cand_close.meets_failover_separation
    assert cand_far.meets_failover_separation
    assert cand_far.score > cand_close.score


def test_load_omm_catalog_and_target_manager_obstruct_cooldown(tmp_path) -> None:
    csv_path = tmp_path / "starlink.csv"
    _write_sample_csv(csv_path)

    ts = create_offline_timescale()
    catalog = load_omm_catalog(csv_path, ts)
    assert set(catalog.keys()) == {44713, 44714}

    t0 = ts.from_datetime(datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc))
    # Subpoint of synthetic STARLINK-1001 at t0 so both test satellites enter bounds
    observer_cfg = ObserverConfig(lat_deg=53.15, lon_deg=-150.36, elevation_m=0.0)

    # Full sky above horizon so synthetic satellites can be verified cleanly
    bounds = WorkspaceBounds(
        el_min_deg=0.0, el_max_deg=90.0, az_min_deg=0.0, az_max_deg=360.0
    )
    shortlist = build_shortlist(
        catalog=catalog,
        observer=observer_cfg.to_topos(),
        bounds=bounds,
        ts=ts,
        t_now=t0,
        lookahead_window_s=3600.0,
        lookahead_samples=121,
    )
    assert len(shortlist) >= 1

    mgr = TargetManager(
        observer_config=observer_cfg,
        bounds=bounds,
        config=SelectionConfig(
            min_remaining_arc_s=5.0,
            blacklist_ttl_s=120.0,
            obstruct_cooldown_s=2.5,
        ),
        ts=ts,
    )
    mgr.set_catalog_and_shortlist(catalog, shortlist)

    # First step with explicit synthetic active target to test obstruct + cooldown deterministically
    first_id = next(iter(catalog.keys()))
    mgr.active_norad_id = first_id
    obs = SatelliteObservation(
        norad_id=first_id,
        name=catalog[first_id].name,
        az_deg=10.0,
        el_deg=45.0,
        distance_km=600.0,
        enu_vector=enu_from_az_el(10.0, 45.0),
    )
    mgr.active_obs = obs
    mgr.active_exit_sim_s = 1000.0 + 300.0

    res1 = mgr.handle_obstruct(t_now=t0, now_sim_s=1000.0, now_mono_s=10.0)
    assert res1.accepted is True
    assert res1.previous_norad_id == first_id
    assert first_id in mgr.active_blacklist_ids(1000.0)

    # Second call 1.0s later must be rejected by 2.5s cooldown
    res2 = mgr.handle_obstruct(t_now=t0, now_sim_s=1001.0, now_mono_s=11.0)
    assert res2.accepted is False
    assert res2.reason == "cooldown"

    # Blacklist expires after TTL (120s)
    assert first_id not in mgr.active_blacklist_ids(1120.5)
