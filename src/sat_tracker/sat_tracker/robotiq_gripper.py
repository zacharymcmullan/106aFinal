"""Pure-Python, ROS-free Robotiq URCap socket client and interactive calibrator."""

from __future__ import annotations

import logging
import os
import socket
import threading
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)

DEFAULT_ROBOTIQ_PORT = 63352


def clamp_u8(value: int) -> int:
    """Clamp an integer command value into Robotiq's [0, 255] range."""
    return max(0, min(255, int(value)))


def resolve_gripper_host(configured_host: str = "") -> str:
    """Return configured_host if non-empty, else EE106_UR_ROBOT_IP from env."""
    host = configured_host.strip()
    if host:
        return host
    return os.environ.get("EE106_UR_ROBOT_IP", "").strip()


def format_move_command(pos: int, speed: int, force: int) -> bytes:
    """Format an absolute Robotiq ASCII socket command with speed and force."""
    p = clamp_u8(pos)
    s = clamp_u8(speed)
    f = clamp_u8(force)
    return f"SET SPE {s}\nSET FOR {f}\nSET GTO 1\nSET POS {p}\n".encode("ascii")


@dataclass(frozen=True)
class RobotiqConfig:
    """Configuration for Robotiq gripper laser-button actuation."""

    host: str = ""
    port: int = DEFAULT_ROBOTIQ_PORT
    release_pos: int = 100
    press_pos: int = 160
    force: int = 25
    speed: int = 150
    timeout_s: float = 0.5


class RobotiqGripperClient:
    """Non-blocking, coalescing TCP client for Robotiq URCap port 63352."""

    def __init__(
        self,
        config: RobotiqConfig,
        socket_factory: Callable[..., socket.socket] = socket.socket,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self._config = config
        self._socket_factory = socket_factory
        self._on_error = on_error

        self._cv = threading.Condition()
        self._io_lock = threading.Lock()
        self._pending_pos: int | None = None
        self._stopped = False
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    @property
    def host(self) -> str:
        return resolve_gripper_host(self._config.host)

    def _report_error(self, message: str) -> None:
        if self._on_error is not None:
            self._on_error(message)
        else:
            logger.warning(message)

    def _send_bytes_sync(self, payload: bytes) -> bool:
        host = self.host
        if not host:
            self._report_error(
                "No gripper host configured and EE106_UR_ROBOT_IP is unset"
            )
            return False

        try:
            with self._io_lock:
                with self._socket_factory(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.settimeout(self._config.timeout_s)
                    sock.connect((host, int(self._config.port)))
                    sock.sendall(payload)
            return True
        except OSError as exc:
            self._report_error(
                f"Robotiq socket error ({host}:{self._config.port}): {exc}"
            )
            return False

    def _worker_loop(self) -> None:
        while True:
            with self._cv:
                while self._pending_pos is None and not self._stopped:
                    self._cv.wait()
                if self._stopped:
                    return
                pos = self._pending_pos
                self._pending_pos = None

            if pos is not None:
                payload = format_move_command(
                    pos=pos,
                    speed=self._config.speed,
                    force=self._config.force,
                )
                self._send_bytes_sync(payload)

    def send_move_async(self, pos: int) -> None:
        """Queue a non-blocking move, coalescing to the latest requested position."""
        with self._cv:
            if self._stopped:
                return
            self._pending_pos = clamp_u8(pos)
            self._cv.notify()

    def send_move_sync(self, pos: int) -> bool:
        """Cancel any queued async move and send a position synchronously."""
        with self._cv:
            self._pending_pos = None
        payload = format_move_command(
            pos=pos,
            speed=self._config.speed,
            force=self._config.force,
        )
        return self._send_bytes_sync(payload)

    def query_pos_sync(self) -> str | None:
        """Query the gripper's current position string (e.g. 'POS 120')."""
        host = self.host
        if not host:
            return None
        try:
            with self._io_lock:
                with self._socket_factory(socket.AF_INET, socket.SOCK_STREAM) as sock:
                    sock.settimeout(self._config.timeout_s)
                    sock.connect((host, int(self._config.port)))
                    sock.sendall(b"GET POS\n")
                    return sock.recv(1024).decode("ascii", errors="replace").strip()
        except OSError as exc:
            self._report_error(
                f"Robotiq query error ({host}:{self._config.port}): {exc}"
            )
            return None

    def close(self) -> None:
        """Stop the background worker thread cleanly."""
        with self._cv:
            self._stopped = True
            self._pending_pos = None
            self._cv.notify_all()
        self._worker.join(timeout=1.0)


def run_interactive_calibrator() -> None:
    """Interactive terminal tool to find safe release/press gripper positions."""
    host = resolve_gripper_host("")
    if not host:
        print(
            "Error: EE106_UR_ROBOT_IP is not set. Run inside `distrobox enter ros2` "
            "after `ur7e_utils enable comms` (or export EE106_UR_ROBOT_IP=<robot_ip>)."
        )
        return

    force = 25
    speed = 100
    pos = 0

    client = RobotiqGripperClient(
        RobotiqConfig(host=host, force=force, speed=speed)
    )
    current = client.query_pos_sync()
    print(f"Connected target: {host}:{DEFAULT_ROBOTIQ_PORT} (current: {current or 'unknown'})")
    if current and current.upper().startswith("POS"):
        parts = current.split()
        if len(parts) >= 2 and parts[1].isdigit():
            pos = clamp_u8(int(parts[1]))

    print(
        "\nCommands:\n"
        "  <0..255>   move to exact POS (0=open, 255=closed)\n"
        "  + / -      nudge POS by +5 / -5\n"
        "  ++ / --    nudge POS by +1 / -1 (fine tuning)\n"
        "  f <0..255> set gentle grip force (current: 25)\n"
        "  s <0..255> set speed (current: 100)\n"
        "  r / p      save current POS as release / press\n"
        "  q          quit (moves to saved release_pos if set)\n"
    )

    saved_release: int | None = None
    saved_press: int | None = None

    try:
        while True:
            raw = input(f"[pos={pos}, force={force}, speed={speed}]> ").strip().lower()
            if not raw:
                continue
            if raw == "q":
                break
            if raw == "+":
                pos = clamp_u8(pos + 5)
            elif raw == "-":
                pos = clamp_u8(pos - 5)
            elif raw == "++":
                pos = clamp_u8(pos + 1)
            elif raw == "--":
                pos = clamp_u8(pos - 1)
            elif raw == "r":
                saved_release = pos
                print(f"Saved gripper_release_pos: {saved_release}")
                continue
            elif raw == "p":
                saved_press = pos
                print(f"Saved gripper_press_pos: {saved_press}")
                continue
            elif raw.startswith("f "):
                try:
                    force = clamp_u8(int(raw.split()[1]))
                    client = _rebuild_client(client, host, force, speed)
                    print(f"Force set to {force}")
                except (IndexError, ValueError):
                    print("Usage: f <0..255>")
                continue
            elif raw.startswith("s "):
                try:
                    speed = clamp_u8(int(raw.split()[1]))
                    client = _rebuild_client(client, host, force, speed)
                    print(f"Speed set to {speed}")
                except (IndexError, ValueError):
                    print("Usage: s <0..255>")
                continue
            elif raw.isdigit():
                pos = clamp_u8(int(raw))
            else:
                print("Unknown command. Type 0..255, +/-, ++/--, f <n>, s <n>, r, p, or q.")
                continue

            client.send_move_sync(pos)
            print(f"  -> sent POS={pos} (FOR={force}, SPE={speed}) | readback: {client.query_pos_sync()}")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if saved_release is not None:
            print(f"Returning gripper to release_pos={saved_release}...")
            client.send_move_sync(saved_release)
        client.close()

    if saved_release is not None or saved_press is not None:
        print("\nPaste into src/sat_tracker/config/tracker_params.yaml:")
        print(f"    laser_mode: \"robotiq_socket\"")
        if saved_release is not None:
            print(f"    gripper_release_pos: {saved_release}")
        if saved_press is not None:
            print(f"    gripper_press_pos: {saved_press}")
        print(f"    gripper_force: {force}")
        print(f"    gripper_speed: {speed}")


def _rebuild_client(
    old_client: RobotiqGripperClient, host: str, force: int, speed: int
) -> RobotiqGripperClient:
    old_client.close()
    return RobotiqGripperClient(RobotiqConfig(host=host, force=force, speed=speed))


def main() -> None:
    run_interactive_calibrator()


if __name__ == "__main__":
    main()
