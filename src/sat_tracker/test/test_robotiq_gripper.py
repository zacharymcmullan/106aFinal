"""Unit tests for the pure-Python robotiq_gripper module."""

from __future__ import annotations

import threading

from sat_tracker.robotiq_gripper import (
    RobotiqConfig,
    RobotiqGripperClient,
    clamp_u8,
    format_move_command,
    resolve_gripper_host,
)


class _FakeSocket:
    def __init__(self, log: list[tuple[str, int, bytes]], event: threading.Event) -> None:
        self._log = log
        self._event = event
        self._addr: tuple[str, int] = ("", 0)
        self._chunks: list[bytes] = []

    def __enter__(self) -> _FakeSocket:
        return self

    def __exit__(self, *args) -> None:
        return None

    def settimeout(self, timeout: float) -> None:
        self._timeout = timeout

    def connect(self, addr: tuple[str, int]) -> None:
        self._addr = addr

    def sendall(self, data: bytes) -> None:
        self._chunks.append(data)
        self._log.append((self._addr[0], self._addr[1], data))
        self._event.set()


def test_clamp_and_format_move_command() -> None:
    assert clamp_u8(-5) == 0
    assert clamp_u8(128) == 128
    assert clamp_u8(999) == 255

    cmd = format_move_command(pos=155, speed=120, force=25)
    assert cmd == b"SET SPE 120\nSET FOR 25\nSET GTO 1\nSET POS 155\n"

    clamped = format_move_command(pos=300, speed=-1, force=260)
    assert clamped == b"SET SPE 0\nSET FOR 255\nSET GTO 1\nSET POS 255\n"


def test_resolve_gripper_host(monkeypatch) -> None:
    monkeypatch.setenv("EE106_UR_ROBOT_IP", "192.168.1.55")
    assert resolve_gripper_host("") == "192.168.1.55"
    assert resolve_gripper_host("10.0.0.5") == "10.0.0.5"

    monkeypatch.delenv("EE106_UR_ROBOT_IP", raising=False)
    assert resolve_gripper_host("") == ""


def test_robotiq_client_sync_and_async_moves() -> None:
    sent: list[tuple[str, int, bytes]] = []
    ev = threading.Event()

    def _factory(*args, **kwargs):
        return _FakeSocket(sent, ev)

    errors: list[str] = []
    client = RobotiqGripperClient(
        RobotiqConfig(host="192.168.1.77", port=63352, force=20, speed=140),
        socket_factory=_factory,
        on_error=errors.append,
    )
    try:
        assert client.send_move_sync(110) is True
        assert sent[-1] == (
            "192.168.1.77",
            63352,
            b"SET SPE 140\nSET FOR 20\nSET GTO 1\nSET POS 110\n",
        )

        ev.clear()
        client.send_move_async(165)
        assert ev.wait(timeout=1.0)
        assert sent[-1] == (
            "192.168.1.77",
            63352,
            b"SET SPE 140\nSET FOR 20\nSET GTO 1\nSET POS 165\n",
        )
        assert errors == []
    finally:
        client.close()


def test_robotiq_client_handles_missing_host_and_socket_errors(monkeypatch) -> None:
    monkeypatch.delenv("EE106_UR_ROBOT_IP", raising=False)
    errors: list[str] = []

    def _failing_factory(*args, **kwargs):
        raise OSError("connection refused")

    client_no_host = RobotiqGripperClient(
        RobotiqConfig(host=""),
        socket_factory=_failing_factory,
        on_error=errors.append,
    )
    try:
        assert client_no_host.send_move_sync(100) is False
        assert len(errors) == 1
    finally:
        client_no_host.close()

    errors.clear()
    client_bad_sock = RobotiqGripperClient(
        RobotiqConfig(host="192.168.1.77"),
        socket_factory=_failing_factory,
        on_error=errors.append,
    )
    try:
        assert client_bad_sock.send_move_sync(100) is False
        assert len(errors) == 1
        assert "connection refused" in errors[0]
    finally:
        client_bad_sock.close()
