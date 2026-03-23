from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from threading import RLock

import numpy as np

from lockon.dynamixel.contronller import DualDynamixelController, DynamixelConfig


DXL_TICKS_PER_REV = 4096.0
DXL_POSITION_RAD_PER_TICK = (2.0 * np.pi) / DXL_TICKS_PER_REV
DXL_VELOCITY_RPM_PER_UNIT = 0.229
DXL_VELOCITY_RAD_PER_SEC_PER_UNIT = DXL_VELOCITY_RPM_PER_UNIT * (2.0 * np.pi / 60.0)
DXL_VELOCITY_LIMIT_RAW = 2047


@dataclass(frozen=True, slots=True)
class AxisCalibration:
    dxl_id: int
    joint_name: str
    sign: int = 1
    zero_tick: float = 2048.0
    zero_rad: float = 0.0
    joint_range_rad: float = float(np.pi)

    def __post_init__(self) -> None:
        if self.sign not in (-1, 1):
            raise ValueError(f"sign must be -1 or 1, got {self.sign}")
        if self.joint_range_rad <= 0.0:
            raise ValueError(f"joint_range_rad must be positive, got {self.joint_range_rad}")

    def ticks_to_radians(self, tick: float) -> float:
        return self.zero_rad + self.sign * (float(tick) - self.zero_tick) * DXL_POSITION_RAD_PER_TICK

    def radians_to_ticks(self, angle_rad: float) -> int:
        tick = self.zero_tick + self.sign * (float(angle_rad) - self.zero_rad) / DXL_POSITION_RAD_PER_TICK
        return int(np.rint(tick))

    def velocity_raw_to_radians_per_second(self, velocity_raw: float) -> float:
        return self.sign * float(velocity_raw) * DXL_VELOCITY_RAD_PER_SEC_PER_UNIT

    def clip_angle(self, angle_rad: float) -> float:
        low = self.zero_rad - self.joint_range_rad
        high = self.zero_rad + self.joint_range_rad
        return float(np.clip(angle_rad, low, high))


@dataclass(frozen=True, slots=True)
class XL330HybridConfig:
    device_name: str = "COM9"
    baudrate: int = 57600
    yaw_axis: AxisCalibration = AxisCalibration(dxl_id=2, joint_name="yaw_joint")
    pitch_axis: AxisCalibration = AxisCalibration(dxl_id=1, joint_name="pitch_joint")
    velocity_source: str = "register"
    command_mode: str = "incremental"
    sync_hz: float = 100.0

    def __post_init__(self) -> None:
        if self.velocity_source not in {"register", "diff", "fallback"}:
            raise ValueError(f"unsupported velocity_source: {self.velocity_source}")
        if self.command_mode not in {"incremental", "absolute"}:
            raise ValueError(f"unsupported command_mode: {self.command_mode}")
        if self.sync_hz <= 0.0:
            raise ValueError(f"sync_hz must be positive, got {self.sync_hz}")
        if self.yaw_axis.dxl_id == self.pitch_axis.dxl_id:
            raise ValueError("yaw_axis.dxl_id and pitch_axis.dxl_id must be different")

    @property
    def axes(self) -> tuple[AxisCalibration, AxisCalibration]:
        return (self.yaw_axis, self.pitch_axis)

    @property
    def sync_period_sec(self) -> float:
        return 1.0 / self.sync_hz


class XL330TurretBridge:
    def __init__(
        self,
        config: XL330HybridConfig,
        *,
        controller_factory: Callable[[DynamixelConfig], object] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self.controller_factory = controller_factory or DualDynamixelController
        self.clock = clock or time.monotonic
        self._controller: object | None = None
        self._is_open = False
        self._last_angles_rad: np.ndarray | None = None
        self._last_timestamp: float | None = None
        self._target_angles_rad: np.ndarray | None = None

    def open(self) -> None:
        if self._is_open:
            return
        controller = self.controller_factory(
            DynamixelConfig(
                device_name=self.config.device_name,
                baudrate=self.config.baudrate,
                dxl_ids=tuple(axis.dxl_id for axis in self.config.axes),
            )
        )
        controller.open()
        self._controller = controller
        self._is_open = True

    def close(self) -> None:
        if not self._is_open:
            return
        assert self._controller is not None
        self._controller.close()
        self._controller = None
        self._is_open = False
        self._last_angles_rad = None
        self._last_timestamp = None
        self._target_angles_rad = None

    def _require_controller(self) -> object:
        if not self._is_open or self._controller is None:
            raise RuntimeError("bridge is not open")
        return self._controller

    def seed_command_target(self, angles_rad: np.ndarray) -> None:
        angles = np.asarray(angles_rad, dtype=np.float64)
        if angles.shape != (2,):
            raise ValueError(f"expected angles_rad shape (2,), got {angles.shape}")
        self._target_angles_rad = angles.copy()

    def _telemetry_to_angles(self, telemetry: np.ndarray) -> np.ndarray:
        return np.asarray(
            [
                axis.ticks_to_radians(tick)
                for axis, tick in zip(self.config.axes, telemetry[:, 0], strict=True)
            ],
            dtype=np.float64,
        )

    def _telemetry_to_register_velocities(self, telemetry: np.ndarray) -> np.ndarray:
        return np.asarray(
            [
                axis.velocity_raw_to_radians_per_second(velocity_raw)
                for axis, velocity_raw in zip(self.config.axes, telemetry[:, 1], strict=True)
            ],
            dtype=np.float64,
        )

    def _diff_velocities(self, angles_rad: np.ndarray, timestamp: float) -> np.ndarray:
        if self._last_angles_rad is None or self._last_timestamp is None:
            return np.zeros(2, dtype=np.float64)
        dt = timestamp - self._last_timestamp
        if dt <= 0.0:
            dt = self.config.sync_period_sec
        return (angles_rad - self._last_angles_rad) / dt

    def read_state(self) -> tuple[np.ndarray, np.ndarray]:
        controller = self._require_controller()
        telemetry = np.asarray(controller.read_telemetry(), dtype=np.float64)
        if telemetry.shape != (2, 5):
            raise RuntimeError(f"expected telemetry shape (2, 5), got {telemetry.shape}")

        timestamp = float(self.clock())
        angles_rad = self._telemetry_to_angles(telemetry)
        register_velocities = self._telemetry_to_register_velocities(telemetry)
        diff_velocities = self._diff_velocities(angles_rad, timestamp)
        raw_velocity = telemetry[:, 1]

        if self.config.velocity_source == "register":
            velocities_rad_s = register_velocities
        elif self.config.velocity_source == "diff":
            velocities_rad_s = diff_velocities
        else:
            valid_register = bool(
                np.all(np.isfinite(raw_velocity))
                and np.all(np.abs(raw_velocity) <= DXL_VELOCITY_LIMIT_RAW)
            )
            velocities_rad_s = register_velocities if valid_register else diff_velocities

        self._last_angles_rad = angles_rad.copy()
        self._last_timestamp = timestamp
        return angles_rad, velocities_rad_s.astype(np.float64, copy=False)

    def _resolve_incremental_target(
        self,
        normalized_action: np.ndarray,
        *,
        step_scale_rad: np.ndarray,
    ) -> np.ndarray:
        target_base = self._target_angles_rad
        if target_base is None:
            target_base = self._last_angles_rad
        if target_base is None:
            current_angles, _ = self.read_state()
            target_base = current_angles
        return target_base + normalized_action * step_scale_rad

    def _resolve_absolute_target(self, normalized_action: np.ndarray) -> np.ndarray:
        return np.asarray(
            [
                axis.zero_rad + float(action) * axis.joint_range_rad
                for axis, action in zip(self.config.axes, normalized_action, strict=True)
            ],
            dtype=np.float64,
        )

    def apply_command(
        self,
        normalized_action: np.ndarray,
        *,
        step_scale_rad: np.ndarray,
    ) -> np.ndarray:
        controller = self._require_controller()
        action = np.asarray(normalized_action, dtype=np.float64)
        scale = np.asarray(step_scale_rad, dtype=np.float64)
        if action.shape != (2,):
            raise ValueError(f"expected normalized_action shape (2,), got {action.shape}")
        if scale.shape != (2,):
            raise ValueError(f"expected step_scale_rad shape (2,), got {scale.shape}")

        action = np.clip(action, -1.0, 1.0)
        if self.config.command_mode == "incremental":
            target_angles = self._resolve_incremental_target(action, step_scale_rad=scale)
        else:
            target_angles = self._resolve_absolute_target(action)

        target_angles = np.asarray(
            [
                axis.clip_angle(angle)
                for axis, angle in zip(self.config.axes, target_angles, strict=True)
            ],
            dtype=np.float64,
        )
        controller.write_positions(
            np.asarray(
                [
                    axis.radians_to_ticks(angle)
                    for axis, angle in zip(self.config.axes, target_angles, strict=True)
                ],
                dtype=np.int64,
            )
        )
        self._target_angles_rad = target_angles.copy()
        return target_angles


class HybridTurretRuntime:
    def __init__(self, bridge: XL330TurretBridge):
        self.bridge = bridge
        self._lock = RLock()
        self._active_session_id: int | None = None
        self._is_open = False

    def open(self) -> None:
        with self._lock:
            if self._is_open:
                return
            self.bridge.open()
            self._is_open = True

    def close(self) -> None:
        with self._lock:
            if not self._is_open:
                return
            self.bridge.close()
            self._active_session_id = None
            self._is_open = False

    def acquire_session(self, session_id: int) -> bool:
        with self._lock:
            if self._active_session_id is None:
                self._active_session_id = session_id
                return True
            return self._active_session_id == session_id

    def release_session(self, session_id: int) -> None:
        with self._lock:
            if self._active_session_id == session_id:
                self._active_session_id = None

    def reset_to_current_state(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            self.open()
            angles_rad, velocities_rad_s = self.bridge.read_state()
            self.bridge.seed_command_target(angles_rad)
            return angles_rad, velocities_rad_s

    def command_and_read(
        self,
        normalized_action: np.ndarray,
        *,
        step_scale_rad: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            self.open()
            self.bridge.apply_command(normalized_action, step_scale_rad=step_scale_rad)
            return self.bridge.read_state()

    def read_only_state(self) -> tuple[np.ndarray, np.ndarray]:
        with self._lock:
            self.open()
            return self.bridge.read_state()


__all__ = [
    "AxisCalibration",
    "DXL_POSITION_RAD_PER_TICK",
    "DXL_TICKS_PER_REV",
    "DXL_VELOCITY_RAD_PER_SEC_PER_UNIT",
    "HybridTurretRuntime",
    "XL330HybridConfig",
    "XL330TurretBridge",
]
