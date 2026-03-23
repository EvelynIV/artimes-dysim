from __future__ import annotations

import unittest

import numpy as np

from lockon.dynamixel.hybrid import (
    AxisCalibration,
    DXL_POSITION_RAD_PER_TICK,
    DXL_VELOCITY_RAD_PER_SEC_PER_UNIT,
    XL330HybridConfig,
    XL330TurretBridge,
)


class _FakeController:
    def __init__(self, config, *, telemetry_sequence: list[np.ndarray] | None = None):
        self.config = config
        self.telemetry_sequence = [np.asarray(item, dtype=np.float64) for item in (telemetry_sequence or [])]
        self.current_telemetry = np.zeros((2, 5), dtype=np.float64)
        self.written_positions: list[np.ndarray] = []
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def read_telemetry(self) -> np.ndarray:
        if self.telemetry_sequence:
            self.current_telemetry = self.telemetry_sequence.pop(0).copy()
        return self.current_telemetry.copy()

    def write_positions(self, positions: np.ndarray) -> None:
        values = np.asarray(positions, dtype=np.int64)
        self.written_positions.append(values.copy())
        self.current_telemetry[:, 0] = values


class HybridBridgeTests(unittest.TestCase):
    def test_axis_calibration_converts_ticks_and_velocity(self) -> None:
        axis = AxisCalibration(
            dxl_id=7,
            joint_name="yaw_joint",
            sign=-1,
            zero_tick=2048.0,
            zero_rad=0.25,
            joint_range_rad=1.0,
        )

        angle = axis.ticks_to_radians(2058.0)
        velocity = axis.velocity_raw_to_radians_per_second(3.0)
        roundtrip = axis.radians_to_ticks(angle)

        self.assertAlmostEqual(angle, 0.25 - 10.0 * DXL_POSITION_RAD_PER_TICK)
        self.assertAlmostEqual(velocity, -3.0 * DXL_VELOCITY_RAD_PER_SEC_PER_UNIT)
        self.assertEqual(roundtrip, 2058)

    def test_bridge_incremental_and_absolute_command_modes(self) -> None:
        fake_controller = _FakeController(None)
        bridge = XL330TurretBridge(
            XL330HybridConfig(
                yaw_axis=AxisCalibration(dxl_id=1, joint_name="yaw_joint", zero_tick=2048.0, joint_range_rad=1.5),
                pitch_axis=AxisCalibration(
                    dxl_id=2,
                    joint_name="pitch_joint",
                    zero_tick=2048.0,
                    zero_rad=0.5,
                    joint_range_rad=0.5,
                ),
                command_mode="incremental",
            ),
            controller_factory=lambda config: fake_controller,
        )
        bridge.open()
        bridge.seed_command_target(np.array([0.0, 0.5], dtype=np.float64))

        target = bridge.apply_command(
            np.array([1.0, -0.5], dtype=np.float64),
            step_scale_rad=np.array([0.1, 0.2], dtype=np.float64),
        )

        self.assertTrue(np.allclose(target, np.array([0.1, 0.4], dtype=np.float64)))
        self.assertEqual(fake_controller.written_positions[-1].shape, (2,))

        absolute_fake = _FakeController(None)
        absolute_bridge = XL330TurretBridge(
            XL330HybridConfig(
                yaw_axis=AxisCalibration(dxl_id=1, joint_name="yaw_joint", zero_tick=2048.0, joint_range_rad=1.0),
                pitch_axis=AxisCalibration(
                    dxl_id=2,
                    joint_name="pitch_joint",
                    zero_tick=2048.0,
                    zero_rad=0.5,
                    joint_range_rad=0.5,
                ),
                command_mode="absolute",
            ),
            controller_factory=lambda config: absolute_fake,
        )
        absolute_bridge.open()

        absolute_target = absolute_bridge.apply_command(
            np.array([0.25, -1.0], dtype=np.float64),
            step_scale_rad=np.array([0.1, 0.2], dtype=np.float64),
        )

        self.assertTrue(np.allclose(absolute_target, np.array([0.25, 0.0], dtype=np.float64)))
        self.assertEqual(len(absolute_fake.written_positions), 1)

    def test_bridge_velocity_sources(self) -> None:
        telemetry_sequence = [
            np.array([[2048.0, 2.0, 0, 0, 0], [2048.0, -3.0, 0, 0, 0]], dtype=np.float64),
            np.array([[2058.0, 9999.0, 0, 0, 0], [2038.0, -9999.0, 0, 0, 0]], dtype=np.float64),
        ]
        fake_controller = _FakeController(None, telemetry_sequence=telemetry_sequence)
        times = iter([10.0, 10.1])

        fallback_bridge = XL330TurretBridge(
            XL330HybridConfig(
                velocity_source="fallback",
                yaw_axis=AxisCalibration(dxl_id=1, joint_name="yaw_joint"),
                pitch_axis=AxisCalibration(dxl_id=2, joint_name="pitch_joint"),
            ),
            controller_factory=lambda config: fake_controller,
            clock=lambda: next(times),
        )
        fallback_bridge.open()

        _, velocities_register = fallback_bridge.read_state()
        _, velocities_fallback = fallback_bridge.read_state()

        self.assertTrue(
            np.allclose(
                velocities_register,
                np.array(
                    [2.0 * DXL_VELOCITY_RAD_PER_SEC_PER_UNIT, -3.0 * DXL_VELOCITY_RAD_PER_SEC_PER_UNIT],
                    dtype=np.float64,
                ),
            )
        )
        expected_diff = np.array([10.0, -10.0], dtype=np.float64) * DXL_POSITION_RAD_PER_TICK / 0.1
        self.assertTrue(np.allclose(velocities_fallback, expected_diff))

        diff_controller = _FakeController(
            None,
            telemetry_sequence=[
                np.array([[2048.0, 0.0, 0, 0, 0], [2048.0, 0.0, 0, 0, 0]], dtype=np.float64),
                np.array([[2050.0, 0.0, 0, 0, 0], [2044.0, 0.0, 0, 0, 0]], dtype=np.float64),
            ],
        )
        diff_times = iter([20.0, 20.2])
        diff_bridge = XL330TurretBridge(
            XL330HybridConfig(
                velocity_source="diff",
                yaw_axis=AxisCalibration(dxl_id=1, joint_name="yaw_joint"),
                pitch_axis=AxisCalibration(dxl_id=2, joint_name="pitch_joint"),
            ),
            controller_factory=lambda config: diff_controller,
            clock=lambda: next(diff_times),
        )
        diff_bridge.open()
        diff_bridge.read_state()
        _, diff_velocity = diff_bridge.read_state()

        self.assertTrue(
            np.allclose(
                diff_velocity,
                np.array([2.0, -4.0], dtype=np.float64) * DXL_POSITION_RAD_PER_TICK / 0.2,
            )
        )


if __name__ == "__main__":
    unittest.main()
