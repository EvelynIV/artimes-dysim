from __future__ import annotations

import unittest

import numpy as np
from google.protobuf.json_format import MessageToDict

from lockon.dynamixel.hybrid import AxisCalibration, HybridTurretRuntime, XL330HybridConfig, XL330TurretBridge
from lockon.envs.turret import TurretEnv, TurretEnvConfig, make_vector_env
from lockon.protos.gym_env import gym_env_pb2
from lockon.protos.gym_v2 import gym_env_pb2 as gym_env_v2_pb2
from lockon.servicers.turret import create_servicer
from lockon.servicers.turret_v2 import create_servicer as create_v2_servicer
from lockon.utils import array_from_tensor, tensor_from_array


class _FakeContext:
    def abort(self, code: object, details: str) -> None:
        raise RuntimeError(f"{code}: {details}")


class _FakeHybridController:
    def __init__(self, config: object):
        self.config = config
        self.current_positions = np.array([2048.0, 2048.0], dtype=np.float64)
        self.current_velocities = np.zeros(2, dtype=np.float64)
        self.written_positions: list[np.ndarray] = []
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.opened = True

    def close(self) -> None:
        self.closed = True

    def read_telemetry(self) -> np.ndarray:
        telemetry = np.zeros((2, 5), dtype=np.float64)
        telemetry[:, 0] = self.current_positions
        telemetry[:, 1] = self.current_velocities
        return telemetry

    def write_positions(self, positions: np.ndarray) -> None:
        values = np.asarray(positions, dtype=np.float64)
        self.current_velocities = values - self.current_positions
        self.current_positions = values.copy()
        self.written_positions.append(values.astype(np.int64))


def _build_hybrid_runtime() -> tuple[HybridTurretRuntime, _FakeHybridController]:
    fake_controller = _FakeHybridController(config=None)
    runtime = HybridTurretRuntime(
        XL330TurretBridge(
            XL330HybridConfig(
                yaw_axis=AxisCalibration(dxl_id=1, joint_name="yaw_joint", zero_tick=2048.0, joint_range_rad=np.pi),
                pitch_axis=AxisCalibration(
                    dxl_id=2,
                    joint_name="pitch_joint",
                    zero_tick=2048.0,
                    zero_rad=np.pi / 4.0,
                    joint_range_rad=np.pi / 4.0,
                ),
            ),
            controller_factory=lambda config: fake_controller,
        )
    )
    return runtime, fake_controller


def _tensor_v2(array: np.ndarray) -> gym_env_v2_pb2.Tensor:
    arr = np.asarray(array)
    return gym_env_v2_pb2.Tensor(data=arr.tobytes(), shape=list(arr.shape), dtype=str(arr.dtype))


class TurretEnvBehaviorTests(unittest.TestCase):
    def test_reset_seed_render_and_truncation(self) -> None:
        env = TurretEnv(
            render_mode=None,
            max_episode_steps=3,
            qpos_reset_noise_scale=0.02,
            target_reset_noise_scale=0.02,
        )

        try:
            obs1, info1 = env.reset(seed=123)
            obs2, info2 = env.reset(seed=123)
            obs3, info3 = env.reset(seed=456)

            self.assertTrue(np.allclose(obs1, obs2))
            self.assertTrue(np.allclose(info1["qpos"], info2["qpos"]))
            self.assertFalse(np.allclose(obs1, obs3))
            self.assertIsNone(env.render())
            self.assertIsNone(env.renderer)

            _, _, terminated, truncated, info = env.step(np.zeros(5, dtype=np.float32))
            self.assertFalse(terminated)
            self.assertFalse(truncated)
            self.assertEqual(info["elapsed_steps"], 1)

            _, _, terminated, truncated, _ = env.step(np.zeros(5, dtype=np.float32))
            self.assertFalse(terminated)
            self.assertFalse(truncated)

            _, _, terminated, truncated, info = env.step(np.zeros(5, dtype=np.float32))
            self.assertFalse(terminated)
            self.assertTrue(truncated)
            self.assertEqual(info["elapsed_steps"], 3)
        finally:
            env.close()

    def test_multiple_env_instances_do_not_share_state(self) -> None:
        env_a = TurretEnv(render_mode=None, qpos_reset_noise_scale=0.01)
        env_b = TurretEnv(render_mode=None, qpos_reset_noise_scale=0.01)

        try:
            obs_a, _ = env_a.reset(seed=7)
            obs_b, _ = env_b.reset(seed=8)
            self.assertFalse(np.allclose(obs_a, obs_b))

            env_a.step(np.ones(5, dtype=np.float32))
            env_b.step(-np.ones(5, dtype=np.float32))
            self.assertFalse(np.allclose(env_a.data.qpos[: env_a.qpos_size], env_b.data.qpos[: env_b.qpos_size]))
        finally:
            env_a.close()
            env_b.close()

    def test_apply_external_turret_state_only_updates_turret_axes(self) -> None:
        env = TurretEnv(render_mode=None)

        try:
            env.reset(seed=1)
            qpos_before = env.data.qpos[: env.qpos_size].copy()
            qvel_before = env.data.qvel[: env.qvel_size].copy()

            env.apply_external_turret_state(
                np.array([0.4, 0.6], dtype=np.float64),
                np.array([0.1, -0.2], dtype=np.float64),
            )

            self.assertTrue(np.allclose(env.data.qpos[:3], qpos_before[:3]))
            self.assertTrue(np.allclose(env.data.qvel[:3], qvel_before[:3]))
            self.assertTrue(np.allclose(env.data.qpos[env.turret_motor_qpos_indices], np.array([0.4, 0.6])))
            self.assertTrue(np.allclose(env.data.qvel[env.turret_motor_qvel_indices], np.array([0.1, -0.2])))
            self.assertTrue(np.allclose(env.targets[env.turret_motor_qpos_indices], np.array([0.4, 0.6])))
        finally:
            env.close()

    def test_step_hybrid_control_preserves_external_turret_state(self) -> None:
        env = TurretEnv(render_mode=None)

        try:
            env.reset(seed=2)
            action = np.array([1.0, -1.0, 0.5, 1.0, -1.0], dtype=np.float32)
            reward, terminated, truncated, info = env.step_hybrid_control(
                action,
                np.array([0.3, 0.8], dtype=np.float64),
                np.array([0.05, -0.1], dtype=np.float64),
            )

            self.assertFalse(terminated)
            self.assertFalse(truncated)
            self.assertEqual(info["elapsed_steps"], 1)
            self.assertEqual(reward <= 0.0, True)
            self.assertTrue(np.allclose(info["turret_motor_angles"], np.array([0.3, 0.8], dtype=np.float32)))
            self.assertTrue(np.allclose(info["turret_motor_velocities"], np.array([0.05, -0.1], dtype=np.float32)))
        finally:
            env.close()


class TurretVectorEnvTests(unittest.TestCase):
    def test_async_vector_env_sampling(self) -> None:
        config = TurretEnvConfig(
            render_mode=None,
            max_episode_steps=4,
            qpos_reset_noise_scale=0.01,
            target_reset_noise_scale=0.01,
        )
        vector_env = make_vector_env(4, base_seed=100, config=config, shared_memory=False, context="spawn")

        try:
            observations, infos = vector_env.reset()
            self.assertEqual(observations.shape, (4, 15))
            self.assertEqual(np.asarray(infos["qpos"]).shape, (4, 5))

            actions = np.zeros((4, 5), dtype=np.float32)
            truncated_seen = False

            for _ in range(5):
                observations, rewards, terminated, truncated, infos = vector_env.step(actions)
                self.assertEqual(observations.shape, (4, 15))
                self.assertEqual(rewards.shape, (4,))
                self.assertEqual(terminated.shape, (4,))
                self.assertEqual(truncated.shape, (4,))
                if np.any(truncated):
                    truncated_seen = True

            self.assertTrue(truncated_seen)
            self.assertEqual(np.asarray(infos["qpos"]).shape, (4, 5))
        finally:
            vector_env.close()


class TurretGrpcSessionTests(unittest.TestCase):
    def test_stream_env_sessions_are_isolated(self) -> None:
        servicer = create_servicer(camera_width=64, camera_height=48)
        context_a = _FakeContext()
        context_b = _FakeContext()

        zero_action = tensor_from_array(np.zeros(6, dtype=np.float32))
        requests_a = iter(
            [
                gym_env_pb2.EnvRequest(reset=gym_env_pb2.Reset()),
                gym_env_pb2.EnvRequest(step=gym_env_pb2.Step(action=zero_action)),
                gym_env_pb2.EnvRequest(close=gym_env_pb2.Close()),
            ]
        )
        requests_b = iter(
            [
                gym_env_pb2.EnvRequest(reset=gym_env_pb2.Reset()),
                gym_env_pb2.EnvRequest(step=gym_env_pb2.Step(action=zero_action)),
                gym_env_pb2.EnvRequest(close=gym_env_pb2.Close()),
            ]
        )

        stream_a = servicer.StreamEnv(requests_a, context_a)
        stream_b = servicer.StreamEnv(requests_b, context_b)

        try:
            next(stream_a)
            next(stream_b)

            reply_a = next(stream_a)
            reply_b = next(stream_b)
            info_a = MessageToDict(reply_a.step.info)
            info_b = MessageToDict(reply_b.step.info)

            self.assertEqual(info_a["qpos"], info_b["qpos"])
            self.assertEqual(info_a["targets"], info_b["targets"])

            next(stream_a)
            next(stream_b)
            with self.assertRaises(StopIteration):
                next(stream_a)
            with self.assertRaises(StopIteration):
                next(stream_b)
        finally:
            servicer.close()

    def test_reset_seed_dimension_controls_batch_size(self) -> None:
        servicer = create_servicer(camera_width=64, camera_height=48, observation_format="rgb")
        context = _FakeContext()
        batch_action = tensor_from_array(np.zeros((4, 6), dtype=np.float32))
        requests = iter(
            [
                gym_env_pb2.EnvRequest(reset=gym_env_pb2.Reset(seed=[11, 12, 13, 14])),
                gym_env_pb2.EnvRequest(step=gym_env_pb2.Step(action=batch_action)),
                gym_env_pb2.EnvRequest(close=gym_env_pb2.Close()),
            ]
        )

        stream = servicer.StreamEnv(requests, context)
        try:
            reset_reply = next(stream)
            self.assertEqual(reset_reply.WhichOneof("result"), "reset")
            self.assertEqual(tuple(reset_reply.reset.observation.shape[:1]), (4,))

            step_reply = next(stream)
            self.assertEqual(step_reply.WhichOneof("result"), "step")
            self.assertEqual(array_from_tensor(step_reply.step.reward).shape, (4,))
            self.assertEqual(array_from_tensor(step_reply.step.terminated).shape, (4,))
            self.assertEqual(array_from_tensor(step_reply.step.truncated).shape, (4,))

            info = MessageToDict(step_reply.step.info)
            self.assertEqual(len(info["qpos"]), 4)
            self.assertEqual(len(info["targets"]), 4)
            elapsed_steps = info.get("elapsed_steps", info.get("elapsedSteps"))
            self.assertIsNotNone(elapsed_steps)
            self.assertEqual(len(elapsed_steps), 4)

            next(stream)
            with self.assertRaises(StopIteration):
                next(stream)
        finally:
            servicer.close()

    def test_hybrid_mode_rejects_batched_reset(self) -> None:
        runtime, _ = _build_hybrid_runtime()
        servicer = create_servicer(camera_width=64, camera_height=48, hybrid_runtime=runtime)
        context = _FakeContext()
        requests = iter([gym_env_pb2.EnvRequest(reset=gym_env_pb2.Reset(seed=[1, 2]))])

        stream = servicer.StreamEnv(requests, context)
        try:
            with self.assertRaisesRegex(RuntimeError, "hybrid mode does not support batched environments"):
                next(stream)
        finally:
            servicer.close()
            runtime.close()

    def test_hybrid_mode_single_active_session_and_motor_info(self) -> None:
        runtime, fake_controller = _build_hybrid_runtime()
        servicer = create_servicer(camera_width=64, camera_height=48, hybrid_runtime=runtime)
        context_a = _FakeContext()
        context_b = _FakeContext()
        zero_action = tensor_from_array(np.zeros(6, dtype=np.float32))
        action = np.zeros(6, dtype=np.float32)
        action[3] = 0.5
        action[4] = -0.25
        requests_a = iter(
            [
                gym_env_pb2.EnvRequest(reset=gym_env_pb2.Reset()),
                gym_env_pb2.EnvRequest(step=gym_env_pb2.Step(action=tensor_from_array(action))),
                gym_env_pb2.EnvRequest(close=gym_env_pb2.Close()),
            ]
        )
        requests_b = iter(
            [
                gym_env_pb2.EnvRequest(reset=gym_env_pb2.Reset()),
                gym_env_pb2.EnvRequest(step=gym_env_pb2.Step(action=zero_action)),
            ]
        )

        stream_a = servicer.StreamEnv(requests_a, context_a)
        stream_b = servicer.StreamEnv(requests_b, context_b)

        try:
            reset_reply = next(stream_a)
            self.assertEqual(reset_reply.WhichOneof("result"), "reset")

            with self.assertRaisesRegex(RuntimeError, "hybrid mode allows only one active session"):
                next(stream_b)

            step_reply = next(stream_a)
            info = MessageToDict(step_reply.step.info, preserving_proto_field_name=True)
            self.assertIn("turret_motor_angles", info)
            self.assertIn("turret_motor_velocities", info)
            self.assertEqual(len(fake_controller.written_positions), 1)

            next(stream_a)
            with self.assertRaises(StopIteration):
                next(stream_a)
        finally:
            servicer.close()
            runtime.close()

    def test_hybrid_mode_v2_reset_and_step_include_motor_info(self) -> None:
        runtime, fake_controller = _build_hybrid_runtime()
        servicer = create_v2_servicer(camera_width=64, camera_height=48, hybrid_runtime=runtime)
        context = _FakeContext()
        action = np.zeros(6, dtype=np.float32)
        action[3] = 0.25
        requests = iter(
            [
                gym_env_v2_pb2.EnvRequest(reset=gym_env_v2_pb2.Reset()),
                gym_env_v2_pb2.EnvRequest(
                    step=gym_env_v2_pb2.Step(
                        action=gym_env_v2_pb2.TensorValue(tensor=_tensor_v2(action))
                    )
                ),
                gym_env_v2_pb2.EnvRequest(close=gym_env_v2_pb2.Close()),
            ]
        )

        stream = servicer.StreamEnv(requests, context)
        try:
            reset_reply = next(stream)
            self.assertEqual(reset_reply.WhichOneof("result"), "reset")
            reset_info = MessageToDict(reset_reply.reset.info, preserving_proto_field_name=True)
            self.assertIn("turret_motor_angles", reset_info)
            self.assertIn("turret_motor_velocities", reset_info)

            step_reply = next(stream)
            step_info = MessageToDict(step_reply.step.info, preserving_proto_field_name=True)
            self.assertIn("turret_motor_angles", step_info)
            self.assertIn("turret_motor_velocities", step_info)
            self.assertEqual(len(fake_controller.written_positions), 1)

            next(stream)
            with self.assertRaises(StopIteration):
                next(stream)
        finally:
            servicer.close()
            runtime.close()


if __name__ == "__main__":
    unittest.main()
