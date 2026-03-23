from __future__ import annotations

import argparse
import os
import queue
import time
from typing import Iterator

import grpc
import numpy as np
from google.protobuf.json_format import MessageToDict

import dotenv

dotenv.load_dotenv()

from lockon.protos.gym_v2 import gym_env_pb2, gym_env_pb2_grpc

DEFAULT_SERVER_ADDR = os.getenv("LOCKON_SERVER_ADDR", "127.0.0.1:50051")
STREAM_END = object()


def _tensor_from_array(array: np.ndarray) -> gym_env_pb2.Tensor:
    arr = np.asarray(array)
    return gym_env_pb2.Tensor(data=arr.tobytes(), shape=list(arr.shape), dtype=str(arr.dtype))


def _request_iterator(
    request_queue: "queue.Queue[gym_env_pb2.EnvRequest | object]",
) -> Iterator[gym_env_pb2.EnvRequest]:
    while True:
        item = request_queue.get()
        if item is STREAM_END:
            return
        yield item


def _normalize_absolute_target(angle_rad: float, range_rad: float) -> float:
    if range_rad <= 0.0:
        raise ValueError(f"range_rad must be positive, got {range_rad}")
    return float(np.clip(angle_rad / range_rad, -1.0, 1.0))


def _build_action(
    *,
    yaw_rad: float,
    pitch_rad: float,
    yaw_range_rad: float,
    pitch_range_rad: float,
    fire: bool = False,
) -> np.ndarray:
    action = np.zeros(6, dtype=np.float32)
    action[3] = _normalize_absolute_target(yaw_rad, yaw_range_rad)
    action[4] = _normalize_absolute_target(pitch_rad, pitch_range_rad)
    action[5] = 1.0 if fire else 0.0
    return action


def _send_step(
    request_queue: "queue.Queue[gym_env_pb2.EnvRequest | object]",
    responses: Iterator[gym_env_pb2.EnvReply],
    action: np.ndarray,
) -> dict[str, object]:
    request_queue.put(
        gym_env_pb2.EnvRequest(
            step=gym_env_pb2.Step(
                action=gym_env_pb2.TensorValue(tensor=_tensor_from_array(action.astype(np.float32)))
            )
        )
    )
    reply = next(responses)
    if reply.WhichOneof("result") != "step":
        raise RuntimeError("expected StepReply")

    info = MessageToDict(reply.step.info, preserving_proto_field_name=True)
    if len(reply.step.reward) != 1 or len(reply.step.terminated) != 1 or len(reply.step.truncated) != 1:
        raise RuntimeError("open-loop static v2 demo expects single-env repeated scalars")
    return {
        "info": info,
        "reward": float(reply.step.reward[0]),
        "terminated": bool(reply.step.terminated[0]),
        "truncated": bool(reply.step.truncated[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-addr", default=DEFAULT_SERVER_ADDR)
    parser.add_argument("--yaw-rad", type=float, required=True)
    parser.add_argument("--pitch-rad", type=float, required=True)
    parser.add_argument("--yaw-range-rad", type=float, default=np.pi)
    parser.add_argument("--pitch-range-rad", type=float, default=np.pi / 2.0)
    parser.add_argument("--rate-hz", type=float, default=50.0)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--fire-once", action="store_true")
    args = parser.parse_args()

    if args.rate_hz <= 0.0:
        raise ValueError(f"rate-hz must be positive, got {args.rate_hz}")

    request_queue: "queue.Queue[gym_env_pb2.EnvRequest | object]" = queue.Queue()
    step_period_sec = 1.0 / args.rate_hz
    step_count = 0
    last_info: dict[str, object] = {}

    with grpc.insecure_channel(args.server_addr) as channel:
        stub = gym_env_pb2_grpc.GymEnvStub(channel)
        responses = stub.StreamEnv(_request_iterator(request_queue))

        request_queue.put(gym_env_pb2.EnvRequest(reset=gym_env_pb2.Reset()))
        reset_reply = next(responses)
        if reset_reply.WhichOneof("result") != "reset":
            raise RuntimeError("expected ResetReply")

        try:
            while args.max_steps <= 0 or step_count < args.max_steps:
                action = _build_action(
                    yaw_rad=args.yaw_rad,
                    pitch_rad=args.pitch_rad,
                    yaw_range_rad=args.yaw_range_rad,
                    pitch_range_rad=args.pitch_range_rad,
                    fire=args.fire_once and step_count == 0,
                )
                step_result = _send_step(request_queue, responses, action)
                last_info = step_result["info"]
                step_count += 1

                turret_angles = last_info.get("turret_motor_angles")
                turret_velocities = last_info.get("turret_motor_velocities")
                print(
                    f"step={step_count} "
                    f"target_yaw={args.yaw_rad:.4f} target_pitch={args.pitch_rad:.4f} "
                    f"motors={turret_angles} velocities={turret_velocities}"
                )

                if step_result["terminated"] or step_result["truncated"]:
                    break
                time.sleep(step_period_sec)
        finally:
            request_queue.put(gym_env_pb2.EnvRequest(close=gym_env_pb2.Close()))
            try:
                next(responses)
            except StopIteration:
                pass
            request_queue.put(STREAM_END)


if __name__ == "__main__":
    main()
