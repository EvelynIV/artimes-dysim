from __future__ import annotations

import argparse
import os
import queue
from collections.abc import Iterator

import cv2
import grpc
import numpy as np
from google.protobuf.json_format import MessageToDict

from lockon.protos.gym_v2 import gym_env_pb2, gym_env_pb2_grpc
from lockon.vcodec import create_observation_decoder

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


def _extract_observation_tensor(observation: gym_env_pb2.TensorValue) -> gym_env_pb2.Tensor:
    if observation.WhichOneof("kind") != "tensor":
        raise RuntimeError("hybrid manual demo expects tensor observations")
    return observation.tensor


def _process_key(key_code: int) -> np.ndarray:
    action = np.zeros(6, dtype=np.float32)
    ch = chr(key_code & 0xFF)

    if ch == "w":
        action[0] = 1.0
    elif ch == "s":
        action[0] = -1.0
    elif ch == "a":
        action[1] = 1.0
    elif ch == "d":
        action[1] = -1.0
    elif ch == "q":
        action[2] = 1.0
    elif ch == "e":
        action[2] = -1.0
    elif ch == "j":
        action[3] = 1.0
    elif ch == "l":
        action[3] = -1.0
    elif ch == "i":
        action[4] = 1.0
    elif ch == "k":
        action[4] = -1.0
    elif ch == "f":
        action[5] = 1.0

    return action


def _decode_frame(
    observation: gym_env_pb2.Tensor,
    info: dict[str, object],
    decoder,
) -> tuple[np.ndarray, object]:
    if decoder is None or getattr(decoder, "tensor_dtype", None) != observation.dtype:
        if decoder is not None:
            decoder.close()
        decoder = create_observation_decoder(observation.dtype)
        decoder.reset()
    return decoder.decode(observation, info), decoder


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
    return {
        "observation": _extract_observation_tensor(reply.step.observation),
        "info": info,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server-addr", default=DEFAULT_SERVER_ADDR)
    args = parser.parse_args()

    request_queue: "queue.Queue[gym_env_pb2.EnvRequest | object]" = queue.Queue()
    decoder = None

    with grpc.insecure_channel(args.server_addr) as channel:
        stub = gym_env_pb2_grpc.GymEnvStub(channel)
        responses = stub.StreamEnv(_request_iterator(request_queue))

        request_queue.put(gym_env_pb2.EnvRequest(reset=gym_env_pb2.Reset()))
        reset_reply = next(responses)
        if reset_reply.WhichOneof("result") != "reset":
            raise RuntimeError("expected ResetReply")

        info = MessageToDict(reset_reply.reset.info, preserving_proto_field_name=True)
        frame_rgb, decoder = _decode_frame(_extract_observation_tensor(reset_reply.reset.observation), info, decoder)

        cv2.namedWindow("Hybrid Turret V2", cv2.WINDOW_NORMAL)

        try:
            while True:
                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                cv2.putText(
                    frame_bgr,
                    "WASD: slide  Q/E: base yaw  J/L: turret yaw  I/K: pitch  F: fire  ESC: quit",
                    (12, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                    cv2.LINE_AA,
                )
                cv2.imshow("Hybrid Turret V2", frame_bgr)
                key = cv2.waitKey(10)
                if key == -1:
                    action = np.zeros(6, dtype=np.float32)
                elif (key & 0xFF) == 27:
                    request_queue.put(gym_env_pb2.EnvRequest(close=gym_env_pb2.Close()))
                    next(responses)
                    break
                else:
                    action = _process_key(key)

                step = _send_step(request_queue, responses, action)
                info = step["info"]
                frame_rgb, decoder = _decode_frame(step["observation"], info, decoder)
        finally:
            if decoder is not None:
                decoder.close()
            request_queue.put(STREAM_END)
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
