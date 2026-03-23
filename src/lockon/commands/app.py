from __future__ import annotations

from concurrent import futures

import grpc
import typer

from lockon.protos.gym_env import gym_env_pb2_grpc
from lockon.protos.gym_v2 import gym_env_pb2_grpc as gym_v2_pb2_grpc
from lockon.vcodec import ObservationFormat

app = typer.Typer(no_args_is_help=True)


def _parse_dynamixel_ids(value: str) -> tuple[int, int]:
    parts = [item.strip() for item in value.split(",") if item.strip()]
    if len(parts) != 2:
        raise typer.BadParameter("expected exactly two comma-separated motor ids, e.g. 1,2")
    try:
        ids = tuple(int(part) for part in parts)
    except ValueError as exc:
        raise typer.BadParameter("dynamixel ids must be integers") from exc
    if ids[0] == ids[1]:
        raise typer.BadParameter("dynamixel ids must be different")
    return ids


@app.command("turret-server")
def turret_server(
    host: str = typer.Option(
        "0.0.0.0",
        "--host",
        envvar="LOCKON_TURRET_HOST",
        help="Host/interface to bind the turret gRPC server to.",
    ),
    port: int = typer.Option(
        50051,
        "--port",
        envvar="LOCKON_TURRET_PORT",
        help="Port to bind the turret gRPC server to.",
    ),
    camera_width: int = typer.Option(
        640,
        "--camera-width",
        envvar="LOCKON_TURRET_CAMERA_WIDTH",
        help="Rendered camera frame width in pixels.",
    ),
    camera_height: int = typer.Option(
        480,
        "--camera-height",
        envvar="LOCKON_TURRET_CAMERA_HEIGHT",
        help="Rendered camera frame height in pixels.",
    ),
    camera_fovy: float = typer.Option(
        60.0,
        "--camera-fovy",
        envvar="LOCKON_TURRET_CAMERA_FOVY",
        help="Rendered camera vertical field of view in degrees.",
    ),
    observation_format: ObservationFormat = typer.Option(
        ObservationFormat.RGB,
        "--observation-format",
        envvar="LOCKON_TURRET_OBSERVATION_FORMAT",
        help="Observation transport format: rgb, jpeg, or h264.",
    ),
    jpeg_quality: int = typer.Option(
        80,
        "--jpeg-quality",
        envvar="LOCKON_TURRET_JPEG_QUALITY",
        help="JPEG quality used when observation format is jpeg.",
    ),
    h264_bitrate_kbps: int = typer.Option(
        4000,
        "--h264-bitrate-kbps",
        envvar="LOCKON_TURRET_H264_BITRATE_KBPS",
        help="Target H.264 bitrate in kbps.",
    ),
    h264_gop: int = typer.Option(
        30,
        "--h264-gop",
        envvar="LOCKON_TURRET_H264_GOP",
        help="H.264 GOP/keyframe interval in frames.",
    ),
    show_mujoco_viewer: bool = typer.Option(
        False,
        "--show-mujoco-viewer",
        envvar="LOCKON_TURRET_SHOW_MUJOCO_VIEWER",
        help="Show a live MuJoCo viewer synced to the turret server state.",
    ),
    dynamixel_enabled: bool = typer.Option(
        False,
        "--dynamixel-enabled",
        envvar="LOCKON_DYNAMIXEL_ENABLED",
        help="Enable hybrid XL330 + MuJoCo mode.",
    ),
    dynamixel_device: str = typer.Option(
        "COM9",
        "--dynamixel-device",
        envvar="LOCKON_DYNAMIXEL_DEVICE",
        help="Serial port for the XL330 controller.",
    ),
    dynamixel_baudrate: int = typer.Option(
        57600,
        "--dynamixel-baudrate",
        envvar="LOCKON_DYNAMIXEL_BAUDRATE",
        help="Serial baudrate for the XL330 controller.",
    ),
    dynamixel_ids: str = typer.Option(
        "1,2",
        "--dynamixel-ids",
        envvar="LOCKON_DYNAMIXEL_IDS",
        help="Comma-separated yaw,pitch motor ids.",
    ),
    dynamixel_command_mode: str = typer.Option(
        "incremental",
        "--dynamixel-command-mode",
        envvar="LOCKON_DYNAMIXEL_COMMAND_MODE",
        help="Hybrid command mode: incremental or absolute.",
    ),
    dynamixel_velocity_source: str = typer.Option(
        "register",
        "--dynamixel-velocity-source",
        envvar="LOCKON_DYNAMIXEL_VELOCITY_SOURCE",
        help="Hybrid velocity source: register, diff, or fallback.",
    ),
    yaw_sign: int = typer.Option(
        1,
        "--yaw-sign",
        envvar="LOCKON_DYNAMIXEL_YAW_SIGN",
        help="Yaw axis direction sign, either 1 or -1.",
    ),
    pitch_sign: int = typer.Option(
        1,
        "--pitch-sign",
        envvar="LOCKON_DYNAMIXEL_PITCH_SIGN",
        help="Pitch axis direction sign, either 1 or -1.",
    ),
    yaw_zero_tick: float = typer.Option(
        2048.0,
        "--yaw-zero-tick",
        envvar="LOCKON_DYNAMIXEL_YAW_ZERO_TICK",
        help="Yaw zero tick used for radian conversion.",
    ),
    pitch_zero_tick: float = typer.Option(
        2048.0,
        "--pitch-zero-tick",
        envvar="LOCKON_DYNAMIXEL_PITCH_ZERO_TICK",
        help="Pitch zero tick used for radian conversion.",
    ),
    yaw_zero_rad: float = typer.Option(
        0.0,
        "--yaw-zero-rad",
        envvar="LOCKON_DYNAMIXEL_YAW_ZERO_RAD",
        help="Yaw zero angle in radians.",
    ),
    pitch_zero_rad: float = typer.Option(
        0.0,
        "--pitch-zero-rad",
        envvar="LOCKON_DYNAMIXEL_PITCH_ZERO_RAD",
        help="Pitch zero angle in radians.",
    ),
    yaw_range_rad: float = typer.Option(
        3.141592653589793,
        "--yaw-range-rad",
        envvar="LOCKON_DYNAMIXEL_YAW_RANGE_RAD",
        help="Yaw command range magnitude in radians.",
    ),
    pitch_range_rad: float = typer.Option(
        1.5707963267948966,
        "--pitch-range-rad",
        envvar="LOCKON_DYNAMIXEL_PITCH_RANGE_RAD",
        help="Pitch command range magnitude in radians.",
    ),
    sync_hz: float = typer.Option(
        100.0,
        "--sync-hz",
        envvar="LOCKON_DYNAMIXEL_SYNC_HZ",
        help="Nominal hybrid sync rate used by the bridge.",
    ),
) -> None:
    hybrid_runtime = None
    if dynamixel_enabled:
        from lockon.dynamixel.hybrid import (
            AxisCalibration,
            HybridTurretRuntime,
            XL330HybridConfig,
            XL330TurretBridge,
        )

        yaw_id, pitch_id = _parse_dynamixel_ids(dynamixel_ids)
        hybrid_runtime = HybridTurretRuntime(
            XL330TurretBridge(
                XL330HybridConfig(
                    device_name=dynamixel_device,
                    baudrate=dynamixel_baudrate,
                    yaw_axis=AxisCalibration(
                        dxl_id=yaw_id,
                        joint_name="yaw_joint",
                        sign=yaw_sign,
                        zero_tick=yaw_zero_tick,
                        zero_rad=yaw_zero_rad,
                        joint_range_rad=yaw_range_rad,
                    ),
                    pitch_axis=AxisCalibration(
                        dxl_id=pitch_id,
                        joint_name="pitch_joint",
                        sign=pitch_sign,
                        zero_tick=pitch_zero_tick,
                        zero_rad=pitch_zero_rad,
                        joint_range_rad=pitch_range_rad,
                    ),
                    velocity_source=dynamixel_velocity_source,
                    command_mode=dynamixel_command_mode,
                    sync_hz=sync_hz,
                )
            )
        )
        hybrid_runtime.open()

    from lockon.servicers.turret import create_servicer as create_v1_servicer
    from lockon.servicers.turret_v2 import create_servicer as create_v2_servicer

    servicer = create_v1_servicer(
        camera_width=camera_width,
        camera_height=camera_height,
        camera_fovy_deg=camera_fovy,
        observation_format=observation_format.value,
        jpeg_quality=jpeg_quality,
        h264_bitrate_kbps=h264_bitrate_kbps,
        h264_gop=h264_gop,
        hybrid_runtime=hybrid_runtime,
    )
    servicer_v2 = create_v2_servicer(
        camera_width=camera_width,
        camera_height=camera_height,
        camera_fovy_deg=camera_fovy,
        observation_format=observation_format.value,
        jpeg_quality=jpeg_quality,
        h264_bitrate_kbps=h264_bitrate_kbps,
        h264_gop=h264_gop,
        hybrid_runtime=hybrid_runtime,
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    gym_env_pb2_grpc.add_ArmEnvServicer_to_server(servicer, server)
    gym_v2_pb2_grpc.add_GymEnvServicer_to_server(servicer_v2, server)
    server.add_insecure_port(f"{host}:{port}")
    server.start()
    typer.echo(
        f"Turret gRPC server listening on {host}:{port} with GymEnv v1 and GymEnv v2 "
        f"({observation_format.value}, {camera_width}x{camera_height}, fovy={camera_fovy})"
    )
    try:
        if not show_mujoco_viewer:
            server.wait_for_termination()
            return

        import time

        import mujoco.viewer

        def _get_viewer_session() -> object | None:
            session = servicer.get_viewer_session()
            if session is not None and session.env is not None:
                return session
            session_v2 = servicer_v2.get_viewer_session()
            if session_v2 is not None and session_v2.env is not None:
                return session_v2
            return None

        while True:
            session = _get_viewer_session()
            if session is None or session.env is None:
                time.sleep(0.1)
                continue

            with mujoco.viewer.launch_passive(session.env.model, session.env.data) as viewer:
                while viewer.is_running():
                    active_session = _get_viewer_session()
                    if active_session is not session:
                        break
                    with session.lock:
                        viewer.sync()
                    time.sleep(session.env.dt)
            break
    finally:
        server.stop(grace=0)
        servicer.close()
        servicer_v2.close()
        if hybrid_runtime is not None:
            hybrid_runtime.close()


def main() -> None:
    app()


if __name__ == "__main__":
    main()
