from __future__ import annotations

from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path

import grpc
import typer
from omegaconf import OmegaConf

from lockon.protos.gym_env import gym_env_pb2_grpc
from lockon.protos.gym_v2 import gym_env_pb2_grpc as gym_v2_pb2_grpc
from lockon.vcodec import ObservationFormat

app = typer.Typer(no_args_is_help=True)
REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG_ROOT = REPO_ROOT / "configs"
DEFAULT_TURRET_SERVER_CONFIG = CONFIG_ROOT / "turret_server" / "default.yaml"


@dataclass(slots=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 50051

    def __post_init__(self) -> None:
        if not self.host:
            raise ValueError("server.host must not be empty")
        if not (0 < self.port < 65536):
            raise ValueError(f"server.port must be in 1..65535, got {self.port}")


@dataclass(slots=True)
class CameraConfig:
    width: int = 640
    height: int = 480
    fovy: float = 60.0

    def __post_init__(self) -> None:
        if self.width <= 0:
            raise ValueError(f"camera.width must be positive, got {self.width}")
        if self.height <= 0:
            raise ValueError(f"camera.height must be positive, got {self.height}")
        if self.fovy <= 0.0:
            raise ValueError(f"camera.fovy must be positive, got {self.fovy}")


@dataclass(slots=True)
class VideoConfig:
    observation_format: str = ObservationFormat.RGB.value
    jpeg_quality: int = 80
    h264_bitrate_kbps: int = 4000
    h264_gop: int = 30

    def __post_init__(self) -> None:
        ObservationFormat.from_value(self.observation_format)
        if not (1 <= self.jpeg_quality <= 100):
            raise ValueError(f"video.jpeg_quality must be in 1..100, got {self.jpeg_quality}")
        if self.h264_bitrate_kbps <= 0:
            raise ValueError(
                f"video.h264_bitrate_kbps must be positive, got {self.h264_bitrate_kbps}"
            )
        if self.h264_gop <= 0:
            raise ValueError(f"video.h264_gop must be positive, got {self.h264_gop}")


@dataclass(slots=True)
class ViewerConfig:
    show_mujoco_viewer: bool = False


@dataclass(slots=True)
class DynamixelAxisConfig:
    dxl_id: int
    sign: int = 1
    zero_tick: float = 2048.0
    zero_rad: float = 0.0
    range_rad: float = 3.141592653589793

    def __post_init__(self) -> None:
        if self.sign not in (-1, 1):
            raise ValueError(f"axis.sign must be -1 or 1, got {self.sign}")
        if self.range_rad <= 0.0:
            raise ValueError(f"axis.range_rad must be positive, got {self.range_rad}")


@dataclass(slots=True)
class DynamixelConfig:
    enabled: bool = False
    device_name: str = "COM9"
    baudrate: int = 57600
    velocity_source: str = "register"
    command_mode: str = "incremental"
    sync_hz: float = 100.0
    pitch_axis: DynamixelAxisConfig = field(
        default_factory=lambda: DynamixelAxisConfig(
            dxl_id=1,
            sign=1,
            zero_tick=2048.0,
            zero_rad=0.0,
            range_rad=1.5707963267948966,
        )
    )
    yaw_axis: DynamixelAxisConfig = field(
        default_factory=lambda: DynamixelAxisConfig(
            dxl_id=2,
            sign=1,
            zero_tick=2048.0,
            zero_rad=0.0,
            range_rad=3.141592653589793,
        )
    )

    def __post_init__(self) -> None:
        if not self.device_name:
            raise ValueError("dynamixel.device_name must not be empty")
        if self.baudrate <= 0:
            raise ValueError(f"dynamixel.baudrate must be positive, got {self.baudrate}")
        if self.velocity_source not in {"register", "diff", "fallback"}:
            raise ValueError(f"unsupported dynamixel.velocity_source: {self.velocity_source}")
        if self.command_mode not in {"incremental", "absolute"}:
            raise ValueError(f"unsupported dynamixel.command_mode: {self.command_mode}")
        if self.sync_hz <= 0.0:
            raise ValueError(f"dynamixel.sync_hz must be positive, got {self.sync_hz}")
        if self.pitch_axis.dxl_id == self.yaw_axis.dxl_id:
            raise ValueError("dynamixel pitch_axis.dxl_id and yaw_axis.dxl_id must be different")


@dataclass(slots=True)
class TurretServerConfig:
    server: ServerConfig = field(default_factory=ServerConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    viewer: ViewerConfig = field(default_factory=ViewerConfig)
    dynamixel: DynamixelConfig = field(default_factory=DynamixelConfig)


def _resolve_config_path(config_path: Path | str) -> Path:
    candidate = Path(config_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()

    direct_path = candidate.resolve()
    if direct_path.exists():
        return direct_path

    repo_relative_path = (REPO_ROOT / candidate).resolve()
    if repo_relative_path.exists():
        return repo_relative_path

    return (CONFIG_ROOT / candidate).resolve()


def _load_turret_server_config(config_path: Path | str) -> tuple[TurretServerConfig, Path]:
    resolved_path = _resolve_config_path(config_path)
    if not resolved_path.is_file():
        raise typer.BadParameter(f"config file not found: {resolved_path}")

    try:
        merged = OmegaConf.merge(
            OmegaConf.structured(TurretServerConfig),
            OmegaConf.load(resolved_path),
        )
        config = OmegaConf.to_object(merged)
    except Exception as exc:
        raise typer.BadParameter(f"failed to load config {resolved_path}: {exc}") from exc

    if not isinstance(config, TurretServerConfig):
        raise typer.BadParameter(f"loaded config has unexpected type: {type(config)!r}")

    return config, resolved_path


def _create_hybrid_runtime(config: DynamixelConfig) -> object | None:
    if not config.enabled:
        return None

    from lockon.dynamixel.hybrid import (
        AxisCalibration,
        HybridTurretRuntime,
        XL330HybridConfig,
        XL330TurretBridge,
    )

    hybrid_runtime = HybridTurretRuntime(
        XL330TurretBridge(
            XL330HybridConfig(
                device_name=config.device_name,
                baudrate=config.baudrate,
                yaw_axis=AxisCalibration(
                    dxl_id=config.yaw_axis.dxl_id,
                    joint_name="yaw_joint",
                    sign=config.yaw_axis.sign,
                    zero_tick=config.yaw_axis.zero_tick,
                    zero_rad=config.yaw_axis.zero_rad,
                    joint_range_rad=config.yaw_axis.range_rad,
                ),
                pitch_axis=AxisCalibration(
                    dxl_id=config.pitch_axis.dxl_id,
                    joint_name="pitch_joint",
                    sign=config.pitch_axis.sign,
                    zero_tick=config.pitch_axis.zero_tick,
                    zero_rad=config.pitch_axis.zero_rad,
                    joint_range_rad=config.pitch_axis.range_rad,
                ),
                velocity_source=config.velocity_source,
                command_mode=config.command_mode,
                sync_hz=config.sync_hz,
            )
        )
    )
    hybrid_runtime.open()
    return hybrid_runtime


@app.command("turret-server")
def turret_server(
    config_path: Path = typer.Option(
        DEFAULT_TURRET_SERVER_CONFIG,
        "--config",
        "-c",
        dir_okay=False,
        help="Path to the turret server YAML config. Relative paths resolve from repo-root configs/.",
    ),
) -> None:
    config, resolved_config_path = _load_turret_server_config(config_path)
    observation_format = ObservationFormat.from_value(config.video.observation_format)
    hybrid_runtime = _create_hybrid_runtime(config.dynamixel)

    from lockon.servicers.turret import create_servicer as create_v1_servicer
    from lockon.servicers.turret_v2 import create_servicer as create_v2_servicer

    servicer = create_v1_servicer(
        camera_width=config.camera.width,
        camera_height=config.camera.height,
        camera_fovy_deg=config.camera.fovy,
        observation_format=observation_format.value,
        jpeg_quality=config.video.jpeg_quality,
        h264_bitrate_kbps=config.video.h264_bitrate_kbps,
        h264_gop=config.video.h264_gop,
        hybrid_runtime=hybrid_runtime,
    )
    servicer_v2 = create_v2_servicer(
        camera_width=config.camera.width,
        camera_height=config.camera.height,
        camera_fovy_deg=config.camera.fovy,
        observation_format=observation_format.value,
        jpeg_quality=config.video.jpeg_quality,
        h264_bitrate_kbps=config.video.h264_bitrate_kbps,
        h264_gop=config.video.h264_gop,
        hybrid_runtime=hybrid_runtime,
    )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    gym_env_pb2_grpc.add_ArmEnvServicer_to_server(servicer, server)
    gym_v2_pb2_grpc.add_GymEnvServicer_to_server(servicer_v2, server)
    server.add_insecure_port(f"{config.server.host}:{config.server.port}")
    server.start()
    typer.echo(
        f"Turret gRPC server listening on {config.server.host}:{config.server.port} with GymEnv v1 and GymEnv v2 "
        f"({observation_format.value}, {config.camera.width}x{config.camera.height}, "
        f"fovy={config.camera.fovy}, config={resolved_config_path})"
    )
    try:
        if not config.viewer.show_mujoco_viewer:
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
