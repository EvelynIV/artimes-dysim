from __future__ import annotations

from pathlib import Path
import unittest

import typer

from lockon.commands.app import (
    CONFIG_ROOT,
    DEFAULT_TURRET_SERVER_CONFIG,
    ObservationFormat,
    _load_turret_server_config,
)


class TestTurretServerConfig(unittest.TestCase):
    def test_load_default_turret_server_config(self) -> None:
        config, resolved_path = _load_turret_server_config(DEFAULT_TURRET_SERVER_CONFIG)

        self.assertEqual(resolved_path, DEFAULT_TURRET_SERVER_CONFIG.resolve())
        self.assertEqual(config.server.host, "0.0.0.0")
        self.assertEqual(config.server.port, 50051)
        self.assertEqual(config.camera.width, 640)
        self.assertEqual(config.video.observation_format, ObservationFormat.RGB.value)
        self.assertFalse(config.dynamixel.enabled)

    def test_load_relative_turret_server_config_path(self) -> None:
        config, resolved_path = _load_turret_server_config(Path("turret_server/hybrid.yaml"))

        self.assertEqual(resolved_path, (CONFIG_ROOT / "turret_server/hybrid.yaml").resolve())
        self.assertTrue(config.dynamixel.enabled)

    def test_invalid_turret_server_config_raises(self) -> None:
        with self.assertRaises(typer.BadParameter):
            _load_turret_server_config(Path("turret_server/missing.yaml"))
