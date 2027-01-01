"""End-to-end checks for the optional native WAM-V16 backend."""

from pathlib import Path

import numpy as np
import pytest
import yaml

import irsim
from irsim.lib.algorithm.wave.field import WaveField
from irsim.lib.handler.kinematics_handler import UsvKinematics

SCENE = Path(__file__).parents[1] / "usage/27usv_world/wamv16_native.yaml"


def test_default_and_unsupported_backend():
    assert UsvKinematics("usv").backend == "python"
    with pytest.raises(ValueError, match="backend"):
        UsvKinematics("usv", backend="typo")
    with pytest.raises(ValueError, match="stock"):
        UsvKinematics("usv", backend="native", vessel="wamv")
    with pytest.raises(ValueError, match="stock"):
        UsvKinematics("usv", backend="native", vessel="wamv16", twj_max=800)


@pytest.mark.parametrize("waves", [True, False])
def test_native_step(tmp_path, monkeypatch, waves):
    pytest.importorskip("usv_core")
    config = yaml.safe_load(SCENE.read_text())
    config["world"]["step_time"] = 0.025
    if not waves:
        del config["world"]["wave"]
    path = tmp_path / "native.yaml"
    path.write_text(yaml.safe_dump(config))
    env = irsim.make(str(path), headless=True)
    try:
        field = WaveField(seed=7)
        kf = env.robot.kf
        assert kf.backend == "native"
        if waves:
            x, y = np.arange(3), np.arange(4)[:, None]
            np.testing.assert_allclose(
                env.wave.elevation(x, y, 1.0), field.elevation(x, y, 1.0)
            )

            def forbidden(*args, **kwargs):
                pytest.fail("Python wave force applied to a native boat")

            monkeypatch.setattr(env.wave, "wrench_many", forbidden)

        def no_python_step(*args, **kwargs):
            pytest.fail("Python and native dynamics must not both run")

        monkeypatch.setattr(kf.model, "step_eta_nu", no_python_step)
        start = env.get_robot_state().ravel().copy()
        for i in range(12):
            state = env.get_robot_state().ravel().copy()
            t = i * 0.025
            tau = (
                field.wrench(state[:3], state[3:], kf.hull, t) if waves else np.zeros(3)
            )
            np.testing.assert_allclose(env.wave_wrench(), tau, atol=1e-8)
            command = np.array([120.0, -30.0])
            predicted = kf.native.core.step(state, command, t, 0.025)
            env.step(command[:, None])
            np.testing.assert_allclose(
                env.get_robot_state().ravel(), predicted, atol=1e-12, rtol=0
            )
            if waves:
                np.testing.assert_allclose(kf.tau_env, tau, atol=1e-8)
            else:
                assert kf.tau_env is None
        assert len(env.get_lidar_scan()["ranges"]) == 180
        env.reset()
        env.step(command[:, None])
        np.testing.assert_allclose(
            env.get_robot_state().ravel(),
            kf.native.core.step(start, command, 0.0, 0.025),
        )
    finally:
        env.end(0)


def test_mixed_backends(tmp_path):
    pytest.importorskip("usv_core")
    config = yaml.safe_load(SCENE.read_text())
    config["robot"] = [
        {
            "kinematics": {"name": "usv", "vessel": "wamv16", "backend": backend},
            "state": [12, y, 0, 0, 0, 0],
        }
        for backend, y in zip(("python", "native", "native"), (8, 20, 32), strict=True)
    ]
    path = tmp_path / "mixed.yaml"
    path.write_text(yaml.safe_dump(config))
    env = irsim.make(str(path), headless=True)
    try:
        expected = [env.wave_wrench(robot) for robot in env.robot_list]
        assert len(expected) == 3
        env.step([np.array([[100.0], [105.0]]) for _ in expected])
        for robot, tau in zip(env.robot_list, expected, strict=True):
            np.testing.assert_allclose(robot.kf.tau_env, tau, atol=1e-8)
    finally:
        env.end(0)
