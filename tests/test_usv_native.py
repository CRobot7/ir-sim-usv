"""End-to-end checks for the optional native USV backend."""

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
            "kinematics": {"name": "usv", "vessel": vessel, "backend": backend},
            "state": [12, y, 0, 0, 0, 0],
        }
        for backend, vessel, y in [
            ("python", "wamv16", 8),
            ("native", "wamv", 20),
            ("native", "monohull", 32),
        ]
    ]
    path = tmp_path / "mixed.yaml"
    path.write_text(yaml.safe_dump(config))
    env = irsim.make(str(path), headless=True)
    try:
        field = WaveField(seed=7)
        expected = [
            field.wrench(
                robot.state[:3].ravel(), robot.state[3:].ravel(), robot.kf.hull, 0.0
            )
            for robot in env.robot_list
        ]
        assert len(expected) == 3
        env.step([np.array([[100.0], [105.0]]) for _ in expected])
        for robot, tau in zip(env.robot_list, expected, strict=True):
            np.testing.assert_allclose(robot.kf.tau_env, tau, atol=1e-8)
    finally:
        env.end(0)


@pytest.mark.parametrize(
    "vessel", ["wamv", "wamv16", "monohull", str(SCENE.with_name("custom_boat.yaml"))]
)
def test_parameterized_native(vessel):
    core = pytest.importorskip("usv_core")
    field = WaveField(seed=7)
    kf = UsvKinematics("usv", backend="native", vessel=vessel, twj_max=28)
    kf.prepare_native_step(field, 3.25)
    rng = np.random.default_rng(74)
    states = rng.normal(size=(128, 6))
    commands = rng.uniform(-500, 800, (128, 2))
    for change in (None, "payload", "displacement"):
        if change == "payload":
            kf.set_payload(12)
        if change == "displacement":
            kf.set_displacement(kf.default_mass + 5)
        tau = field.wrench_many(
            states[:, :3], states[:, 3:], [kf.hull] * len(states), 3.25
        )
        expected = np.array(
            [
                np.concatenate(kf.model.step_eta_nu(s[:3], s[3:], u, 0.05, w))
                for s, u, w in zip(states, commands, tau, strict=True)
            ]
        )
        result, loads = kf.native.core.step(states, commands, 3.25, wrench=True)
        np.testing.assert_allclose(loads, tau, atol=1e-8, rtol=0)
        np.testing.assert_allclose(result, expected, atol=1e-10, rtol=0)
    assert core.Vessel.from_yaml(vessel).step(states, commands, 0).shape == states.shape
