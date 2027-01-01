"""Run the WAM-V16 native backend and compare each actual step with a prediction."""

from pathlib import Path

import numpy as np

import irsim


def main():
    scene = Path(__file__).with_suffix(".yaml")
    env = irsim.make(str(scene), headless=True)
    try:
        command = np.array([140.0, 120.0])
        model = env.robot.kf.native.core
        expected = model.rollout(
            env.get_robot_state().ravel(), np.tile(command, (100, 1)), dt=env.step_time
        )
        for state in expected:
            env.step(command.reshape(2, 1))
            np.testing.assert_allclose(
                env.get_robot_state().ravel(), state, atol=1e-9, rtol=0
            )
        print(
            "native OK | steps=100 | lidar beams=", len(env.get_lidar_scan()["ranges"])
        )
        print("state:", env.get_robot_state().ravel())
        print("wave wrench:", env.wave_wrench())
    finally:
        env.end(0)


if __name__ == "__main__":
    main()
