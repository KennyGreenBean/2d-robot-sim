"""
test_kf.py = checks that the Kalman filter's maths is right. Run with: python test_kf.py
"""

import numpy as np

from drive import DriveSim
from kf import H_HEADING, correct, update
from sensors import IMU_NOISE
from simulate import take_readings


def test_P_grows_without_sensors():
    # driving straight: position and heading each get less certain
    # (checked apart, because they have different units)
    sim = DriveSim([-9.0, 0.0, 0.0], [-9.0, 0.0, 0.0])
    for _ in range(10):
        before = sim.P
        for _ in range(25):
            sim.step(1.5, 0.0, 0.04, 0.05, [False, False], None)
        assert np.trace(sim.P[:2, :2]) > np.trace(before[:2, :2])
        assert sim.P[2, 2] > before[2, 2]

    # driving in circles: position can get more certain for a while, because a heading error
    # cancels itself out on the way back. The determinant (overall size of P) still only grows.
    sim = DriveSim([-5.0, -2.5, 0.0], [-5.0, -2.5, 0.0])
    for _ in range(30):
        before = sim.P
        for _ in range(25):
            sim.step(1.5, np.radians(25), 0.04, 0.05, [False, False], None)
        assert np.linalg.det(sim.P) > np.linalg.det(before)
        assert sim.P[2, 2] > before[2, 2]


def test_correct_shrinks_P():
    pose, P = np.array([0.0, 3.0, 0.5]), np.eye(3) * 0.1**2
    readings = take_readings(pose, noisy=False)
    guess, after = correct(pose, P, readings, pose[2], IMU_NOISE)
    assert np.all(np.diag(after) < np.diag(P))
    assert np.allclose(guess, pose)             # perfect readings leave a perfect guess alone


def test_no_readings_change_nothing():
    pose, P = np.array([0.0, 3.0, 0.5]), np.eye(3) * 0.1**2
    guess, after = correct(pose, P, [], None, None)
    assert np.array_equal(guess, pose) and np.array_equal(after, P)


def test_heading_wraps():
    # guess at 179 deg, measured -179 deg: 2 deg apart, not 358
    guess, _ = update(np.array([0.0, 0.0, np.radians(179)]), np.eye(3) * 0.1**2,
                      np.array([np.radians(-179)]), H_HEADING, np.array([[0.1**2]]))
    assert np.isclose(abs(guess[2]), np.pi)     # equally sure of both: ends up halfway, at 180


def test_P_stays_valid():
    # 10 minutes of driving, with the sensors switching on and off
    start = np.array([-5.0, -2.5, 0.0])
    sim = DriveSim(start, start + [0.5, -0.3, np.radians(10)])
    for n in range(15000):
        if n % 100 == 0:
            turn_rate = np.random.uniform(-1.5, 1.5)
            enabled = list(np.random.random(2) < 0.6)
            imu_noise = IMU_NOISE if np.random.random() < 0.6 else None
        sim.step(1.5, turn_rate, 0.04, 0.05, enabled, imu_noise)
        assert np.allclose(sim.P, sim.P.T, rtol=0, atol=1e-12)
        assert np.linalg.eigvalsh(sim.P).min() > -1e-12     # no negative variance in any direction


if __name__ == "__main__":
    np.random.seed(0)
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"{name}: passed")
    print("test_kf.py: all checks passed.")
