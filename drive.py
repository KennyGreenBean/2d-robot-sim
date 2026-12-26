"""
drive.py = the user drives the robot while it works out where it is.

Each step:
    1. the robot really moves (truth, hidden from the estimates)
    2. its wheels report how far they think it moved, with noise
    3. predict: "wheels only" and the KF move by what the wheels reported,
       and the KF gets less sure of itself (P grows)
    4. a few times per second, landmark and IMU (heading) readings arrive:
       the KF corrects itself, and "sensors only" works out a fresh pose from nothing else
"""

import numpy as np

from kf import correct, predict
from simulate import move, take_heading, take_readings, wheel_noise_std
from frames import wrap_angle
from sensors import IMU_NOISE
from sensors_only import locate_without_guess

SENSE_EVERY = 0.2    # seconds between sets of landmark readings
MIN_RANGE = 0.5      # ignore closer landmarks (m): their angle swings too fast to trust
TRAIL_STEP = 0.1     # distance between saved trail points (m)
TRAIL_POINTS = 500   # points kept per trail (about 50 m): longer ones slow the window down
MAP_LIMIT = np.array([9.6, 6.6])   # the robot can't drive past this x, y (m)

# how unsure the KF is of its starting guess: std dev of (x in m, y in m, heading in rad)
# the window's starting guess sliders go up to 1.5 m and 45 deg, and these make that 3 std devs:
# the worst starting guess a user can pick is unlikely, but still believable to the KF
START_STD = np.array([0.5, 0.5, np.radians(15)])


class DriveSim:
    def __init__(self, truth, guess):
        self.truth = np.array(truth, dtype=float)
        # name -> estimated pose, or None if it can't tell
        # wheels only and the KF start from the same guess, sensors only never gets one
        self.estimates = {"wheels only": np.array(guess),
                          "sensors only": None,
                          "KF": np.array(guess)}
        self.P = np.diag(START_STD**2)      # how unsure the KF is, see kf.py
        self.readings = []
        self.since_sensed = SENSE_EVERY     # so the first step takes readings
        self.distance = 0.0
        self.trails = {"true": [], "wheels only": [], "sensors only": [], "KF": []}
        self.add_to_trails()

    def step(self, speed, turn_rate, dt, wheel_noise, enabled, imu_noise=None):
        # speed in m/s, turn_rate in rad/s, dt in seconds, imu_noise in rad (None = IMU off)
        distance, turn = speed * dt, turn_rate * dt
        moved = move(self.truth, distance, turn)
        if np.any(np.abs(moved[:2]) > MAP_LIMIT):
            distance = 0.0                  # at the edge: can still turn
            moved = move(self.truth, distance, turn)
        self.truth = moved
        self.distance += abs(distance)

        std = wheel_noise_std(distance, turn, wheel_noise)
        wheel_distance = distance + np.random.normal(0, std[0])
        wheel_turn = turn + np.random.normal(0, std[1])
        self.estimates["wheels only"] = move(self.estimates["wheels only"],
                                             wheel_distance, wheel_turn)
        self.estimates["KF"], self.P = predict(self.estimates["KF"], self.P,
                                                wheel_distance, wheel_turn, wheel_noise)

        self.since_sensed += dt
        if self.since_sensed >= SENSE_EVERY:
            self.since_sensed = 0.0
            self.sense(enabled, imu_noise)

        self.add_to_trails()

    def sense(self, enabled, imu_noise):
        self.readings = [r for r in take_readings(self.truth)
                         if enabled[r[0]] and (r[2] is None or r[2] > MIN_RANGE)]
        heading = None
        if imu_noise is not None:
            heading = take_heading(self.truth, imu_noise)
        self.estimates["KF"], self.P = correct(self.estimates["KF"], self.P, self.readings,
                                                heading, imu_noise)
        self.estimates["sensors only"] = locate_without_guess(self.readings, heading)

    def add_to_trails(self):
        self.add_to_trail("true", self.truth)
        for name, pose in self.estimates.items():
            if pose is not None:
                self.add_to_trail(name, pose)

    def add_to_trail(self, name, pose):
        trail = self.trails[name]
        if not trail or np.hypot(*(pose[:2] - trail[-1])) >= TRAIL_STEP:
            trail.append(pose[:2].copy())
            del trail[:-TRAIL_POINTS]               # forget the oldest points


if __name__ == "__main__":
    # drive a big loop and compare the estimates at the end
    np.random.seed(0)
    start = np.array([-5.0, -2.5, 0.0])
    sim = DriveSim(start, start + [0.5, -0.3, np.radians(10)])
    for _ in range(1500):
        sim.step(1.5, np.radians(25), 0.04, 0.05, [True, True], IMU_NOISE)
    print(f"drove {sim.distance:.0f} m")
    for name, pose in sim.estimates.items():
        if pose is None:
            print(f"  {name:<12} can't locate")
            continue
        off = np.hypot(*(pose[:2] - sim.truth[:2]))
        turn_off = np.degrees(abs(wrap_angle(pose[2] - sim.truth[2])))
        print(f"  {name:<12} off by {off:.2f} m, {turn_off:.1f} deg")
