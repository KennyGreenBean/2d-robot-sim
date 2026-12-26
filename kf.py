"""
kf.py = improve localization data using a standard (linear, discrete) Kalman filter

guess = (x, y, theta), the robot pose on the map
P = 3x3 covariance, how unsure the guess is. The diagonal holds the variances (std dev squared).

Each step has two halves:
    predict: guess = guess + movement         P = P + Q        (Q = how noisy the wheels are)
    correct: guess = guess + K (z - H guess)  P = (I - K H) P  (R = how noisy the measurement is)
K (the gain) = P / (P + R), but with matrices: near 1 trusts the measurement, near 0 the guess.

The filter is linear, because the curved maths (sin, cos, arctan2) is done BEFORE it:
    - the wheels' report is turned into a movement (dx, dy, dtheta) on the map
    - the landmark readings are turned into a pose on the map, by sensors_only.py
The price: it ignores that a heading error also pushes x and y off course, and it can't use
readings that aren't enough for a whole pose.
"""

import numpy as np

from frames import wrap_angle
from sensors import SENSORS
from sensors_only import locate_without_guess, readings_in_robot_frame
from simulate import move, wheel_noise_std

# H picks which parts of (x, y, theta) a measurement is about
H_POSITION = np.array([[1.0, 0.0, 0.0],
                       [0.0, 1.0, 0.0]])
H_HEADING = np.array([[0.0, 0.0, 1.0]])


def predict(guess, P, distance, turn, wheel_noise):
    # add the movement the wheels reported, and grow P to match
    movement = move(guess, distance, turn) - guess      # (dx, dy, dtheta) on the map
    guess = guess + movement
    guess[2] = wrap_angle(guess[2])
    distance_std, turn_std = wheel_noise_std(distance, turn, wheel_noise)
    Q = np.diag([distance_std**2, distance_std**2, turn_std**2])
    return guess, P + Q


def update(guess, P, z, H, R):
    # the Kalman filter correction. z = measurement, R = its covariance
    difference = z - H @ guess
    if H is H_HEADING:
        difference = wrap_angle(difference)     # 179 deg and -179 deg are 2 deg apart
    K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
    guess = guess + K @ difference
    guess[2] = wrap_angle(guess[2])
    return guess, (np.eye(3) - K @ H) @ P


def pose_noise(readings, imu_noise):
    # roughly how noisy the pose from locate_without_guess is: variances of (position, heading)
    seen = readings_in_robot_frame(readings)
    # one landmark: distance error along the line of sight, angle error sideways. Use the average
    spot = np.mean([(SENSORS[i].range_noise**2 + (d * SENSORS[i].bearing_noise)**2) / 2
                    for i, _, d, _ in readings])
    if len({j for _, j, _, _ in readings}) >= 2:
        # heading comes from the landmarks: the more spread out they are, the better
        heading = spot / np.sum((seen - seen.mean(axis=0))**2)
    else:
        heading = imu_noise**2
    # more landmarks average out, but a heading error swings the position around them:
    # that error is sideways only, so half of it goes to x and half to y
    middle = seen.mean(axis=0)
    position = spot / len(readings) + heading * (middle @ middle) / 2
    return position, heading


def correct(guess, P, readings, heading, imu_noise):
    # update with the pose the landmarks give (if they give one), then the IMU's heading
    # heading = the IMU's reading, None = no IMU
    pose = locate_without_guess(readings, heading)
    if pose is not None:
        full = [r for r in readings if r[2] is not None and r[3] is not None]
        position_var, heading_var = pose_noise(full, imu_noise)
        guess, P = update(guess, P, pose[:2], H_POSITION, np.eye(2) * position_var)
        if len({j for _, j, _, _ in full}) >= 2:    # with one, its heading is just the IMU's
            guess, P = update(guess, P, pose[2:], H_HEADING, np.array([[heading_var]]))
    if heading is not None:
        guess, P = update(guess, P, np.array([heading]), H_HEADING, np.array([[imu_noise**2]]))
    return guess, P
