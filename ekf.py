"""
ekf.py = improve localization data using a constant EKF

guess = (x, y, theta), the robot pose on the map
A normal EKF also tracks how unsure it is and changes its weights to match. This one doesn't:
its trust in the guess never changes, so neither does the balance between guess and sensors.
Works with sensors that measure distance, angle, or both.
"""

import numpy as np

from frames import wrap_angle
from sensors import SENSORS
from simulate import LANDMARKS, expected_reading, move

# how far off we assume the guess is, always (x in m, y in m, heading in rad)
# bigger = follow the sensors more, smaller = follow the wheels more
TRUST = np.array([0.08, 0.08, np.radians(3)])


def measurement_jacobian(pose, landmark, sensor):
    # H = how (distance, angle) change when (x, y, theta) change a little
    # row 0 = distance, row 1 = angle
    x, y, theta = pose
    c, s = np.cos(theta), np.sin(theta)
    mx, my = sensor.x, sensor.y

    # sensor position on the map = robot position + mounting offset turned by theta
    sx = x + c * mx - s * my
    sy = y + s * mx + c * my
    # derivatives of sx and sy with respect to theta
    dsx_dth = -s * mx - c * my
    dsy_dth = c * mx - s * my

    # landmark distance relative to the sensor
    dx = landmark[0] - sx
    dy = landmark[1] - sy
    q = dx**2 + dy**2
    d = np.sqrt(q)

    # distance = sqrt(dx^2 + dy^2)
    # angle    = arctan2(dy, dx) - theta - mount angle
    # moving the robot +x makes dx smaller, so signs flip
    return np.array([
        [-dx / d, -dy / d, -(dx * dsx_dth + dy * dsy_dth) / d], # distance
        [ dy / q, -dx / q,  (dy * dsx_dth - dx * dsy_dth) / q - 1], # angle
    ])


def predict(guess, distance, turn):
    # move the guess by what the wheels reported
    return move(guess, distance, turn)


def nudge(guess, difference, slopes, noise):
    # move the guess part of the way towards one measurement
    # difference = measured - expected, slopes = how the measurement changes with (x, y, theta)
    # weight on the measurement = trust^2 / (trust^2 + noise^2)
    trust = TRUST**2 * slopes
    guess = guess + trust / (trust @ slopes + noise**2) * difference
    guess[2] = wrap_angle(guess[2])
    return guess


def correct(guess, readings):
    # nudge the guess with every distance and angle to a landmark
    for i, j, distance, angle in readings:
        sensor, landmark = SENSORS[i], LANDMARKS[j]
        if distance is not None:
            expected = expected_reading(guess, landmark, sensor)[0]
            slopes = measurement_jacobian(guess, landmark, sensor)[0]
            guess = nudge(guess, distance - expected, slopes, sensor.range_noise)
        if angle is not None:
            expected = expected_reading(guess, landmark, sensor)[1]
            slopes = measurement_jacobian(guess, landmark, sensor)[1]
            guess = nudge(guess, wrap_angle(angle - expected), slopes, sensor.bearing_noise)
    return guess


def correct_heading(guess, heading, imu_noise):
    # nudge the guess with the IMU's heading
    return nudge(guess, wrap_angle(heading - guess[2]), np.array([0.0, 0.0, 1.0]), imu_noise)
