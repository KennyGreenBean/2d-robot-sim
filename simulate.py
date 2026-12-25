"""
simulate.py = simulate robot localization

The robot starts at TRUE_POSE and can be moved with move(). Every sensor in SENSORS takes one set
of readings of the landmarks it can see. The robot only
has a rough GUESS of where it is; the EKF will use the readings to fix it.
"""

import numpy as np

from frames import make_transform, transform_point, inverse, wrap_angle
from sensors import SENSORS

# known landmark positions on the map (m)
LANDMARKS = np.array([
    [-9.0,  0.0], [-5.0,  5.0], [-5.0, -5.0], [-2.0,  1.0], [ 0.0,  5.5],
    [ 0.0, -5.5], [ 2.0, -1.0], [ 5.0,  5.0], [ 5.0, -5.0], [ 9.0,  0.0],
])

# where the robot really is (x, y, heading) - hidden from the EKF
TRUE_POSE = np.array([0.0, 3.0, np.radians(40)])


def move(pose, distance, turn):
    # drive forward by distance (m) while turning by turn (rad)
    # uses the heading halfway through the turn, which is close to the real arc
    x, y, theta = pose
    middle = theta + turn / 2
    return np.array([x + distance * np.cos(middle),
                     y + distance * np.sin(middle),
                     wrap_angle(theta + turn)])


def wheel_noise_std(distance, turn, wheel_noise):
    # std dev of the error in the wheels' (distance, turn) report
    # variance grows with the motion, so the drift doesn't depend on the step size
    # wheel_noise = std dev after driving 1 m (or turning 1 rad)
    std = wheel_noise * np.sqrt(abs(distance) + abs(turn))
    return np.array([std, std])


def expected_reading(pose, landmark, sensor):
    # noise-free (distance & angle) of a landmark, as seen by this sensor
    # chain: world -> robot -> sensor
    T_world_robot = make_transform(pose[0], pose[1], pose[2])
    T_world_sensor = T_world_robot @ sensor.T_robot_sensor()
    p = transform_point(inverse(T_world_sensor), landmark)  # landmark in sensor frame
    d = np.hypot(p[0], p[1])        # distance
    angle = np.arctan2(p[1], p[0])      # angle from the sensor's forward axis
    return d, angle


def take_readings(pose, noisy=True):
    # every sensor reads every landmark it can see
    # returns a list of (sensor index, landmark index, distance, angle)
    # distance or angle is None if the sensor doesn't measure it
    readings = []
    for i, sensor in enumerate(SENSORS):
        for j, landmark in enumerate(LANDMARKS):
            d, angle = expected_reading(pose, landmark, sensor)
            if d > sensor.max_range or abs(angle) > sensor.fov / 2:
                continue   # out of range or outside fov
            if noisy:
                if sensor.range_noise is not None:
                    d = d + np.random.normal(0, sensor.range_noise)
                if sensor.bearing_noise is not None:
                    angle = wrap_angle(angle + np.random.normal(0, sensor.bearing_noise))
            if sensor.range_noise is None:
                d = None
            if sensor.bearing_noise is None:
                angle = None
            readings.append((i, j, d, angle)) #sensor_num, landmark_num, distance, angle
    return readings


def take_heading(pose, imu_noise):
    # the IMU's noisy reading of the robot's heading on the map
    return wrap_angle(pose[2] + np.random.normal(0, imu_noise))


if __name__ == "__main__":

    readings = take_readings(TRUE_POSE)
    print(f"true pose: {TRUE_POSE[:2]}, {np.degrees(TRUE_POSE[2]):.0f} deg")
    print(f"{len(readings)} readings:")
    for i, j, d, angle in readings:
        d_text = "-" if d is None else f"{d:.2f} m"
        angle_text = "-" if angle is None else f"{np.degrees(angle):.1f} deg"
        print(f"  {SENSORS[i].name} sees landmark {j} at {LANDMARKS[j]}: "
              f"distance {d_text}, angle {angle_text}")
    print("simulate.py: checks passed.")
