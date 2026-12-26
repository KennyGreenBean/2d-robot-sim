"""
sensors_only.py = work out the pose from the landmark readings and the IMU alone.

NOT a Kalman filter: it has no starting guess and remembers nothing between readings.
"""

import numpy as np

from frames import make_transform, transform_point
from sensors import SENSORS
from simulate import LANDMARKS

def readings_in_robot_frame(readings):
    # where each reading says its landmark sits, seen from the robot
    return np.array([transform_point(SENSORS[i].T_robot_sensor(), [d * np.cos(a), d * np.sin(a)])
                     for i, _, d, a in readings])


def pose_from_readings(readings, heading=None):
    # direct mapping, readings -> pose (no guess)
    seen = readings_in_robot_frame(readings)
    on_map = LANDMARKS[[j for _, j, _, _ in readings]]
    if heading is None:
        # heading = turn that lines up the landmark layout the robot sees with the map
        # (each landmark measured from the middle of the group, then summed)
        seen_c = seen - seen.mean(axis=0)
        map_c = on_map - on_map.mean(axis=0)
        heading = np.arctan2(np.sum(seen_c[:, 0] * map_c[:, 1] - seen_c[:, 1] * map_c[:, 0]),
                             np.sum(seen_c * map_c))
    # position = middle of the group on the map, minus where the robot saw it (turned by heading)
    x, y = on_map.mean(axis=0) - make_transform(0, 0, heading)[:2, :2] @ seen.mean(axis=0)
    return np.array([x, y, heading])


def locate_without_guess(readings, heading=None):
    # pose straight from the readings, or None if they can't locate the robot
    # heading = the IMU's reading, None = no IMU
    readings = [r for r in readings if r[2] is not None and r[3] is not None]
    landmarks_seen = len({j for _, j, _, _ in readings})
    if landmarks_seen >= 2:
        return pose_from_readings(readings)             # the landmarks give the heading too
    if landmarks_seen == 1 and heading is not None:
        return pose_from_readings(readings, heading)    # one landmark needs the IMU's heading
    return None
