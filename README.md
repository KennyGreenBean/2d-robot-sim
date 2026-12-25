# 2D Robot Sim

A small simulation of a robot on a 2D map that you can drive around. It works out where the
robot is by combining a rough guess with noisy sensor readings of known landmarks,
using an **Extended Kalman Filter (EKF)**.

As you drive, the EKF repeats two steps:

- **Predict**: move the guess by what the wheels report.
- **Correct**: use the landmark readings to fix the guess.

This is a **constant EKF**. A normal one also tracks how unsure it is and changes how much it
trusts its guess to match. Here that trust never changes. It's set by `TRUST` in `ekf.py`:
bigger numbers follow the sensors more, smaller ones follow the wheels more.

## How it works

1. The map has 10 landmarks at known positions.
2. The robot has a true position and heading that the EKF can't see.
3. Sensors on the robot measure the distance and angle to each landmark they can see,
   with random noise added. An **IMU** also measures the heading, like a compass.
4. The EKF starts from a rough guess and uses each reading to move the guess closer
   to the truth.
5. The wheels report each movement with a small random error. Those errors
   add up, so a guess based on the wheels alone drifts away. The landmarks pull the EKF back.

## Files

| File | What it does |
|---|---|
| `frames.py` | Converts points between the world, robot and sensor frames using 3x3 matrices |
| `sensors.py` | Sensor definitions (mounting spot, direction, noise, range, field of view) and the list of sensors on the robot |
| `simulate.py` | Landmark positions, the starting robot pose, fake noisy readings, and how the robot moves |
| `ekf.py` | The EKF predict and correct steps, and the Jacobian (how readings change when the pose changes) |
| `sensors_only.py` | Works out the pose from the landmark and IMU readings alone, with no guess |
| `drive.py` | One step of driving: move the robot, then update the estimates |
| `main.py` | Interactive window for trying it out |

## Setup

Needs Python 3.10 or newer, plus `numpy` and `matplotlib`:

```
pip install numpy matplotlib
```

## Run

```
python main.py
```

In the window you can:

- **Drive** with W A S D or the arrow keys. The white robot is the real one.
- Compare the **EKF** (solid blue) with **wheels only** (dashed orange), which never looks
  at the landmarks, and **sensors only** (dashed green), which only uses the
  landmark and IMU readings.
  The lines behind them show the paths. The green dots are separate sensors-only results.
- Use the **noise** sliders to make the sensors or the wheels less reliable.
- Turn the **front** and **rear** sensors and the **IMU** on or off. Turn them all off to watch the EKF drift,
  then turn them back on to watch it recover.
- Click **Add sensor** to put another sensor on the robot. The dashed blue shape on the map
  shows what it will see. Added sensors last until you close the window. To keep one, add it
  to the list in `sensors.py`.
- **Click the map** to start somewhere else, or click **Restart**.
- Use the **starting guess** sliders to make the starting guess wrong. They start at 0, and
  moving them restarts the drive.

With the IMU on, sensors only needs to see just 1 landmark. With it off, it needs 2: with one,
the robot could be anywhere on a circle around it, because its heading is unknown. The window
says so when this happens.

You can also run `python sensors.py`, `python simulate.py` or `python drive.py` on their own for quick
checks in the terminal.
