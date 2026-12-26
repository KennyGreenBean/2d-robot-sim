# 2D Robot Sim

A small simulation of a robot on a 2D map that you can drive around. It works out where the
robot is by combining a rough guess with noisy sensor readings of known landmarks,
using a standard (linear, discrete) **Kalman filter (KF)**.

As you drive, the KF repeats two steps:

- **Predict**: move the guess by what the wheels report. The KF gets less sure of itself.
- **Correct**: use the landmark and IMU readings to fix the guess. The KF gets more sure.

How sure it is lives in a 3x3 covariance matrix `P`. It decides how much each reading moves the
guess: a lot when the KF is unsure, a little when it's confident. The shaded blue ellipse in the
window is drawn from `P`. If `P` is right, the robot's true position is inside it 95% of the time.

![Position error and NEES over 200 drives](benchmark.png)

## How it works

1. The map has 10 landmarks at known positions.
2. The robot has a true position and heading that the KF can't see.
3. Sensors on the robot measure the distance and angle to each landmark they can see,
   with random noise added. An **IMU** also measures the heading, like a compass.
4. The KF starts from a rough guess, with a `P` that says how rough, and uses each reading
   to move the guess closer to the truth.
5. The wheels report each movement with a small random error. Those errors
   add up, so a guess based on the wheels alone drifts away. The landmarks pull the KF back.

The filter itself is linear. The curved maths (sin, cos, arctan2) happens before it: the wheels'
report is turned into a movement on the map, and the landmark readings into a pose on the map.
That keeps the filter simple, but it can't use a sensor that measures only distance or only angle.

## Files

| File | What it does |
|---|---|
| `frames.py` | Converts points between the world, robot and sensor frames using 3x3 matrices |
| `sensors.py` | Sensor definitions (mounting spot, direction, noise, range, field of view) and the list of sensors on the robot |
| `simulate.py` | Landmark positions, the starting robot pose, fake noisy readings, and how the robot moves |
| `kf.py` | The Kalman filter's predict and correct steps |
| `sensors_only.py` | Works out the pose from the landmark and IMU readings alone, with no guess |
| `drive.py` | One step of driving: move the robot, then update the estimates |
| `main.py` | Interactive window for trying it out |
| `test_kf.py` | Checks of the filter's maths |
| `benchmark.py` | Compares the three methods over 200 random drives |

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
- Compare the **KF** (solid blue) with **wheels only** (dashed orange), which never looks
  at the landmarks, and **sensors only** (dashed green), which only uses the
  landmark and IMU readings.
  The lines behind them show the paths. The green dots are separate sensors-only results.
- Use the **noise** sliders to make the sensors or the wheels less reliable.
- Turn the **front** and **rear** sensors and the **IMU** on or off. Turn them all off to watch the KF drift,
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

## Tests

```
python test_kf.py
```

This checks that `P` grows with the sensors off and shrinks with each correction, and that `P`
stays a valid covariance over 10 minutes of driving.

## Benchmark

```
python benchmark.py
```

It takes under a minute, prints the numbers below and saves `benchmark.png`. The seeds are fixed, so
it gives the same results every time.

There are 200 drives of 60 seconds between random spots on the map, at 0.5 to 2 m/s, with both sensors
and the IMU on and the noise at the window's defaults. Starting errors are drawn from the KF's
starting `P` (0.5 m, 0.5 m, 15°). All three methods see the same drive and the same noise. Errors are
taken right after each set of readings, five times a second.

Sensors only had no answer 3.6% of the time, so the fair comparison is the time steps where it did:

| Method | Position RMSE | Heading RMSE |
|---|---|---|
| Wheels only | 3.001 m | 25.63° |
| Sensors only | 0.309 m | 3.27° |
| KF | 0.088 m | 1.75° |

Over every time step, the KF's RMSE is 0.090 m and 1.78°. While sensors only has no answer, it's
0.134 m and 2.54°.

**Does `P` match the real error?** NEES is the squared error measured in the KF's own standard
deviations. For three numbers (x, y, heading) it should average 3: higher means overconfident, lower
means too cautious. It averages **2.54**, and the true position is inside the 95% ellipse 97.6% of the time,
so the KF is a bit too cautious.

## Limitations

- It's all simulated. The noise is random with no bias, and the KF is told exactly how big it is.
  Real wheels slip and real sensors drift, so these numbers won't carry over to a real robot.
- The landmarks' positions are known, and the robot always knows which landmark it's looking at.
- There are no wrong readings, and nothing blocks the view of a landmark.
- The KF treats heading errors and position errors as unrelated, but really a wrong heading also
  pushes the position off course.
- Sensors only uses a simple average of the landmarks it sees, not the best possible fit, so a better
  version would close some of the gap to the KF.
