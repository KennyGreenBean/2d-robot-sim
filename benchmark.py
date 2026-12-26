"""
benchmark.py = compare wheels only, sensors only and the KF over many random drives.

Every drive is one DriveSim, so all three methods see the same path and the same noise.
Run with: python benchmark.py
"""

import numpy as np
import matplotlib.pyplot as plt

from drive import SENSE_EVERY, START_STD, DriveSim
from frames import wrap_angle
from sensors import IMU_NOISE, SENSORS

SEED = 0
DRIVES = 200
SECONDS = 60            # length of each drive
DT = 0.04               # seconds per step
WHEEL_NOISE = 0.05      # same as the window's default
AREA = np.array([8.5, 5.5])     # the robot drives between random spots inside this x, y (m)
MAX_TURN = np.radians(100)      # rad/s, same as the window
CHI2_95 = 5.991         # chi-square value for 95% with 2 numbers (x and y)

METHODS = ["wheels only", "sensors only", "KF"]
COLORS = {"wheels only": "#d9622b", "sensors only": "#1f9e6e", "KF": "#2f7de1"}


def steer(pose, target):
    # turn rate that points the robot at the target
    to_target = np.arctan2(target[1] - pose[1], target[0] - pose[0])
    return np.clip(3 * wrap_angle(to_target - pose[2]), -MAX_TURN, MAX_TURN)


def pose_error(pose, truth):
    # (x, y, heading) error, or nan if there is no estimate
    if pose is None:
        return np.full(3, np.nan)
    off = pose - truth
    off[2] = wrap_angle(off[2])
    return off


def run_drive(seed):
    # returns the errors of each method (time x 3) and the KF's P (time x 3 x 3)
    # saved right after each set of readings, when sensors only has a fresh answer
    np.random.seed(seed)
    truth = np.random.uniform([-AREA[0], -AREA[1], -np.pi], [AREA[0], AREA[1], np.pi])
    guess = truth + np.random.normal(0, START_STD)      # drawn from the KF's starting P
    sim = DriveSim(truth, guess)
    target, speed = truth[:2], 0.0
    errors, covariances = {name: [] for name in METHODS}, []
    for _ in range(round(SECONDS / DT)):
        if np.hypot(*(target - sim.truth[:2])) < 1.0:       # there: pick somewhere new
            target, speed = np.random.uniform(-AREA, AREA), np.random.uniform(0.5, 2.0)
        sim.step(speed, steer(sim.truth, target), DT, WHEEL_NOISE, [True] * len(SENSORS), IMU_NOISE)
        if sim.since_sensed == 0:
            for name in METHODS:
                errors[name].append(pose_error(sim.estimates[name], sim.truth))
            covariances.append(sim.P)
    return errors, covariances


def rmse(errors):
    # (position in m, heading in deg)
    position = np.sqrt(np.mean(errors[..., 0]**2 + errors[..., 1]**2))
    return position, np.degrees(np.sqrt(np.mean(errors[..., 2]**2)))


def squared_size(errors, P):
    # error^T P^-1 error: the squared error measured in the KF's own std devs
    return np.einsum("...i,...i", errors, np.linalg.solve(P, errors[..., None])[..., 0])


def print_table(title, errors, names, mask):
    print(f"\n{title} ({mask.sum()} of {mask.size} time steps)")
    print(f"  {'method':<14}{'position RMSE':>14}{'heading RMSE':>14}")
    for name in names:
        position, heading = rmse(errors[name][mask])
        print(f"  {name:<14}{position:>12.3f} m{heading:>10.2f} deg")


def save_plot(times, errors, nees):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name in METHODS:
        squared = np.sum(errors[name][..., :2]**2, axis=2)
        left.plot(times, np.sqrt(np.nanmean(squared, axis=0)), color=COLORS[name], label=name)
    left.set(xlabel="time (s)", ylabel="position RMSE (m, log scale)", yscale="log",
             title=f"Position error over {DRIVES} drives")
    left.legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.62))
    # each NEES should be a chi-square value with 3 numbers: mean 3, variance 6
    # so the average over all the drives should stay in this band 95% of the time
    band = 1.96 * np.sqrt(6 / DRIVES)
    right.axhspan(3 - band, 3 + band, color="#d5d8dd", label="95% range if P is right")
    right.plot(times, nees.mean(axis=0), color=COLORS["KF"], lw=1, label="KF")
    right.set(xlabel="time (s)", ylabel="average NEES", ylim=(0, None),
              title="Does P match the real error? (ideal: 3)")
    right.legend(frameon=False)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("benchmark.png", dpi=130)
    plt.close(fig)


def run_all():
    # errors: method -> drives x time x 3, P: drives x time x 3 x 3
    results = [run_drive(SEED + n) for n in range(DRIVES)]
    errors = {name: np.array([e[name] for e, _ in results]) for name in METHODS}
    return errors, np.array([P for _, P in results])


if __name__ == "__main__":
    print(f"{DRIVES} drives of {SECONDS} s, seeds {SEED} to {SEED + DRIVES - 1}, dt {DT} s")
    print(f"wheel noise {WHEEL_NOISE}, IMU noise {np.degrees(IMU_NOISE):.1f} deg, starting error std "
          f"{START_STD[0]} m, {START_STD[1]} m, {np.degrees(START_STD[2]):.0f} deg")
    for s in SENSORS:
        print(f"{s.name} sensor: distance noise {s.range_noise} m, angle noise "
              f"{np.degrees(s.bearing_noise):.1f} deg, range {s.max_range} m, view {np.degrees(s.fov):.0f} deg")

    errors, P = run_all()
    answered = ~np.isnan(errors["sensors only"][..., 0])
    print_table("Every time step", errors, ["wheels only", "KF"], np.ones_like(answered))
    print_table("Only when sensors only has an answer", errors, METHODS, answered)
    print_table("Only when sensors only has no answer", errors, ["wheels only", "KF"], ~answered)
    print(f"\nsensors only has no answer {100 * np.mean(~answered):.1f}% of the time")

    nees = squared_size(errors["KF"], P)
    inside = squared_size(errors["KF"][..., :2], P[..., :2, :2]) < CHI2_95
    print(f"average NEES {nees.mean():.2f} (ideal 3)")
    print(f"true position inside the 95% ellipse {100 * inside.mean():.1f}% of the time")

    times = DT + SENSE_EVERY * np.arange(nees.shape[1])     # the first step takes readings
    save_plot(times, errors, nees)
    print("saved benchmark.png")
