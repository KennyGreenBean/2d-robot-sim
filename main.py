"""
main.py = interactive window: drive the robot with the keyboard while it works out where it is.
"""

import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider, Widget

from frames import make_transform, transform_point, wrap_angle
from sensors import IMU_NOISE, SENSORS, Sensor
from simulate import LANDMARKS, TRUE_POSE
from drive import MAP_LIMIT, DriveSim

DRIVE_SPEED = 2.0               # m/s
TURN_SPEED = np.radians(100)    # rad/s
DRIVE_KEYS = {"w": "forward", "up": "forward", "s": "back", "down": "back",
              "a": "left", "left": "left", "d": "right", "right": "right"}

ROBOT_RADIUS = 0.3      # m
CIRCLE = np.array([(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 49)])
CHI2_95 = 5.991     # chi-square value for 95% with 2 numbers (x and y)
MAX_SENSORS = 6     # as many tick boxes as fit
# what a new sensor can measure: label -> (distance, angle)
SENSOR_KINDS = {"distance + angle": (True, True), "angle only": (False, True),
                "distance only": (True, False)}

# dark theme
TEXT = "#ececec"
MUTED = "#a3a6ad"
GRID = "#363a41"
BACKGROUND = "#16171a"
PANEL = "#1e2024"         # behind the maps
BUTTON = "#2a2d33"
ACCENT = "#5aa2f5"
SENSOR_COLOR = "#8f939c"   # gray: sensors are background, not something to compare
# colour + line style for each pose, so they differ even in grayscale
COLORS = {"true": TEXT, "wheels only": "#f58a5b",
          "sensors only": "#35c98f", "KF": ACCENT}
STYLES = {"true": "-", "wheels only": "--", "sensors only": "--", "KF": "-"}
WIDTHS = {"sensors only": 3}    # thicker, so it still shows next to the KF


def error(pose, truth):
    # (position error in m, heading error in rad)
    position_error = np.hypot(pose[0] - truth[0], pose[1] - truth[1])
    heading_error = abs(wrap_angle(pose[2] - truth[2]))
    return position_error, heading_error


def view_outline(pose, sensor):
    # corners of the area a sensor can see, and the sensor's own spot, on the map
    x, y = transform_point(make_transform(*pose) @ sensor.T_robot_sensor(), [0.0, 0.0])
    facing = pose[2] + sensor.theta
    angles = np.linspace(facing - sensor.fov / 2, facing + sensor.fov / 2, 40)
    arc = np.column_stack([x + sensor.max_range * np.cos(angles),
                           y + sensor.max_range * np.sin(angles)])
    return np.vstack([[x, y], arc]), (x, y)


def ellipse_outline(center, P):
    # the area that should hold the robot's true position 95% of the time
    # eigenvectors of the x, y part of P = the ellipse's axes, eigenvalues = variance along them
    variances, axes = np.linalg.eigh(P[:2, :2])
    lengths = np.sqrt(CHI2_95 * np.maximum(variances, 0))    # maximum: rounding can give -1e-20
    return center + (CIRCLE * lengths) @ axes.T


def draw_landmarks(ax, **kwargs):
    # returns the triangles and the list of number labels
    triangles, = ax.plot(LANDMARKS[:, 0], LANDMARKS[:, 1], "^", color=MUTED, ms=8, **kwargs)
    return triangles, [ax.annotate(str(j), spot, textcoords="offset points", xytext=(7, 4),
                                   color=MUTED, fontsize=8, **kwargs)
                       for j, spot in enumerate(LANDMARKS)]


class Scene:
    """
    Everything that moves on one map. The shapes are made once, then update() moves them:
    making new ones for every frame is too slow.
    """

    def __init__(self, ax, close_up=False):
        self.ax = ax
        self.close_up = close_up    # a close-up follows the robot
        self.artists = []           # in drawing order, back to front
        if close_up:
            self.grid = self.line(GRID, lw=0.8)
            triangles, self.labels = draw_landmarks(ax, animated=True)
            for label in self.labels:
                label.set(clip_on=True, clip_box=ax.bbox)   # no text outside the map
        self.views = [self.area(SENSOR_COLOR, 0.12) for _ in range(MAX_SENSORS)]
        self.sight_lines = self.line(SENSOR_COLOR, lw=1, ls=":")
        if close_up:
            self.artists += [triangles, *self.labels]
        # sensors only makes separate fixes, not a path, so its trail is dots
        self.trails = {name: self.line(COLORS[name], lw=1.3, ls=STYLES[name], alpha=0.6)
                       if name != "sensors only" else
                       self.line(COLORS[name], ls="", marker=".", ms=4, alpha=0.6)
                       for name in COLORS}
        self.sensor_spots = self.line(SENSOR_COLOR, ls="", marker="s", ms=5)
        self.true_body = self.area(COLORS["true"], 0.85)
        self.bodies, self.noses = {}, {}
        for name in COLORS:
            width = WIDTHS.get(name, 2)
            self.bodies[name] = self.line(COLORS[name], lw=width, ls=STYLES[name])
            self.noses[name] = self.line(COLORS[name], lw=width)
        # on top of the robots: with the sensors on it's smaller than they are
        self.ellipse = self.area(COLORS["KF"], 0.35)
        self.ellipse_edge = self.line(COLORS["KF"], lw=1)
        self.new_view = self.area(ACCENT, 0.12)
        self.new_edge = self.line(ACCENT, lw=1.5, ls="--")
        self.new_spot = self.line(ACCENT, ls="", marker="s", ms=6)

    # animated = left out of the still picture, see build_gui()
    def line(self, color, **kwargs):
        line, = self.ax.plot([], [], color=color, animated=True, **kwargs)
        self.artists.append(line)
        return line

    def area(self, color, alpha):
        area = Polygon(np.zeros((1, 2)), facecolor=color, alpha=alpha, lw=0, animated=True)
        self.ax.add_patch(area)
        self.artists.append(area)
        return area

    def update(self, sim, enabled, new_sensor=None):
        truth = sim.truth
        if self.close_up:
            self.follow(truth)
        self.update_sensors(truth, sim.readings, enabled, new_sensor)
        for name, points in sim.trails.items():
            if points:
                self.trails[name].set_data(np.array(points).T)
            else:
                self.trails[name].set_data([], [])
        self.move_robot("true", truth)
        self.true_body.set_xy(truth[:2] + ROBOT_RADIUS * CIRCLE)
        outline = ellipse_outline(sim.estimates["KF"][:2], sim.P)
        self.ellipse.set_xy(outline)
        self.ellipse_edge.set_data(outline.T)
        for name, pose in sim.estimates.items():
            self.bodies[name].set_visible(pose is not None)
            self.noses[name].set_visible(pose is not None)
            if pose is not None:
                self.move_robot(name, pose)

    def move_robot(self, name, pose):
        # circle = body, line = which way it faces
        x, y, theta = pose
        self.bodies[name].set_data((pose[:2] + ROBOT_RADIUS * CIRCLE).T)
        self.noses[name].set_data([x, x + 0.6 * np.cos(theta)], [y, y + 0.6 * np.sin(theta)])

    def update_sensors(self, truth, readings, enabled, new_sensor):
        # each enabled sensor's view, and lines to the landmarks it saw
        spots = {}
        for i, view in enumerate(self.views):
            shown = i < len(SENSORS) and enabled[i]
            view.set_visible(shown)
            if shown:
                outline, spots[i] = view_outline(truth, SENSORS[i])
                view.set_xy(outline)
        self.sensor_spots.set_data([x for x, _ in spots.values()], [y for _, y in spots.values()])
        gap = (np.nan, np.nan)      # breaks the line between one sight line and the next
        points = [p for i, j, _, _ in readings if i in spots for p in (spots[i], LANDMARKS[j], gap)]
        self.sight_lines.set_data([x for x, _ in points], [y for _, y in points])
        # preview of the sensor being added
        for artist in (self.new_view, self.new_edge, self.new_spot):
            artist.set_visible(new_sensor is not None)
        if new_sensor is not None:
            outline, spot = view_outline(truth, new_sensor)
            self.new_view.set_xy(outline)
            self.new_edge.set_data(np.vstack([outline, outline[:1]]).T)
            self.new_spot.set_data([spot[0]], [spot[1]])

    def follow(self, truth):
        (left, right), (bottom, top) = ((truth[0] - 2.8, truth[0] + 2.8),
                                        (truth[1] - 1.8, truth[1] + 1.8))
        self.ax.set(xlim=(left, right), ylim=(bottom, top))
        points = []                 # 1 m grid
        for x in np.arange(np.ceil(left), right):
            points += [(x, bottom), (x, top), (np.nan, np.nan)]
        for y in np.arange(np.ceil(bottom), top):
            points += [(left, y), (right, y), (np.nan, np.nan)]
        self.grid.set_data(np.array(points).T)
        for label, (x, y) in zip(self.labels, LANDMARKS):
            label.set_visible(left < x < right and bottom < y < top)


def sensor_name(degrees):
    # name a sensor after the way it points, e.g. "left" or "45° right"
    names = {0: "front", 90: "left", -90: "right", 180: "rear", -180: "rear"}
    name = names.get(degrees, f"{abs(degrees):.0f}° {'left' if degrees > 0 else 'right'}")
    taken = {s.name for s in SENSORS}
    if name not in taken:
        return name
    return next(f"{name} {n}" for n in range(2, 100) if f"{name} {n}" not in taken)


def sensors_only_problem(readings, pose):
    # why the sensors alone can't localize the robot right now ("" if they can)
    if pose is not None:
        return ""
    if not readings:
        reason = "They see no landmarks."
    elif all(distance is None or angle is None for _, _, distance, angle in readings):
        reason = "They need one sensor to measure both distance and angle."
    else:
        reason = "They only see one landmark, so the robot's heading is unknown."
    return f"Sensors only can't localize the robot.\n{reason}"


def draw_results(ax, truth, poses, note, problem):
    # table of how far off each estimate is. The line samples on the left double as the legend
    def write(x, y, text, color=TEXT, **kwargs):
        ax.text(x, y, text, color=color, fontsize=9.5, va="center", **kwargs)

    def sample(y, name):
        ax.plot([0, 0.06], [y, y], color=COLORS[name], ls=STYLES[name], lw=WIDTHS.get(name, 2.5))

    write(0, 0.95, "Estimate", weight="bold")
    for x, text in ((0.68, "distance from true robot"), (1.0, "heading difference")):
        write(x, 0.95, text, MUTED, ha="right")
    sample(0.83, "true")
    write(0.09, 0.83, "true robot")
    y = 0.71
    for name, pose in poses.items():
        sample(y, name)
        write(0.09, y, name)
        if pose is None:
            write(1.0, y, "can't locate", MUTED, ha="right")
        else:
            position, turn = error(pose, truth)
            write(0.68, y, f"{position:.2f} m", ha="right")
            write(1.0, y, f"{np.degrees(turn):.1f}°", ha="right")
        y -= 0.12
    write(0, 0.29, problem, COLORS["sensors only"], linespacing=1.4)
    write(0, 0.07, note, MUTED, linespacing=1.4)


def make_slider(fig, spot, label, low, high, start, step, fmt):
    slider = Slider(fig.add_axes(spot), label, low, high, valinit=start, valstep=step,
                    valfmt=fmt, color=ACCENT, track_color=GRID, initcolor="none",
                    handle_style={"facecolor": TEXT, "edgecolor": ACCENT, "size": 11})
    slider.label.set(color=TEXT, fontsize=9.5)
    slider.valtext.set(color=MUTED, fontsize=9.5)
    return slider


def make_button(fig, spot, label):
    button = Button(fig.add_axes(spot), label, color=BUTTON, hovercolor=GRID, useblit=False)
    button.label.set(color=TEXT, fontsize=10)
    for spine in button.ax.spines.values():
        spine.set_visible(False)
    return button


def show_widget(widget, visible):
    # a hidden widget would still react to clicks, so switch it off too
    widget.ax.set_visible(visible)
    # (called on Widget because tick boxes use set_active(n) to mean "click box n")
    Widget.set_active(widget, visible)


def make_sensor_boxes(ax, ticked):
    # one tick box per sensor, plus one for the IMU
    ax.clear()
    ax.axis("off")
    return CheckButtons(ax, [s.name for s in SENSORS] + ["IMU (heading)"], ticked, useblit=False,
                        label_props={"color": [TEXT], "fontsize": [10]},
                        frame_props={"edgecolor": MUTED, "s": 60},
                        check_props={"facecolor": ACCENT, "s": 60})


def build_gui():
    fig = plt.figure("2D robot sim", figsize=(14, 8.5), facecolor=BACKGROUND)
    manager = fig.canvas.manager
    # W, A, S, D and the arrows drive the robot, so drop matplotlib's own shortcuts
    # (S would open the save window) and the toolbar (its pan/zoom fights with clicks)
    if getattr(manager, "key_press_handler_id", None) is not None:
        fig.canvas.mpl_disconnect(manager.key_press_handler_id)
    if getattr(manager, "toolbar", None) is not None and hasattr(manager.toolbar, "pack_forget"):
        manager.toolbar.pack_forget()

    fig.text(0.035, 0.952, "Where is the robot?", color=TEXT, fontsize=17, weight="bold",
             va="center")
    fig.text(0.035, 0.912,
             "Drive with W A S D or the arrow keys. Click the map to start somewhere else.",
             color=MUTED, fontsize=10.5, va="center")

    ax_map = fig.add_axes([0.035, 0.27, 0.56, 0.62])
    ax_zoom = fig.add_axes([0.63, 0.27, 0.34, 0.355])
    ax_info = fig.add_axes([0.63, 0.67, 0.34, 0.29])
    for ax in (ax_map, ax_zoom):
        ax.set_facecolor(PANEL)
        ax.set_aspect("equal")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=8, labelcolor=MUTED)
        for spine in ax.spines.values():
            spine.set_color(GRID)
    ax_map.set(xlim=(-10, 10), ylim=(-7, 7), xticks=range(-10, 11, 2), yticks=range(-6, 7, 2))
    ax_map.grid(color=GRID, lw=0.8)
    draw_landmarks(ax_map)
    ax_zoom.set(xticks=[], yticks=[])   # its grid moves with the robot, see Scene.follow()
    ax_zoom.set_title("Close-up (1 m squares). Shaded blue = KF's 95% position ellipse", color=MUTED, fontsize=9, loc="left")
    scenes = [Scene(ax_map), Scene(ax_zoom, close_up=True)]
    ax_info.set(xlim=(0, 1), ylim=(0, 1))
    ax_info.axis("off")

    # controls along the bottom, in three columns
    def column_title(x, text):
        return fig.text(x, 0.205, text, color=TEXT, fontsize=10.5, weight="bold")

    main_titles = [column_title(0.035, "Starting guess is off by"),
                   column_title(0.36, "Noise"), column_title(0.71, "Sensors on")]
    guess_dx = make_slider(fig, [0.10, 0.145, 0.19, 0.03], "x", -1.5, 1.5, 0, 0.05, "%.2f m")
    guess_dy = make_slider(fig, [0.10, 0.095, 0.19, 0.03], "y", -1.5, 1.5, 0, 0.05, "%.2f m")
    guess_dth = make_slider(fig, [0.10, 0.045, 0.19, 0.03], "heading", -45, 45, 0, 1, "%.0f°")

    start_range_noise = next((s.range_noise for s in SENSORS if s.range_noise is not None), 0.1)
    start_bearing_noise = next((s.bearing_noise for s in SENSORS if s.bearing_noise is not None),
                               np.radians(2))
    range_noise = make_slider(fig, [0.46, 0.155, 0.17, 0.03], "distance noise",
                              0.01, 1.0, start_range_noise, 0.01, "%.2f m")
    bearing_noise = make_slider(fig, [0.46, 0.115, 0.17, 0.03], "angle noise",
                                0.1, 20, np.degrees(start_bearing_noise), 0.1, "%.1f°")
    imu_noise = make_slider(fig, [0.46, 0.075, 0.17, 0.03], "IMU noise",
                            0.1, 30, np.degrees(IMU_NOISE), 0.1, "%.1f°")
    wheel_noise = make_slider(fig, [0.46, 0.035, 0.17, 0.03], "wheel noise",
                              0.0, 0.3, 0.05, 0.01, "%.2f")

    sensor_boxes = make_sensor_boxes(fig.add_axes([0.70, 0.025, 0.12, 0.17]),
                                     [True] * (len(SENSORS) + 1))
    restart_button = make_button(fig, [0.83, 0.125, 0.14, 0.05], "Restart")
    add_button = make_button(fig, [0.83, 0.055, 0.14, 0.05], "Add sensor")

    # the "add sensor" form takes the place of the controls while it's open
    form_titles = [column_title(0.035, "New sensor: where it sits"),
                   column_title(0.36, "Where it looks"), column_title(0.71, "What it measures")]
    new_x = make_slider(fig, [0.10, 0.145, 0.19, 0.03], "forward", -0.4, 0.4, 0, 0.05, "%.2f m")
    new_y = make_slider(fig, [0.10, 0.095, 0.19, 0.03], "left", -0.4, 0.4, 0, 0.05, "%.2f m")
    new_direction = make_slider(fig, [0.46, 0.145, 0.17, 0.03], "direction (+ is left)",
                                -180, 180, 90, 5, "%.0f°")
    new_fov = make_slider(fig, [0.46, 0.095, 0.17, 0.03], "view width", 10, 360, 90, 5, "%.0f°")
    new_range = make_slider(fig, [0.46, 0.045, 0.17, 0.03], "view distance",
                            1, 15, 6, 0.5, "%.1f m")
    new_kind = RadioButtons(fig.add_axes([0.70, 0.045, 0.12, 0.14]), list(SENSOR_KINDS),
                            useblit=False, label_props={"color": [TEXT], "fontsize": [10]},
                            radio_props={"edgecolor": MUTED, "facecolor": ACCENT, "s": 50})
    new_kind.ax.axis("off")
    confirm_button = make_button(fig, [0.83, 0.125, 0.14, 0.05], "Add to robot")
    cancel_button = make_button(fig, [0.83, 0.055, 0.14, 0.05], "Cancel")
    form = [new_x, new_y, new_direction, new_fov, new_range, new_kind, confirm_button,
            cancel_button]

    state = {"x": TRUE_POSE[0], "y": TRUE_POSE[1], "sim": None, "keys": set(),
             "last_time": time.perf_counter(), "pictures": {}, "table": [],
             "table_time": 0.0, "boxes": sensor_boxes, "adding": False}

    # --- drawing: the still parts are kept as a picture, so only the moving parts
    # have to be drawn each frame (redrawing everything is too slow for driving)

    def draw_moving_parts(ax):
        artists = state["table"] if ax is ax_info else next(s.artists for s in scenes if s.ax is ax)
        for artist in artists:
            ax.draw_artist(artist)

    def on_full_draw(_):
        for ax in (ax_map, ax_zoom, ax_info):
            state["pictures"][ax] = fig.canvas.copy_from_bbox(ax.bbox.padded(2))
        for ax in (ax_map, ax_zoom, ax_info):
            draw_moving_parts(ax)

    def update_table():
        sim = state["sim"]
        for artist in state["table"]:
            artist.remove()
        seen = len(sim.readings)
        note = (f"Drove {sim.distance:.1f} m.  {seen} landmark reading{'' if seen == 1 else 's'}.")
        problem = sensors_only_problem(sim.readings, sim.estimates["sensors only"])
        draw_results(ax_info, sim.truth, sim.estimates, note, problem)
        state["table"] = [*ax_info.lines, *ax_info.texts]
        for artist in state["table"]:
            artist.set_animated(True)       # leaves it out of the still picture

    def show(quick=False):
        # quick = only redraw what moved, on top of the saved picture
        for scene in scenes:
            scene.update(state["sim"], state["boxes"].get_status(),
                         new_sensor() if state["adding"] else None)
        changed = [ax_map, ax_zoom]
        # the table changes 5 times a second: easier to read, and faster
        now = time.perf_counter()
        if not quick or now - state["table_time"] > 0.2:
            state["table_time"] = now
            update_table()
            changed.append(ax_info)
        if not quick or not state["pictures"]:
            fig.canvas.draw_idle()
            return
        for ax in changed:
            fig.canvas.restore_region(state["pictures"][ax])
            draw_moving_parts(ax)
            fig.canvas.blit(ax.bbox.padded(2))    # 2 pixels extra, to cover the edges

    # --- driving

    def use_noise_sliders():
        # copy the noise sliders onto every sensor (both the simulation and the KF read these)
        for sensor in SENSORS:
            if sensor.range_noise is not None:
                sensor.range_noise = range_noise.val
            if sensor.bearing_noise is not None:
                sensor.bearing_noise = np.radians(bearing_noise.val)

    def restart(_=None):
        truth = np.array([state["x"], state["y"], TRUE_POSE[2]])
        truth[:2] = np.clip(truth[:2], -MAP_LIMIT, MAP_LIMIT)
        guess = truth + [guess_dx.val, guess_dy.val, np.radians(guess_dth.val)]
        guess[2] = wrap_angle(guess[2])
        state["sim"] = DriveSim(truth, guess)
        show()
        state["table_time"] = 0.0       # update the table again once there are readings

    def tick():
        if not plt.fignum_exists(fig.number):
            return False        # the window was just closed: stop the timer
        now = time.perf_counter()
        dt = min(now - state["last_time"], 0.1)     # no big jumps after a pause
        state["last_time"] = now
        held = {DRIVE_KEYS[key] for key in state["keys"]}
        forward = ("forward" in held) - ("back" in held)
        turn = ("left" in held) - ("right" in held)
        use_noise_sliders()
        *enabled, imu_on = state["boxes"].get_status()        # the IMU is the last box
        state["sim"].step(forward * DRIVE_SPEED, turn * TURN_SPEED, dt, wheel_noise.val, enabled,
                          np.radians(imu_noise.val) if imu_on else None)
        show(quick=True)

    timer = fig.canvas.new_timer(interval=5)
    timer.add_callback(tick)

    # --- adding a sensor

    def new_sensor():
        # the sensor described by the form
        distance, angle = SENSOR_KINDS[new_kind.value_selected]
        return Sensor(sensor_name(new_direction.val), x=new_x.val, y=new_y.val,
                      theta=np.radians(new_direction.val),
                      range_noise=range_noise.val if distance else None,
                      bearing_noise=np.radians(bearing_noise.val) if angle else None,
                      max_range=new_range.val, fov=np.radians(new_fov.val))

    def show_form(adding):
        state["adding"] = adding
        controls = [guess_dx, guess_dy, guess_dth, range_noise, bearing_noise, imu_noise,
                    wheel_noise, state["boxes"], restart_button, add_button]
        for widget in controls:
            show_widget(widget, not adding)
        for widget in form:
            show_widget(widget, adding)
        for title in main_titles:
            title.set_visible(not adding)
        for title in form_titles:
            title.set_visible(adding)
        if len(SENSORS) >= MAX_SENSORS:
            add_button.set_active(False)
            add_button.label.set(text="No room for more", color=MUTED)
        fig.canvas.draw_idle()

    def add_sensor(_):
        *enabled, imu_on = state["boxes"].get_status()
        SENSORS.append(new_sensor())
        state["boxes"].disconnect_events()      # the old boxes, about to be replaced
        state["boxes"] = make_sensor_boxes(state["boxes"].ax, [*enabled, True, imu_on])
        show_form(False)

    # --- what the controls do

    def on_click(event):
        # left-click on the map moves the robot there
        if event.inaxes is ax_map and event.button == 1:
            state["x"], state["y"] = event.xdata, event.ydata
            restart()

    def drive_key(event):
        key = (event.key or "").lower().split("+")[-1]      # "shift+up" -> "up"
        return key if key in DRIVE_KEYS else None

    def on_key_press(event):
        if drive_key(event):
            state["keys"].add(drive_key(event))

    def on_key_release(event):
        state["keys"].discard(drive_key(event))

    for slider in (guess_dx, guess_dy, guess_dth):
        slider.on_changed(restart)      # the guess only matters at the start
    restart_button.on_clicked(restart)
    add_button.on_clicked(lambda _: show_form(True))
    cancel_button.on_clicked(lambda _: show_form(False))
    confirm_button.on_clicked(add_sensor)
    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key_press)
    fig.canvas.mpl_connect("key_release_event", on_key_release)
    fig.canvas.mpl_connect("draw_event", on_full_draw)
    fig.canvas.mpl_connect("close_event", lambda _: timer.stop())
    if hasattr(fig.canvas, "get_tk_widget"):
        # switching to another window hides the key release, so let go of every key
        fig.canvas.get_tk_widget().bind("<FocusOut>", lambda _: state["keys"].clear(), add="+")

    show_form(False)
    restart()
    timer.start()
    # the widgets must stay referenced, or matplotlib stops responding to them
    widgets = {"guess_dx": guess_dx, "guess_dy": guess_dy, "guess_dth": guess_dth,
               "range_noise": range_noise, "bearing_noise": bearing_noise,
               "imu_noise": imu_noise, "wheel_noise": wheel_noise,
               "restart": restart_button, "add": add_button, "form": form, "timer": timer,
               "state": state}
    return fig, widgets


if __name__ == "__main__":
    fig, widgets = build_gui()
    plt.show()
