"""Local navigation: going round obstacles that are not on the map, by wall following.

A state machine driven by the five front proximity sensors (timer0() below):

    0  path following     the wheel speeds are those of the path follower
    1  initial rotation   turn on the spot until the front is clear
    2  wall following     follow the obstacle; a second, smaller state machine
                          (wall_recovery) handles the corners

The code comes from the lab notebook, where it ran on the Thymio itself (tdmclient
"%%run_python"). Here the same code runs on the computer: step() calls timer0() once per
control step of the main loop. Comments that start with ADDED, CHANGED or FIX mark what
differs from the notebook version. What was never used there (some variables, state 3,
avoidance_active, rejoin_requested) has been removed.

The notebook had two more states, both removed:
    3  "wait for the path": the route is not replanned, so the robot would go from 2 back
       to 0 within the same control step.
    4  "blocked": when the wall is not found again, the robot now gives control back to the
       path following.

Lengths are in the unit of the path they are given (millimetres in this project).
"""

import math

from . import config

# ==========================================================================================
# ADDED: what the Thymio runtime provided in the notebook, so that the code below runs
# unchanged on the computer.
# ==========================================================================================
prox_horizontal = [0, 0, 0, 0, 0, 0, 0]  # proximity readings (5 front, 2 rear); written by step()
motor_left_target = 0                    # wheel speed targets in Thymio units;
motor_right_target = 0                   # written by timer0(), read by step()
_event_data = {}                         # events emitted by timer0() and not handled yet

get_robot_pose = None  # set by step(): returns the latest (x, y, theta) of the robot, or None
optimal_path = []      # set by step(): the piece of route the robot is driving on

# State of the exit rule (these variables were never initialised in the notebook)
exit_confirmations = 0  # control steps in a row for which the exit conditions held
hit_progress = 0.0      # progress along avoidance_path at the point where the obstacle was met
avoidance_path = []     # the piece of route, frozen when the avoidance starts
since_rejoin_s = 1e9    # seconds since the robot last rejoined the route (huge at the start)


def onevent(function):  # on the robot, this decorator registers timer0() as the timer handler
    return function


def emit(event_name):  # queue an event; _handle_events() hands it to on_event_data()
    _event_data.setdefault(event_name, []).append([])


def get_event_data(event_name):  # the events of this name that are waiting
    return _event_data.get(event_name, [])


def clear_event_data(event_name):  # they have all been handled
    _event_data[event_name] = []


# ==========================================================================================
# Closest point on a path
# ==========================================================================================
# For each segment AB of the path, the robot P is projected onto the segment (clamped to it).
# The closest of these projections is kept. Returns:
#     distance       from the robot to that closest point
#     progress       length of the path from its start to that point
#     point          the closest point (x, y)
#     segment_index  index i of the segment [path[i], path[i + 1]] that holds it,
#                    or -1 when the path has no usable segment
def closest_point_on_path(robot_x, robot_y, path):

    min_distance = float("inf")  # smallest distance between the robot and the path so far
    best_progress = 0.0          # progress of the closest point: length of the path from its
                                 # start to that point (the distance AQ of the report)
    best_point = None            # the closest point of the path
    best_segment_index = -1      # index of the segment that holds it

    cumulative_length = 0.0      # length of the segments before the present one

    for i in range(len(path) - 1):

        ax, ay = path[i]
        bx, by = path[i + 1]

        dx = bx - ax
        dy = by - ay

        segment_length = math.hypot(dx, dy)  # |AB|

        if segment_length == 0:  # two identical waypoints: nothing to project onto
            continue

        # Projection of the robot onto the segment: t = 0 at A, t = 1 at B
        t = ((robot_x - ax) * dx + (robot_y - ay) * dy) / (segment_length ** 2)  # FIX: bracket
        t = max(0.0, min(1.0, t))  # clamp: Q stays on the segment

        # Closest point Q of the segment
        qx = ax + t * dx
        qy = ay + t * dy
        distance = math.hypot(robot_x - qx,robot_y - qy)

        if distance < min_distance:
            min_distance = distance
            # progress = length of the segments before this one + t * |AB|
            best_progress = cumulative_length + t * segment_length
            best_point = (qx, qy)
            best_segment_index = i

        cumulative_length += segment_length

    return min_distance, best_progress, best_point, best_segment_index


# ==========================================================================================
# Start of an avoidance
# ==========================================================================================
# Freezes the piece of route that the robot was following and remembers how far along it the
# obstacle was met. Returns False when that piece has no usable segment: the avoidance can
# go on, but the exit rule will never fire (check_avoidance_exit() finds no segment).
def start_avoidance(x, y, optimal_path):

    global hit_progress, avoidance_path
    global exit_confirmations

    # Save a copy of the piece of route
    avoidance_path = list(optimal_path)

    # Where the robot is on that piece when it meets the obstacle (the piece starts at the
    # robot, so the distance and the progress are both about 0)
    distance, progress, point, segment_index = closest_point_on_path(x, y, avoidance_path)

    if segment_index == -1:  # no usable segment
        return False

    # Progress at the meeting point. The exit rule asks for more progress than this one, so
    # that the avoidance cannot end right where it started.
    hit_progress = progress

    # Start counting the exit confirmations from zero
    exit_confirmations = 0

    return True


# ==========================================================================================
# Events
# ==========================================================================================
# Handler of the events emitted by timer0(). On the Thymio, the runtime calls it every time
# emit() is called; here _handle_events() does it.
def on_event_data(node, event_name):
    global exit_confirmations
    events = get_event_data(event_name)

    for event in events:

        # An obstacle has been met: save the piece of route and the meeting point
        if event_name == "avoidance_started":
            # Latest (filtered) pose of the robot, set by step()
            pose = get_robot_pose()

            if pose is not None:
                x, y, theta = pose
                start_avoidance(x, y, optimal_path)
            else:
                # No pose: the exit rule could not work, so stop the program. (step() always
                # gets a pose, so this is only a safeguard.)
                print("No valid pose at avoidance start")
                exit(0)

        # The avoidance is over (exit rule, or no wall found again)
        elif event_name == "avoidance_finished":
            exit_confirmations = 0
            print("Avoidance finished, path following resumed")

    clear_event_data(event_name)


# ==========================================================================================
# ADDED: the two functions that the notebook state machine refers to in its comments but
# that were not written there: check_avoidance_exit() and resume_path() (state 2 -> 0).
# ==========================================================================================

def check_avoidance_exit(x, y):
    """True once the obstacle is behind the robot (the leaving rule of the Bug2 algorithm).

    The robot has to be back on the piece of route it was following when it met the obstacle
    (closer than REJOIN_DISTANCE_MM), and further along it than the meeting point (by more
    than REJOIN_MIN_PROGRESS_MM), for REJOIN_CONFIRMATIONS control steps in a row.
    """
    global exit_confirmations

    distance, progress, point, segment_index = closest_point_on_path(x, y, avoidance_path)

    # Both conditions hold: one more confirmation. Otherwise start again from zero.
    if (segment_index != -1 and distance < config.REJOIN_DISTANCE_MM
            and progress > hit_progress + config.REJOIN_MIN_PROGRESS_MM):
        exit_confirmations += 1
    else:
        exit_confirmations = 0

    return exit_confirmations >= config.REJOIN_CONFIRMATIONS


def resume_path():
    """The robot is back on the route: state 2 -> 0, the path follower drives again."""
    global state
    if state == 2:
        state = 0
        emit("avoidance_finished")  # on_event_data() resets the exit counter


# ==========================================================================================
# The state machine, timer0(): the notebook code, with the changes marked ADDED / CHANGED.
# ==========================================================================================


# ------------------------------------------------------------------------------------------
# Thresholds, speeds and variables
# ------------------------------------------------------------------------------------------

# Sensor thresholds, in sensor units: 0 when nothing is seen, the reading grows as the
# obstacle gets closer (about 4500 and more when it touches the robot).
obstThrL = 2300      # low threshold: the front is clear (state 1 -> 2), the wall is lost
                     # (phase 0 -> 1)
obstThrH = 2800      # high threshold: an obstacle is detected (state 0 -> 1). In state 2, also:
                     # a front obstacle, the wall is too close (steer away), the wall is found
                     # again

turn_speed = 70      # rotations on the spot of the initial rotation, of the front-obstacle
                     # turn and of phase 5 (Thymio units)

state = 0            # 0 = path following, 1 = initial rotation, 2 = wall following

direction = 0        # side of the initial rotation:
                     # -1 = turn right and follow the left wall
                     # +1 = turn left and follow the right wall
obst = [0, 0, 0, 0, 0]  # the five front readings, copied at every call


# Wheel speeds asked by the path follower, used as they are in state 0
following_left_speed = 0   # CHANGED: was a comment; written by step() at every control step
following_right_speed = 0  # CHANGED: was a comment; written by step() at every control step

# Wall-following parameters (Thymio units)
wall_speed = 100       # speed along the wall
wall_correction = 20   # added to one wheel and removed from the other, to steer away from the wall


# Corner recovery: the second state machine, inside state 2 (variable wall_recovery)
#     0  following the wall (normal case)
#     1  go straight on for half a robot length, so that the side of the robot does not swing
#        into the corner when it turns
#     2  turn about 45 degrees towards the wall
#     3  go straight on for another half length
#     4  rotate until the wall is seen again (gives up after search_limit calls)
#     5  ADDED: much too close to the wall: turn away on the spot, then go to phase 1
wall_recovery = 0
wall_counter = 0  # calls of timer0() spent in the present phase

# Durations of the corner manoeuvres, in calls of timer0(). These are the starting values of
# the notebook. step() recomputes all four at every control step from the measured loop
# period, so that the manoeuvres keep their length whatever the rate of the loop.
half_length_cycles = 30  # phases 1 and 3: half a robot length
turn_45_cycles = 20      # phase 2: a turn of 45 degrees
search_limit = 150       # phase 4: longest duration of the search rotation
turn_away_cycles = 20    # ADDED: phase 5: the turn away from the wall
obstThrClose = 4900      # ADDED: wall sensor above this: much too close (phase 0 -> 5)

clear_corner_speed = 100  # straight advances of the corner recovery (phases 1 and 3)
corner_turn_speed = 100   # rotations of the corner recovery (phases 2 and 4)


# ------------------------------------------------------------------------------------------
# timer0(): one call = one step of the state machine
# ------------------------------------------------------------------------------------------
@onevent
def timer0():
    global prox_horizontal, motor_left_target, motor_right_target, state, direction, obst, wall_recovery, wall_counter

    # Read the sensors
    for i in range(5):
        obst[i] = prox_horizontal[i]

    # Strongest reading on each side: it chooses the side of the initial rotation
    left = obst[0]
    if obst[1] > left:
        left = obst[1]

    right = obst[3]
    if obst[4] > right:
        right = obst[4]

    # Strongest reading in front of the robot (sensors 1, 2 and 3; "avant" = front)
    avant_max = obst[2]
    if obst[1] > avant_max:
        avant_max = obst[1]
    if obst[3] > avant_max:
        avant_max = obst[3]

    # Strongest reading among the five sensors
    obst_max = avant_max
    if obst[0] > obst_max:
        obst_max = obst[0]
    if obst[4] > obst_max:
        obst_max = obst[4]

    # ---- Transitions between the states ----

    if state == 0:  # following the path
        if obst_max > obstThrH:
            state = 1  # obstacle detected: the avoidance starts
            # Direction of the initial rotation: away from the side that reads stronger
            direction = -1  # obstacle on the left (or equal): turn right, follow the left wall

            if right > left:
                direction = 1  # obstacle on the right: turn left, follow the right wall
            # Corner recovery starts from phase 0
            wall_recovery = 0
            wall_counter = 0
            emit("avoidance_started")  # on_event_data() saves the piece of route and the hit point

    elif state == 1:
        # The front is clear: switch to wall following
        if avant_max < obstThrL:
            state = 2

    # State 2 is left in two ways: by step(), through resume_path(), when the robot is back on
    # its route; or below, in phase 4, when the search does not find the wall again.

    # ---- Motor targets of the present state ----

    if state == 0:
        # Path following: the speeds of the path follower
        motor_left_target = following_left_speed
        motor_right_target = following_right_speed

    elif state == 1:
        # Initial rotation on the spot
        motor_left_target = -direction * turn_speed
        motor_right_target = direction * turn_speed

    elif state == 2:
        # Wall following. The followed wall is on the side opposite to the initial rotation.
        # wall_side is +1 for a wall on the left (sensor 0) and -1 for a wall on the right
        # (sensor 4), so that the same code serves both sides.
        if direction == -1:
            wall_sensor = obst[0]
            wall_side = 1
        else:
            wall_sensor = obst[4]
            wall_side = -1

        # Does an obstacle in front require a turn? Only the phases in which the robot drives
        # (0, 1 and 3) are interrupted; the rotations (2, 4 and 5) are not.
        front_obstacle = 0

        if avant_max > obstThrH:

            if wall_recovery == 0:
                front_obstacle = 1

            elif wall_recovery == 1:
                front_obstacle = 1

            elif wall_recovery == 3:
                front_obstacle = 1

        # Front obstacle: it has priority over the forward movements. Back to phase 0, and
        # turn on the spot in the direction of the initial rotation.
        if front_obstacle == 1:
            wall_recovery = 0
            wall_counter = 0

            motor_left_target = -direction * turn_speed
            motor_right_target = direction * turn_speed

        # ---- Phase 0: following the wall ----
        elif wall_recovery == 0:

            # ADDED: much too close. The correction below steers away while driving, but the
            # sensors do not see what is beside the body, so first turn away on the spot.
            if wall_sensor > obstThrClose:
                wall_recovery = 5
                wall_counter = 0

                motor_left_target = -direction * turn_speed
                motor_right_target = direction * turn_speed

            elif wall_sensor > obstThrH:
                # Too close to the wall: steer slightly away from it (fixed correction)
                motor_left_target = wall_speed + wall_side * wall_correction
                motor_right_target = wall_speed - wall_side * wall_correction

            elif wall_sensor < obstThrL:
                # The robot was following a wall and does not see it any more (corner of the
                # obstacle): start the corner recovery with its first advance.
                wall_recovery = 1
                wall_counter = 0

                motor_left_target = clear_corner_speed
                motor_right_target = clear_corner_speed

            else:
                # The wall is at the right distance: straight on
                motor_left_target = wall_speed
                motor_right_target = wall_speed

        # ---- Phase 1: straight on for half a robot length ----
        elif wall_recovery == 1:
            wall_counter += 1

            motor_left_target = clear_corner_speed
            motor_right_target = clear_corner_speed
            # half_length_cycles is the number of calls that cover half a robot length, whatever
            # the speed and the rate at which timer0() is called (see step()).
            if wall_counter >= half_length_cycles:
                wall_recovery = 2  # next: the turn of 45 degrees
                wall_counter = 0   # restart the counter

        # ---- Phase 2: turn about 45 degrees towards the wall ----
        elif wall_recovery == 2:
            wall_counter += 1

            motor_left_target = -wall_side * corner_turn_speed
            motor_right_target = wall_side * corner_turn_speed

            # turn_45_cycles is the number of calls that make a turn of 45 degrees, whatever
            # the rotation speed and the rate at which timer0() is called (see step()).
            if wall_counter >= turn_45_cycles:
                wall_recovery = 3  # next: the second advance of half a length
                wall_counter = 0

            # ADDED: the wall is seen again before the 45 degrees are done: stop turning
            # towards it, otherwise the front of the robot swings into it.
            if wall_sensor > obstThrH:
                wall_recovery = 0
                wall_counter = 0

        # ---- Phase 3: straight on for another half length ----
        elif wall_recovery == 3:
            wall_counter += 1

            motor_left_target = clear_corner_speed
            motor_right_target = clear_corner_speed

            if wall_counter >= half_length_cycles:
                wall_recovery = 4  # last resort: rotate until the wall is found again
                wall_counter = 0

        # ---- Phase 4: rotate until the wall is found again ----
        elif wall_recovery == 4:
            wall_counter += 1

            # Idea: a higher threshold might suit the sharp corners better.
            if wall_sensor > obstThrH:
                # Wall found again: back to following it (the wheels stop for this call)
                wall_recovery = 0
                wall_counter = 0

                motor_left_target = 0
                motor_right_target = 0

            elif wall_counter >= search_limit:
                # CHANGED: this was the "blocked" state (4). Nothing was found after the
                # longest search rotation: stop following a wall, the path follower takes over.
                state = 0
                wall_recovery = 0
                wall_counter = 0
                motor_left_target = 0
                motor_right_target = 0

                emit("avoidance_finished")

            else:
                # Keep rotating towards the wall
                motor_left_target = -wall_side * corner_turn_speed
                motor_right_target = wall_side * corner_turn_speed

        # ---- ADDED phase 5: much too close to the wall ----
        # Turn away on the spot for turn_away_cycles calls, then go on with phase 1 (advance).
        elif wall_recovery == 5:
            wall_counter += 1

            motor_left_target = -direction * turn_speed
            motor_right_target = direction * turn_speed

            if wall_counter >= turn_away_cycles:
                wall_recovery = 1
                wall_counter = 0


# ==========================================================================================
# ADDED: the entry point for main.py
# ==========================================================================================

def step(prox, pose, path, index, follow_speeds, dt, targets=(), mapped=()):
    """One control step. Returns (left, right, index): the wheel speeds and the waypoint index.

    prox           the proximity sensors, the five front ones first (Thymio prox.horizontal)
    pose           the filtered pose of the robot (x_mm, y_mm, theta)
    path, index    the route and the waypoint the robot is heading to
    follow_speeds  (left, right) wheel speeds of the path follower, used in state 0
    dt             seconds since the previous call
    targets        [(x_mm, y_mm, radius_mm), ...] the objects the robot has to drive into
                   (asteroids, Earth): the sensors that look at them are always masked
    mapped         the same for the obstacles of the map (optional): masked in state 0 only,
                   because the route already keeps clear of them. main.py does not pass them
                   at the moment, so they are not masked.
    """
    global prox_horizontal, following_left_speed, following_right_speed
    global get_robot_pose, optimal_path, state
    global half_length_cycles, turn_45_cycles, search_limit, turn_away_cycles, since_rejoin_s

    # Mask the sensors that look at a known object: the targets always, the mapped obstacles
    # only in state 0. The route keeps clear of the mapped obstacles, so they are ignored
    # while the robot is on the route; off the route, going round something, they count again.
    known = list(targets) + (list(mapped) if state == 0 else [])
    prox_horizontal = _without_known(prox, pose, known)
    since_rejoin_s += dt
    # Just after the robot has rejoined the route, the two outer sensors still see the
    # obstacle that was passed: ignore them for REJOIN_SIDE_QUIET_S, otherwise the avoidance
    # would start again.
    if state == 0 and since_rejoin_s < config.REJOIN_SIDE_QUIET_S:
        prox_horizontal[0] = prox_horizontal[4] = 0
    following_left_speed, following_right_speed = follow_speeds  # used by timer0() in state 0
    get_robot_pose = lambda: pose  # noqa: E731  (the pose that on_event_data() reads)
    if state == 0:
        # The piece of route that decides when the obstacle is passed. It is refreshed at every
        # step in state 0 and frozen when the avoidance starts. It goes from the robot to the
        # waypoint, and on to the next one when this waypoint could be hidden by the obstacle
        # (not when it is a target).
        optimal_path = [(pose[0], pose[1]), tuple(path[index])]
        if index < len(path) - 1 and not _is_target(path[index], targets):
            optimal_path.append(tuple(path[index + 1]))

    # The corner manoeuvres are counted in calls of timer0(). Turn their distances and angles
    # into numbers of calls, for the present loop period.
    period = max(dt, 1e-3)
    forward_mm_s = clear_corner_speed / config.THYMIO_UNITS_PER_MM_S  # speed of the advances, mm/s
    # Speed of the rotations, rad/s: the wheels turn in opposite directions, 2 v / wheelbase
    turn_rad_s = 2 * corner_turn_speed / config.THYMIO_UNITS_PER_MM_S / config.WHEELBASE_MM
    # Phases 1 and 3: half a robot length
    half_length_cycles = max(1, round(config.CORNER_FORWARD_MM / forward_mm_s / period))
    # Phase 2: a turn of 45 degrees
    turn_45_cycles = max(1, round(math.radians(45) / turn_rad_s / period))
    # Phase 4: the search gives up after 9.5 turns of 45 degrees, i.e. 427 degrees in theory
    # (about 360 degrees measured on the robot, which turns less than the model says)
    search_limit = round(9.5 * turn_45_cycles)
    # Phase 5: a turn of TOO_CLOSE_TURN_RAD at turn_speed
    away_rad_s = 2 * turn_speed / config.THYMIO_UNITS_PER_MM_S / config.WHEELBASE_MM
    turn_away_cycles = max(1, round(config.TOO_CLOSE_TURN_RAD / away_rad_s / period))

    timer0()
    _handle_events()  # "avoidance_started": on_event_data() saves the piece of route

    if state == 2 and check_avoidance_exit(pose[0], pose[1]):
        # Which segment of the saved piece the robot is back on: on the second one, the
        # waypoint between the two is behind it, so the index moves on.
        segment_index = closest_point_on_path(pose[0], pose[1], avoidance_path)[3]
        index = min(index + segment_index, len(path) - 1)
        resume_path()  # state 2 -> 0; nothing to plan again, the route has not changed
        since_rejoin_s = 0.0
        # Handle the event now and not at the next step: there, it would come after the start
        # of a new avoidance and reset the exit counter of that one, and the robot could circle
        # for ever.
        _handle_events()

    return motor_left_target, motor_right_target, index


# Run the handlers of the events emitted since the last call (what the Thymio runtime does)
def _handle_events():
    for event_name in list(_event_data):
        if _event_data[event_name]:
            on_event_data(None, event_name)


def reset():
    """Back to path following, as when the program starts."""
    global state, direction, wall_recovery, wall_counter
    global exit_confirmations, since_rejoin_s
    since_rejoin_s = 1e9  # long ago: the outer sensors are not muted at the start
    state, direction, wall_recovery, wall_counter = 0, 0, 0, 0
    exit_confirmations = 0
    _event_data.clear()


# True when the point (a waypoint) lies within tolerance_mm of the centre of a target
def _is_target(point, targets, tolerance_mm=30.0):
    return any(math.hypot(point[0] - x, point[1] - y) < tolerance_mm for x, y, _ in targets)


def _without_known(prox, pose, discs):
    """The readings, with 0 for every front sensor that looks at one of the given discs.

    The discs are the targets (the robot has to drive into them) and, in state 0, the mapped
    obstacles (the route already keeps clear of them): what a sensor sees of them needs no
    avoidance. A sensor looks at a disc when its ray meets the disc within the sensor range
    (config.PROX_RANGE_MM).
    """
    readings = list(prox)
    x, y, theta = pose
    for i, (sx, sy, angle) in enumerate(config.PROX_SENSORS):
        # Position of the sensor in the world frame (sx forward and sy to the left of the robot)
        px = x + sx * math.cos(theta) - sy * math.sin(theta)
        py = y + sx * math.sin(theta) + sy * math.cos(theta)
        # Direction in which the sensor looks
        dx, dy = math.cos(theta + math.radians(angle)), math.sin(theta + math.radians(angle))
        for tx, ty, radius in discs:
            # The disc is made larger by a margin: error of the pose and of the radius, width
            # of the infrared beam
            radius += config.TARGET_SEEN_MARGIN_MM
            # Distance along the ray to the point closest to the centre, and squared distance
            # between the centre and the ray
            along = (tx - px) * dx + (ty - py) * dy
            across_sq = (tx - px) ** 2 + (ty - py) ** 2 - along ** 2
            # The ray crosses the disc, the disc is not behind the sensor, and its near edge
            # is within range
            if (across_sq < radius ** 2
                    and 0 < along + math.sqrt(radius ** 2 - across_sq)
                    and along - math.sqrt(radius ** 2 - across_sq) < config.PROX_RANGE_MM):
                readings[i] = 0
    return readings