"""Local navigation: wall following around obstacles that are not on the map.
 
A state machine driven by the five front proximity sensors (timer0 below):
0 follow the path, 1 turn away, 2 follow the wall.
(The notebook had two more states. State 3, "wait for the path", is not used any more: the
route is not replanned, so the robot went from 2 back to 0 within the same control step.
State 4, "blocked", is not used any more either: when the wall is not found again, the
robot gives control back to the path following.)
 
It was written to run on the Thymio (tdmclient "%%run_python" in a notebook). Here the same
code runs on the computer: step() calls timer0 once per control step. The lines marked
ADDED, CHANGED or FIX are the main differences from the notebook version; what was never
used (variables, state 3, avoidance_active, rejoin_requested) has been removed.
 
Lengths are in the unit of the path they are given (millimetres in this project).
"""
 
import math
 
from . import config
 
#===========================================================================================
# ADDED: what the notebook and the robot provided, so that the code below runs unchanged.
#===========================================================================================
prox_horizontal = [0, 0, 0, 0, 0, 0, 0]  # the robot's sensors, written by step()
motor_left_target = 0                    # the robot's motors, read by step()
motor_right_target = 0
_event_data = {}                         # events emitted by timer0 and not handled yet
 
get_robot_pose = None  # set by step(): function returning the latest (x, y, theta) or None
optimal_path = []      # set by step(): the piece of route the robot is driving on
 
# State of the avoidance on the computer side (was never initialised in the notebook).
exit_confirmations = 0
hit_progress = 0.0
avoidance_path = []
since_rejoin_s = 1e9  # seconds since the robot last came back to the route
 
 
def onevent(function):
    return function
 
 
def emit(event_name):
    _event_data.setdefault(event_name, []).append([])
 
 
def get_event_data(event_name):
    return _event_data.get(event_name, [])
 
 
def clear_event_data(event_name):
    _event_data[event_name] = []
 
 
#===========================================================================================
#===========================================================================================
#CLOSEST POINT ON PATH
#===========================================================================================
#===========================================================================================
#===========================================================================================
 
def closest_point_on_path(robot_x, robot_y, path):
    
    #initialisation des variables
    min_distance = float("inf") #smallest distance found between the robot and its path
    best_progress = 0.0 #représente la position du point le plus proche le long du chemin optimal, mesurée depuis le début de ce chemin = AQ ; à renommer en "distance_along_path". 
                        #C'est la distance cumulée le long du chemin optimal
    
    
    best_point = None #Stores the point that is the nearest to the optimal trajectory
    best_segment_index = -1 #indice i du waypoint de départ du segment le plus proche
 
    cumulative_length = 0.0 #Cumulated length on the optimal path
 
    for i in range(len(path) - 1):
 
        ax, ay = path[i]
        bx, by = path[i + 1]
 
        dx = bx - ax
        dy = by - ay
 
        segment_length = math.hypot(dx, dy) #computes sqrt(dx²+dy²) / Distance of AB
 
        if segment_length == 0:
            continue
 
        # Projection onto the segment
        t = ((robot_x - ax) * dx + (robot_y - ay) * dy) / (segment_length ** 2)  # FIX: bracket
        t = max(0.0, min(1.0, t)) #computation of t 
 
        # Closest point
        qx = ax + t * dx
        qy = ay + t * dy
        distance = math.hypot(robot_x - qx,robot_y - qy)
 
        if distance < min_distance:
            min_distance = distance
            best_progress = cumulative_length + t * segment_length #Calcule le meileur progrès de chemin effectué pour le moment
            best_point = (qx, qy)
            best_segment_index = i
 
        cumulative_length += segment_length
 
    return min_distance, best_progress, best_point, best_segment_index
 
 
 
#===========================================================================================
#===========================================================================================
#===========================================================================================
#STARTING AVOIDANCE
#===========================================================================================
#===========================================================================================
#===========================================================================================
 
 
def start_avoidance(x, y, optimal_path):
 
    global hit_progress, avoidance_path
    global exit_confirmations
 
    # Save (copy) the current optimal path
    avoidance_path = list(optimal_path)
 
    # Find where the robot encountered the obstacle
    distance, progress, point, segment_index = closest_point_on_path(x, y, avoidance_path)
    #distance: distance entre la position du robot et le point le plus proche sur le chemin optimal
    #progress: distance parcourue le long du chemin optimal, depuis son départ jusqu'au point du chemin le plus proche du robot
    #point: coordonnées du point du chemin optimal le plus proche du robot
    #segment: indice du segment sur lequel se trouve ce point
 
    if segment_index == -1: #aucun segment utilisable n'a été trouvé
        return False #et la fonction s'arrête immédiatement
        #le robot peut continuer son évitement, mais dans l'état il ne pourra pas déterminer correctement le retour au chemin avec les infos qu'il possède actuellement
        #(check_avoidance_exit() ne trouve alors aucun segment et ne confirme jamais la sortie)
 
    # Remember progression at obstacle encounter
    hit_progress = progress #crucial: permet de voir le delta de progression entre les deux parties de l'obstacle
 
    # Initialize avoidance state
    exit_confirmations = 0 #reset exit confirmation
 
    return True
 
 
#===========================================================================================
#===========================================================================================
#==================ON_EVENT_DATA==============================================================
#===========================================================================================
#===========================================================================================
 
def on_event_data(node, event_name): #this function is called every single time an "emit()" function is called.
                                     #in this case, function with arguments are passed automatically. 
    global exit_confirmations
    #exit confirmations: C'est le compteur utilisé par check_avoidance_exit()
    events = get_event_data(event_name) #qd on emit("a") avec thymio, event_name = "a" 
   
    for event in events:
        # Obstacle encountered
        # We find the robot's current position, assign it to the variable pose if it is not null
        if event_name == "avoidance_started":
            # Latest pose from the localisation module
            pose = get_robot_pose() #with camera
 
            if pose is not None:
                x, y, theta = pose
                start_avoidance(x, y, optimal_path)
            else:
                # No reliable starting pose:
                # exit the program
                print("No valid pose at avoidance start")
                exit(0)
 
        # Thymio has stopped wall following
        elif event_name == "avoidance_finished":
            exit_confirmations = 0
            print("Avoidance finished, path following resumed")
 
    clear_event_data(event_name)
 
 
#===========================================================================================
# ADDED: the two functions the comments of the state machine refer to but that were not
# written yet: check_avoidance_exit() and resume_path() (state 2 -> 0).
#===========================================================================================
 
def check_avoidance_exit(x, y):
    """True once the obstacle is behind the robot.
 
    The robot is back on the path it was on when it met the obstacle, further along it than
    the meeting point (the leaving rule of the Bug2 algorithm), for several steps in a row.
    """
    global exit_confirmations
 
    distance, progress, point, segment_index = closest_point_on_path(x, y, avoidance_path)
 
    if (segment_index != -1 and distance < config.REJOIN_DISTANCE_MM
            and progress > hit_progress + config.REJOIN_MIN_PROGRESS_MM):
        exit_confirmations += 1
    else:
        exit_confirmations = 0
 
    return exit_confirmations >= config.REJOIN_CONFIRMATIONS
 
 
def resume_path():
    """The robot is back on the route: state 2 -> 0, back to path following."""
    global state
    if state == 2:
        state = 0
        emit("avoidance_finished")
 
 
#===========================================================================================
# The state machine. Unchanged, except the two "following" speeds that were comments.
#===========================================================================================
 
 
#===========================================================================================
#===========================================================================================
#==================TIMER0==============================================================
#===========================================================================================
#===========================================================================================
 
 
obstThrL = 3300      # low obstacle threshold to switch state 1->0
obstThrH = 3700      # high obstacle threshold to switch state 0->1
 
turn_speed = 70
 
state = 0          # 0 = following path, 1 = initial rotation, 2 wall following
 
direction = 0           # -1 = right, follow left wall, +1 = left, vice-versa
obst = [0, 0, 0, 0, 0]
 
 
#VARIABLES TO BE PROVIDED BY OTHERS:
#camera_state = 0 ; #allows to know if camera is hidden
following_left_speed = 0   # CHANGED: was a comment; written by step() at every control step
following_right_speed = 0  # CHANGED: was a comment; written by step() at every control step
 
#wall-following parameters
wall_speed = 100
wall_correction = 20
 
 
# CORNER RECOVERY PARAMETERS
# 0 = normal wall following
# 1 = move forward half a robot length
# 2 = rotate approximately 45 degrees
# 3 = move forward another half length
# 4 = rotate until the wall is detected again
 
wall_recovery = 0
wall_counter = 0
 
# Values to calibrate experimentally
# ADDED NOTE: step() recomputes these three at every control step from the real loop
# period, so that they stay half a robot length and 45 degrees whatever the loop rate.
half_length_cycles = 30
turn_45_cycles = 20
search_limit = 150
turn_away_cycles = 20  # ADDED: length of the new phase 5, also recomputed by step()
obstThrClose = 4900
 
clear_corner_speed = 100
corner_turn_speed = 100
 
 
@onevent
def timer0():
    global prox_horizontal, motor_left_target, motor_right_target, state, direction, obst, wall_recovery, wall_counter
    
#if camera_state == 0: #If camera is inactive of senses very low shades
 
#Then it will start to read the sensors
 
    for i in range(5): #measuring every sensors values
        obst[i] = prox_horizontal[i]
 
    # Maximal intensity to chose if we rotate left or right
    left = obst[0]
    if obst[1] > left:
        left = obst[1]
 
    right = obst[3]
    if obst[4] > right:
        right = obst[4]
 
    # Now we check if something is in front of the Thymio
    avant_max = obst[2]
    if obst[1] > avant_max:
        avant_max = obst[1]
    if obst[3] > avant_max:
        avant_max = obst[3]
 
    #Maximal intensity among all sensors
    obst_max = avant_max
    if obst[0] > obst_max:
        obst_max = obst[0]
    if obst[4] > obst_max:
        obst_max = obst[4]
 
 
# Here, Finite State Machine (#FSM lol)
 
    if state == 0: #If robot follows the path
        if obst_max > obstThrH:
            state = 1 #Now it is in obstacle avoidance mode
            # Initial rotation direction
            direction = -1
 
            if right > left:
                direction = 1
            # Reset corner recovery
            wall_recovery = 0
            wall_counter = 0
            emit("avoidance_started")
 
    elif state == 1:
        # Switch to wall following when the front becomes practicable
        if avant_max < obstThrL:
            state = 2
 
 
    # State 2: Wall Following, exit by resume_path() or when the wall is not found again
 
 
#Control of motors to make it work
 
    if state == 0:
        # Normal path following
        motor_left_target = following_left_speed
        motor_right_target = following_right_speed
 
    elif state == 1:
        # Initial rotation
        motor_left_target = -direction * turn_speed
        motor_right_target = direction * turn_speed
 
    elif state == 2:
        # Wall following part handled here
        # Here, we determine the followed wall
        if direction == -1:
            wall_sensor = obst[0]
            wall_side = 1
        else:
            wall_sensor = obst[4]
            wall_side = -1
 
        # Check if a front obstacle requires an avoidance turn
        front_obstacle = 0
 
        if avant_max > obstThrH:
 
            if wall_recovery == 0:
                front_obstacle = 1
 
            elif wall_recovery == 1:
                front_obstacle = 1
 
            elif wall_recovery == 3:
                front_obstacle = 1
 
 
        # Front obstacle: priority over forward movements
        if front_obstacle == 1:
            wall_recovery = 0
            wall_counter = 0
 
            motor_left_target = -direction * turn_speed
            motor_right_target = direction * turn_speed
 
        # Normal wall following
        elif wall_recovery == 0:
 
            # ADDED: much too close. The correction below steers away while driving, but
            # the sensors do not see what is beside the body, so first turn on the spot.
            if wall_sensor > obstThrClose:
                wall_recovery = 5
                wall_counter = 0
 
                motor_left_target = -direction * turn_speed
                motor_right_target = direction * turn_speed
 
            elif wall_sensor > obstThrH: #Wall following correction
                motor_left_target = wall_speed + wall_side * wall_correction
                motor_right_target = wall_speed - wall_side * wall_correction
 
            elif wall_sensor < obstThrL:
                #Le robot suivait un mur avant, et maintenant il ne le voit plus :
                #il commence à pivoter pour le retrouver
                # Wall lost: start corner recovery
                wall_recovery = 1
                wall_counter = 0
 
                motor_left_target = clear_corner_speed
                motor_right_target = clear_corner_speed
 
            else:
                motor_left_target = wall_speed
                motor_right_target = wall_speed
 
 
# PHASE 1: FORWARD HALF LENGTH
        elif wall_recovery == 1:
            wall_counter += 1
 
            motor_left_target = clear_corner_speed
            motor_right_target = clear_corner_speed
            #La ligne demande de savoir combien de cycles sont effectués
            #pour atteindre une demi distance en dépit de la vitesse et de
            #la fréquence d'appel de la fonction.
            if wall_counter >= half_length_cycles:
                wall_recovery = 2 #on repasse en mode rotation de 45°
                wall_counter = 0 #on reset le counter
 
# PHASE 2: TURN 45 DEGREES TOWARDS WALL
        elif wall_recovery == 2:
            wall_counter += 1
 
            motor_left_target = -wall_side * corner_turn_speed
            motor_right_target = wall_side * corner_turn_speed
 
            #La ligne demande de savoir combien de cycles sont effectués
            #pour atteindre 45° en dépit de la vitesse de rotation et de
            #la fréquence d'appel de la fonction.
            if wall_counter >= turn_45_cycles:
                wall_recovery = 3 #2e avance de demi longueur
                wall_counter = 0
 
            # ADDED: the wall is seen again before the 45 degrees are done: stop turning
            # towards it, otherwise the front of the robot swings into it.
            if wall_sensor > obstThrH:
                wall_recovery = 0
                wall_counter = 0
 
# PHASE 3: FORWARD HALF LENGTH
        elif wall_recovery == 3:
            wall_counter += 1
 
            motor_left_target = clear_corner_speed
            motor_right_target = clear_corner_speed
 
            if wall_counter >= half_length_cycles:
                wall_recovery = 4 #ultime mode: rotation jusqu'à retrouver le mur
                wall_counter = 0
 
 # PHASE 4: ROTATE UNTIL WALL IS FOUND
        elif wall_recovery == 4:
            wall_counter += 1
 
            if wall_sensor > obstThrH: #peut-être mettre un treshold plus grand pour les angles aigus
 
                wall_recovery = 0
                wall_counter = 0
 
                motor_left_target = 0
                motor_right_target = 0
 
            elif wall_counter >= search_limit: 
                # CHANGED: was the blocked state (4). Nothing has been found => no more wall
                # following, the path following takes over again
                state = 0
                wall_recovery = 0
                wall_counter = 0
                motor_left_target = 0
                motor_right_target = 0
 
                emit("avoidance_finished")
 
            else:
 
                motor_left_target = -wall_side * corner_turn_speed
                motor_right_target = wall_side * corner_turn_speed
 
 # ADDED PHASE 5: TOO CLOSE, TURN AWAY THEN GO FORWARD (PHASE 1)
        elif wall_recovery == 5:
            wall_counter += 1
 
            motor_left_target = -direction * turn_speed
            motor_right_target = direction * turn_speed
 
            if wall_counter >= turn_away_cycles:
                wall_recovery = 1
                wall_counter = 0
 
 
#===========================================================================================
# ADDED: the entry point for main.py.
#===========================================================================================
 
def step(prox, pose, path, index, follow_speeds, dt, targets=(), mapped=()):
    """One control step. Returns (left, right, index) for the motors and the path follower.
 
    prox           the proximity sensors, front five first (Thymio prox.horizontal)
    pose           (x_mm, y_mm, theta)
    path, index    the route and the waypoint being tracked
    follow_speeds  (left, right) from the path follower, applied in state 0
    dt             seconds since the previous step
    targets        [(x_mm, y_mm, radius_mm), ...] objects the robot must drive into
    mapped         the same for the obstacles of the map: the route already avoids them
    """
    global prox_horizontal, following_left_speed, following_right_speed
    global get_robot_pose, optimal_path, state
    global half_length_cycles, turn_45_cycles, search_limit, turn_away_cycles, since_rejoin_s
 
    # The route keeps clear of the mapped obstacles, so they are ignored while the robot is
    # on the route (state 0). Off the route, going round something, they count again.
    known = list(targets) + (list(mapped) if state == 0 else [])
    prox_horizontal = _without_known(prox, pose, known)
    since_rejoin_s += dt
    if state == 0 and since_rejoin_s < config.REJOIN_SIDE_QUIET_S:
        prox_horizontal[0] = prox_horizontal[4] = 0
    following_left_speed, following_right_speed = follow_speeds
    get_robot_pose = lambda: pose  # noqa: E731
    if state == 0:
        # The piece of route used to decide when the obstacle is passed: from here to the
        # waypoint, and on to the next one when this one could be hidden by the obstacle.
        optimal_path = [(pose[0], pose[1]), tuple(path[index])]
        if index < len(path) - 1 and not _is_target(path[index], targets):
            optimal_path.append(tuple(path[index + 1]))
 
    # The counters of the corner manoeuvre count calls of timer0; turn the distances into
    # numbers of calls for the present loop period.
    period = max(dt, 1e-3)
    forward_mm_s = clear_corner_speed / config.THYMIO_UNITS_PER_MM_S
    turn_rad_s = 2 * corner_turn_speed / config.THYMIO_UNITS_PER_MM_S / config.WHEELBASE_MM
    half_length_cycles = max(1, round(config.CORNER_FORWARD_MM / forward_mm_s / period))
    turn_45_cycles = max(1, round(math.radians(45) / turn_rad_s / period))
    search_limit = round(7.5 * turn_45_cycles)  # the notebook's ratio, 150 to 20
    away_rad_s = 2 * turn_speed / config.THYMIO_UNITS_PER_MM_S / config.WHEELBASE_MM
    turn_away_cycles = max(1, round(config.TOO_CLOSE_TURN_RAD / away_rad_s / period))
 
    timer0()
    _handle_events()
 
    if state == 2 and check_avoidance_exit(pose[0], pose[1]):
        # Which segment of the piece of route the robot is back on: on the second one, the
        # waypoint in between is behind it.
        segment_index = closest_point_on_path(pose[0], pose[1], avoidance_path)[3]
        index = min(index + segment_index, len(path) - 1)
        resume_path()  # nothing to plan again: the route has not changed
        since_rejoin_s = 0.0
        # Handled now and not at the next step: there it would come after the start of a new
        # avoidance and switch its exit check off, and the robot would circle for ever.
        _handle_events()
 
    return motor_left_target, motor_right_target, index
 
 
def _handle_events():
    for event_name in list(_event_data):
        if _event_data[event_name]:
            on_event_data(None, event_name)
 
 
def reset():
    """Back to path following, as when the program starts."""
    global state, direction, wall_recovery, wall_counter
    global exit_confirmations, since_rejoin_s
    since_rejoin_s = 1e9
    state, direction, wall_recovery, wall_counter = 0, 0, 0, 0
    exit_confirmations = 0
    _event_data.clear()
 
 
def _is_target(point, targets, tolerance_mm=30.0):
    return any(math.hypot(point[0] - x, point[1] - y) < tolerance_mm for x, y, _ in targets)
 
 
def _without_known(prox, pose, discs):
    """The readings, with 0 for every front sensor that looks at an object of the map.
 
    The robot has to drive into the planets and Earth, and the route already keeps clear of
    the mapped obstacles, so what a sensor sees of them needs no avoidance. A sensor looks
    at an object when its ray meets the object's disc within the sensor's range.
    """
    readings = list(prox)
    x, y, theta = pose
    for i, (sx, sy, angle) in enumerate(config.PROX_SENSORS):
        px = x + sx * math.cos(theta) - sy * math.sin(theta)
        py = y + sx * math.sin(theta) + sy * math.cos(theta)
        dx, dy = math.cos(theta + math.radians(angle)), math.sin(theta + math.radians(angle))
        for tx, ty, radius in discs:
            radius += config.TARGET_SEEN_MARGIN_MM
            along = (tx - px) * dx + (ty - py) * dy
            across_sq = (tx - px) ** 2 + (ty - py) ** 2 - along ** 2
            if (across_sq < radius ** 2
                    and 0 < along + math.sqrt(radius ** 2 - across_sq)
                    and along - math.sqrt(radius ** 2 - across_sq) < config.PROX_RANGE_MM):
                readings[i] = 0
    return readings
 