"""Global navigation: from the occupancy grid to the list of waypoints.

Built on the grid_search of exercise session 5 (Dijkstra / A*), extended with:
8 neighbours, a full Dijkstra without goal, the configuration space of the robot, a cost near
obstacles, the visiting order of the asteroids (Held-Karp) and line-of-sight waypoints.
The planner works in metres; plan_route (section 6) converts from and to the millimetres of
the rest of the project.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from heapq import heappop, heappush

import numpy as np
from scipy import ndimage

from . import config
from .datatypes import OCCUPIED

THYMIO_RADIUS = 0.08  # m. Thymio II ~ 11 x 11 cm: circle around the middle of the wheel axis
HELD_KARP_MAX = 12    # above this, Held-Karp (2^n * n^2) gets too slow in Python


# ==============================================================================================
# 1. Heuristic + grid_search (Dijkstra / A*)
# ==============================================================================================
def heuristic(a, b):
    """Exercise session 5: Manhattan distance, for a 4-connected grid.
    ADDED: with 8 neighbours the Euclidean distance is used (still admissible: it never
    overestimates the remaining cost)."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


# Exercise session 5: 4 neighbours (up, down, left, right), each step has length 1
NEIGHBORS_4 = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0)]
# ADDED: 8 neighbours (+ diagonals of length sqrt(2)), used for the Thymio
NEIGHBORS_8 = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
               (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
               (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]


def grid_search(map_grid, S, G=None, algo="Dijkstra", neighbors=NEIGHBORS_8):
    """Solution of exercise session 5, extended. Returns (path, explored, operation_count,
    g_costs, came_from).

    - Cost of a step: session 5 = 1 + map_grid[neighbour];
      here = step length (1 or sqrt(2)) * (1 + map_grid[neighbour])   (ADDED: diagonals).
    - ADDED: G = None -> no goal to stop at: Dijkstra explores the whole map and g_costs holds
      the cost from S to EVERY reachable cell (path = None).
    - neighbors=NEIGHBORS_4 gives EXACTLY the solution of exercise session 5.
    """
    ## initialize the variables
    came_from = {}       # to reconstruct path
    g_costs = {S: 0.0}   # cost from start to the cell
    explored = set()     # to keep track of explored cells
    operation_count = 0  # to count the number of operations
    if algo == "Dijkstra":
        open_set = [(0.0, S)]                        # priority queue (cost, position)
    if algo == "A*":
        open_set = [(heuristic(S, G), 0.0, S)]       # priority queue (f_cost, g_cost, position)

    current_pos = None
    while open_set:  # G goal is unmarked
        if algo == "Dijkstra":
            current_g_cost, current_pos = heappop(open_set)
        if algo == "A*":
            current_f_cost, current_g_cost, current_pos = heappop(open_set)

        # older copies of a cell (pushed with a higher cost) are skipped:
        # each cell is expanded only once
        if current_pos in explored:
            continue
        explored.add(current_pos)

        if current_pos == G:  # if G goal is marked
            break

        for di, dj, step in neighbors:  # for each neighbor of marked cells
            neighbor = (current_pos[0] + di, current_pos[1] + dj)
            # Check if neighbor is within bounds
            if not (0 <= neighbor[0] < map_grid.shape[0] and 0 <= neighbor[1] < map_grid.shape[1]):
                continue
            # Check if neighbor is not an obstacle
            if map_grid[neighbor] == -1:
                continue
            # ADDED: no diagonal step that cuts the corner of an obstacle
            if di and dj and (map_grid[current_pos[0] + di, current_pos[1]] == -1
                              or map_grid[current_pos[0], current_pos[1] + dj] == -1):
                continue
            tentative_g_cost = current_g_cost + step * (1 + map_grid[neighbor])
            if neighbor not in g_costs or tentative_g_cost < g_costs[neighbor]:
                g_costs[neighbor] = tentative_g_cost
                came_from[neighbor] = current_pos
                operation_count += 1
                if algo == "Dijkstra":
                    heappush(open_set, (tentative_g_cost, neighbor))
                if algo == "A*":
                    f_cost = tentative_g_cost + heuristic(neighbor, G)
                    heappush(open_set, (f_cost, tentative_g_cost, neighbor))

    path = reconstruct_path(came_from, S, G) if (G is not None and current_pos == G) else None
    return path, explored, operation_count, g_costs, came_from


def reconstruct_path(came_from, S, G):
    """Exercise session 5: start from G and follow came_from back to S."""
    if G != S and G not in came_from:
        return None
    current_pos, path = G, []
    while current_pos != S:
        path.append(current_pos)
        current_pos = came_from[current_pos]
    path.append(S)
    path.reverse()
    return path


# ==============================================================================================
# 2. Configuration space + weighted map
# ==============================================================================================
def configuration_space(occ, res, robot_radius, margin):
    """Returns (blocked, clearance).
    clearance[i, j] = distance (m) from the centre of the cell to the nearest obstacle (the
    field border counts as a wall).
    blocked = clearance < r + margin: the CENTRE of the Thymio cannot go into this cell."""
    padded = np.pad(np.asarray(occ, bool), 1, constant_values=True)
    clearance = ndimage.distance_transform_edt(~padded)[1:-1, 1:-1] * res
    return clearance < (robot_radius + margin), clearance


def build_map_grid(blocked, clearance, w_clear=2.0, d_safe=0.06, robot_radius=THYMIO_RADIUS):
    """Map in the format of exercise session 5: -1 = obstacle, otherwise the weight of the cell.
    weight = w * pen,  pen = clip(1 - (clearance - r) / d_safe, 0, 1)
      pen = 0 with more than d_safe of room, pen = 1 against the obstacle.
    A step into this cell then costs length * (1 + weight) (see grid_search)."""
    pen = np.clip(1.0 - (clearance - robot_radius) / d_safe, 0.0, 1.0)
    map_grid = w_clear * pen
    map_grid[blocked] = -1
    return map_grid


# ==============================================================================================
# 3. Visiting order (open-path TSP: start -> every target -> end)
# ==============================================================================================
def held_karp(D, start, end, targets):
    """Exact TSP by dynamic programming. Returns (order, cost).
    C({k}, k) = D[start, k]
    C(S, k)   = min_{m in S \\ {k}} C(S \\ {k}, m) + D[m, k]
    cost*     = min_k C(all, k) + D[k, end]          -> O(n^2 2^n)"""
    n = len(targets)
    if n == 0:
        return [], float(D[start, end])
    t = np.asarray(targets)
    Dt = D[np.ix_(t, t)]
    full = (1 << n) - 1
    C = np.full((1 << n, n), np.inf)
    parent = np.full((1 << n, n), -1, dtype=int)
    for k in range(n):
        C[1 << k, k] = D[start, t[k]]
    for S in range(1, full + 1):  # S increasing -> its subsets are already computed
        for k in range(n):
            if not (S >> k) & 1 or not np.isfinite(C[S, k]):
                continue
            for j in range(n):  # extend the path (S, ending at k) to a j outside S
                if (S >> j) & 1:
                    continue
                S2, c = S | (1 << j), C[S, k] + Dt[k, j]
                if c < C[S2, j]:
                    C[S2, j], parent[S2, j] = c, k
    final = C[full] + D[t, end]
    k = int(np.argmin(final))
    best = float(final[k])
    if not np.isfinite(best):
        return None, math.inf
    order, S = [], full
    while k >= 0:
        order.append(int(t[k]))
        S, k = S & ~(1 << k), parent[S, k]
    return order[::-1], best


def tour_cost(D, start, end, order):
    seq = [start, *order, end]
    return float(sum(D[a, b] for a, b in zip(seq[:-1], seq[1:])))


def nn_two_opt(D, start, end, targets):
    """Heuristic for many balloons: nearest neighbour, then 2-opt."""
    left, order, cur = set(targets), [], start
    while left:
        nxt = min(left, key=lambda j: D[cur, j])
        order.append(nxt)
        left.remove(nxt)
        cur = nxt
    improved = True
    while improved:
        improved = False
        for a, b in itertools.combinations(range(len(order)), 2):
            cand = order[:a] + order[a:b + 1][::-1] + order[b + 1:]
            if tour_cost(D, start, end, cand) < tour_cost(D, start, end, order) - 1e-12:
                order, improved = cand, True
    return order, tour_cost(D, start, end, order)


# ==============================================================================================
# 4. The mission planner (balloons, replanning)
# ==============================================================================================
@dataclass
class Balloon:
    name: str
    xy: tuple[float, float]
    kind: str  # "target" (asteroid to reach) or "avoid" (an object to keep away from)


@dataclass
class Plan:
    order: list[str]        # asteroids in visiting order (without start and goal)
    cost: float             # total cost ("weighted" m)
    path: np.ndarray        # full path (K x 2) in metres, cell by cell
    waypoints: np.ndarray   # simplified path (N x 2, straight lines) for the controller
    legs: list[np.ndarray] = field(default_factory=list)
    unreachable: list[str] = field(default_factory=list)
    labels: list[str] = field(default_factory=list)  # one label per waypoint:
    #   "start", "via" (turn to go round an obstacle), "A2" (asteroid to reach), "goal"

    def waypoint_list(self, decimals=3):
        """What motion control receives: [(x, y), ...] in metres, from start to goal."""
        return [(round(float(x), decimals), round(float(y), decimals)) for x, y in self.waypoints]


class MissionPlanner:
    """Rule: balloons whose kind is in `avoid_kinds` are obstacles (disc of radius
    `balloon_radius`); the others are the targets."""

    def __init__(self, occ, res, start_xy, goal_xy=None, balloons=(), robot_radius=THYMIO_RADIUS,
                 margin=0.02, w_clear=2.0, d_safe=0.06, hysteresis=0.05,
                 avoid_kinds=("avoid",), balloon_radius=0.05, waypoint_mode="line_of_sight"):
        # start = where the Thymio starts, goal = where it ends (None: back to the start)
        self.res, self.start = res, tuple(start_xy)
        self.goal = tuple(start_xy if goal_xy is None else goal_xy)
        self.robot_radius, self.margin = robot_radius, margin
        self.w_clear, self.d_safe, self.hysteresis = w_clear, d_safe, hysteresis
        self.avoid_kinds, self.balloon_radius = tuple(avoid_kinds), balloon_radius
        # "line_of_sight": cut corners as soon as a free straight line exists (fewer points)
        # "corners":       a point at EVERY change of direction of the Dijkstra path
        self.waypoint_mode = waypoint_mode
        self.balloons: dict[str, Balloon] = {b.name: b for b in balloons}
        self.current: Plan | None = None
        self.set_map(occ)

    def is_hazard(self, name):
        return self.balloons[name].kind in self.avoid_kinds

    def targets(self):
        return [n for n in self.balloons if not self.is_hazard(n)]

    # --- events that call for replanning --------------------------------------------------
    def set_map(self, occ):
        """New map (camera): obstacles without the balloons."""
        self.occ_base = np.asarray(occ, bool)
        self._rebuild()

    def _disc(self, xy, radius):
        h, w = self.occ_base.shape
        yy, xx = (np.mgrid[0:h, 0:w] + 0.5) * self.res
        return (xx - xy[0]) ** 2 + (yy - xy[1]) ** 2 <= radius ** 2

    def _rebuild(self):
        """Map = camera obstacles + balloons to avoid, then C-space and map_grid (session 5)."""
        occ = self.occ_base.copy()
        for n in self.balloons:
            if self.is_hazard(n):
                occ |= self._disc(self.balloons[n].xy, self.balloon_radius)
        self.occ = occ
        self.blocked, self.clearance = configuration_space(
            occ, self.res, self.robot_radius, self.margin)
        self.map_grid = build_map_grid(self.blocked, self.clearance, self.w_clear,
                                       self.d_safe, self.robot_radius)

    def add_obstacle_disc(self, xy, radius):
        self.set_map(self.occ_base | self._disc(xy, radius))

    def add_balloon(self, name, xy, kind):
        self.balloons[name] = Balloon(name, tuple(xy), kind)
        if kind in self.avoid_kinds:
            self._rebuild()

    def popped(self, name):
        """Asteroid popped (or balloon taken off the field)."""
        b = self.balloons.pop(name, None)
        if b is not None and b.kind in self.avoid_kinds:
            self._rebuild()

    # --- grid tools -----------------------------------------------------------------------
    def _cell(self, xy):
        h, w = self.occ.shape
        return (int(np.clip(xy[1] / self.res, 0, h - 1)), int(np.clip(xy[0] / self.res, 0, w - 1)))

    def _snap(self, xy):
        """Nearest free cell (a balloon against a wall falls inside the grown zone)."""
        i, j = self._cell(xy)
        if self.blocked[i, j]:
            _, (ii, jj) = ndimage.distance_transform_edt(self.blocked, return_indices=True)
            i, j = int(ii[i, j]), int(jj[i, j])
        return (i, j)

    def _xy(self, cell):
        return ((cell[1] + 0.5) * self.res, (cell[0] + 0.5) * self.res)

    def _los_free(self, a, b):
        """Straight line a-b without a blocked cell."""
        n = int(np.ceil(np.hypot(b[0] - a[0], b[1] - a[1]) / (0.5 * self.res))) + 1
        xs, ys = np.linspace(a[0], b[0], n), np.linspace(a[1], b[1], n)
        h, w = self.occ.shape
        i = np.clip((ys / self.res).astype(int), 0, h - 1)
        j = np.clip((xs / self.res).astype(int), 0, w - 1)
        return not self.blocked[i, j].any()

    def corners(self, path):
        """Waypoints in "corners" mode: start, end and every cell where the direction changes."""
        path = np.asarray(path)
        if len(path) < 3:
            return path
        d = np.round(np.diff(path, axis=0) / self.res).astype(int)   # step (di, dj) between cells
        turn = np.any(d[1:] != d[:-1], axis=1)                       # the direction changes here
        keep = np.r_[True, turn, True]
        return path[keep]

    def simplify(self, path):
        """Waypoints: only the points where the robot has to turn are kept (line of sight)."""
        if self.waypoint_mode == "corners":
            return self.corners(path)
        if len(path) < 3:
            return np.asarray(path)
        out, k = [path[0]], 0
        while k < len(path) - 1:
            m = len(path) - 1
            while m > k + 1 and not self._los_free(path[k], path[m]):
                m -= 1
            out.append(path[m])
            k = m
        return np.asarray(out)

    # --- planning -------------------------------------------------------------------------
    def _costs(self, pose_xy):
        """Points: 0 = robot (current pose), 1..n = asteroids, n+1 = goal.
        One grid_search (full Dijkstra, G = None) per point -> matrix D in metres."""
        names = self.targets()
        pts = [pose_xy] + [self.balloons[n].xy for n in names] + [self.goal]
        cells = [self._snap(p) for p in pts]
        D = np.full((len(cells), len(cells)), np.inf)
        came = []
        for a, S in enumerate(cells):
            _, _, _, g_costs, came_from = grid_search(self.map_grid, S, G=None, algo="Dijkstra")
            came.append(came_from)
            for b, cell in enumerate(cells):
                if cell in g_costs:
                    D[a, b] = g_costs[cell] * self.res  # cells -> metres
        return names, cells, D, came

    def _solve(self, pose_xy):
        names, cells, D, came = self._costs(pose_xy)
        n = len(names)
        start, end = 0, n + 1
        if not np.isfinite(D[start, end]):
            raise RuntimeError("The goal cannot be reached from the current pose.")
        reach = [k for k in range(1, n + 1) if np.isfinite(D[start, k])]
        unreachable = [names[k - 1] for k in range(1, n + 1) if k not in reach]
        solver = held_karp if len(reach) <= HELD_KARP_MAX else nn_two_opt
        order, cost = solver(D, start, end, reach)
        return names, cells, D, came, order, cost, unreachable

    def plan(self, pose_xy=None):
        """Optimal plan from pose_xy (default: the start), ignoring the current plan."""
        pose_xy = self.start if pose_xy is None else pose_xy
        names, cells, D, came, order, cost, unreachable = self._solve(pose_xy)
        return self._build_plan(names, cells, D, came, order, cost, unreachable)

    def _build_plan(self, names, cells, D, came, order, cost, unreachable):
        seq = [0, *order, len(names) + 1]
        legs = []
        for a, b in zip(seq[:-1], seq[1:]):
            path_cells = reconstruct_path(came[a], cells[a], cells[b])  # came_from of session 5
            legs.append(np.array([self._xy(c) for c in path_cells]))
        path = np.vstack([legs[0]] + [lg[1:] for lg in legs[1:]])
        wps = [self.simplify(lg) for lg in legs]
        waypoints = np.vstack([wps[0]] + [w[1:] for w in wps[1:]])
        # label of each waypoint: the end of each leg is an asteroid (or the goal)
        labels = ["start"]
        for b, w in zip(seq[1:], wps):
            lab = names[b - 1] if b <= len(names) else "goal"
            if len(w) < 2:   # leg of zero length (already there): same point as the previous one
                labels[-1] = lab
            else:
                labels += ["via"] * (len(w) - 2) + [lab]
        return Plan([names[k - 1] for k in order], cost, path, waypoints, legs, unreachable, labels)

    def replan(self, pose_xy=None):
        """Optimal order again from the current pose (default: the start). The old order is
        kept unless the new one is at least `hysteresis` (5 %) better. Returns (plan, changed)."""
        pose_xy = self.start if pose_xy is None else pose_xy
        names, cells, D, came, order, cost, unreachable = self._solve(pose_xy)
        start, end = 0, len(names) + 1
        old = self.current
        if old is not None:
            keep = [x for x in old.order if x in self.balloons and x not in unreachable]
            if set(keep) == {names[k - 1] for k in order}:
                k_order = [names.index(x) + 1 for x in keep]
                k_cost = tour_cost(D, start, end, k_order)
                if np.isfinite(k_cost) and cost > (1 - self.hysteresis) * k_cost:
                    order, cost = k_order, k_cost
        new = self._build_plan(names, cells, D, came, order, cost, unreachable)
        changed = old is None or [x for x in old.order if x in self.balloons] != new.order
        self.current = new
        return new, changed


# ==============================================================================================
# 5. All-in-one call for the integration: the list of waypoints for motion control
# ==============================================================================================
def compute_waypoints(occ, res, start_xy, goal_xy, asteroids, planets=(), **kw):
    """All-in-one function for the integration.
    occ       : boolean grid (True = obstacle), occ[i, j] with i -> y, j -> x
    res       : cell size in m (e.g. 0.01)
    start_xy  : (x, y) of the start in m       goal_xy : (x, y) of the goal in m
    asteroids : list of (x, y) to visit         planets : list of (x, y) to avoid
    Returns (waypoints, plan) with waypoints = [(x, y), ...] in m, from start to goal."""
    balloons = [Balloon(f"A{k + 1}", tuple(p), "target") for k, p in enumerate(asteroids)]
    balloons += [Balloon(f"P{k + 1}", tuple(p), "avoid") for k, p in enumerate(planets)]
    mp = MissionPlanner(occ, res, start_xy, goal_xy, balloons, **kw)
    plan, _ = mp.replan()
    return plan.waypoint_list(), plan


# ==============================================================================================
# 6. Entry point used by main.py: from the vision map (mm) to the planner (m) and back
# ==============================================================================================
def plan_route(world_map, pose):
    """Waypoints [(x_mm, y_mm), ...] from the robot through every asteroid, then to Earth.

    world_map: tymioplanet.datatypes.WorldMap, pose: Pose.
    The planner grows the obstacles itself (and treats the field border as a wall), so it
    gets the raw grid, not grid_inflated. Without Earth on the map the route ends where it
    started. Asteroids that cannot be reached are left out. Raises RuntimeError when the end
    point cannot be reached.
    """
    home = world_map.home
    waypoints, _ = compute_waypoints(
        occ=world_map.grid == OCCUPIED,
        res=world_map.cell_size_mm / 1000.0,
        start_xy=(pose.x_mm / 1000.0, pose.y_mm / 1000.0),
        goal_xy=None if home is None else (home.x_mm / 1000.0, home.y_mm / 1000.0),
        asteroids=[(blob.x_mm / 1000.0, blob.y_mm / 1000.0) for blob in world_map.waypoints],
        robot_radius=config.ROBOT_RADIUS_MM / 1000.0,
        margin=config.SAFETY_MARGIN_MM / 1000.0,
    )
    return [(x * 1000.0, y * 1000.0) for x, y in waypoints]


# ==============================================================================================
# Check on the map of exercise session 5 (python -m tymioplanet.planning)
# ==============================================================================================
if __name__ == "__main__":
    Map = np.zeros((11, 9))
    Map[5, 3] = 2  # Weighted cell
    Map[0, :] = -1; Map[10, :] = -1; Map[:, 0] = -1; Map[:, 8] = -1  # noqa: E702
    Map[8, 1] = -1; Map[9, 1] = -1; Map[9, 2] = -1; Map[4:6, 4:8] = -1  # noqa: E702
    S, G = (8, 5), (2, 6)
    for nb_name, nb in (("4 neighbours (= session 5)", NEIGHBORS_4),
                        ("8 neighbours (project)", NEIGHBORS_8)):
        for algo in ("Dijkstra", "A*"):
            path, explored, ops, g, _ = grid_search(Map, S, G, algo, nb)
            print(f"{nb_name:26s} {algo:8s} cost = {g[G]:5.2f}  "
                  f"explored cells = {len(explored):2d}")
    print("-> the solution of exercise session 5 gives a cost of 13 with 4 neighbours.")
