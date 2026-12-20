"""Route planning on the known map (A* search, written by us).

The trained neural network is great at driving and dodging things it can see,
but it cannot see around a big box. So, like real robots, we split the job:
  - A* finds a rough route through the known map  -> a few waypoints
  - the neural network drives between waypoints and avoids anything in the way
"""
import heapq
import numpy as np
from core import config as C

CELL = 0.05                      # 5 cm grid
CLEARANCE = C.ROBOT_RADIUS + 0.12   # never plan closer than this to anything
COMFORT = C.ROBOT_RADIUS + 0.35     # prefer to stay this far away when possible
MAX_HOP = 0.5                       # longest straight drive between waypoints


def _blocked_grid(arena, m=CLEARANCE):
    n = int(round(arena["size"] / CELL))
    xs = (np.arange(n) + 0.5) * CELL
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    blocked = (X < m) | (Y < m) | (X > arena["size"] - m) | (Y > arena["size"] - m)
    for cx, cy, w, h in arena["boxes"]:
        blocked |= (np.abs(X - cx) < w / 2 + m) & (np.abs(Y - cy) < h / 2 + m)
    return blocked


def _cell(p, n):
    return tuple(int(np.clip(v / CELL, 0, n - 1)) for v in p)


def _line_free(blocked, a, b):
    n = blocked.shape[0]
    steps = int(np.hypot(b[0] - a[0], b[1] - a[1]) / (CELL / 2)) + 2
    for t in np.linspace(0, 1, steps):
        i, j = _cell((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])), n)
        if blocked[i, j]:
            return False
    return True


def find_route(arena, start_xy, goal_xy):
    """Returns a list of waypoints [x, y] ending at goal_xy (start not included)."""
    blocked = _blocked_grid(arena)
    near = _blocked_grid(arena, COMFORT)     # cells close to walls cost extra
    sight = _blocked_grid(arena, CLEARANCE + 0.08)   # used for shortcut checks
    n = blocked.shape[0]
    s, g = _cell(start_xy, n), _cell(goal_xy, n)
    blocked[s] = blocked[g] = sight[s] = sight[g] = False
    if _line_free(near, start_xy, goal_xy):
        return [list(goal_xy)]                 # wide open: just go straight

    moves = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    dist = {s: 0.0}
    parent = {}
    heap = [(0.0, s)]
    while heap:
        _, cur = heapq.heappop(heap)
        if cur == g:
            break
        for di, dj in moves:
            nb = (cur[0] + di, cur[1] + dj)
            if not (0 <= nb[0] < n and 0 <= nb[1] < n) or blocked[nb]:
                continue
            nd = dist[cur] + np.hypot(di, dj) * (3.0 if near[nb] else 1.0)
            if nd < dist.get(nb, np.inf):
                dist[nb], parent[nb] = nd, cur
                heapq.heappush(heap, (nd + np.hypot(g[0] - nb[0], g[1] - nb[1]), nb))
    if g not in parent:
        return [list(goal_xy)]          # no route on the map: let the robot try directly

    path, c = [], g
    while c != s:
        path.append(((c[0] + 0.5) * CELL, (c[1] + 0.5) * CELL))
        c = parent[c]
    path = [tuple(start_xy)] + path[::-1]
    path[-1] = tuple(goal_xy)

    # keep only the corners: skip points we can see past, but keep waypoints
    # at most MAX_HOP apart so the robot stays on the safe middle line
    waypoints, i = [], 0
    while i < len(path) - 1:
        j = min(len(path) - 1, i + int(MAX_HOP / CELL))
        while j > i + 1 and not _line_free(sight, path[i], path[j]):
            j -= 1
        waypoints.append(list(path[j]))
        i = j
    return waypoints
