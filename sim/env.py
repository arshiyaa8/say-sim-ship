"""The virtual environment: a 2D room with walls, boxes and a little robot car.

It simulates many robots at the same time (a "batch") so training is fast.
Domain randomization makes every simulated robot slightly different
(motor strength, sensor noise, wheel slip, encoder error) so the trained
model also copes with the imperfect real car.
"""
import numpy as np
from core import config as C
from core.obs import make_observation
from core.odometry import odometry_update

FAR = 1e6  # padding segments are placed far away so they never matter


def box_segments(cx, cy, w, h):
    x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [(corners[i], corners[(i + 1) % 4]) for i in range(4)]


def room_segments(size):
    return box_segments(size / 2, size / 2, size, size)


def _inside_inflated(px, py, boxes, margin):
    for (cx, cy, w, h) in boxes:
        if abs(px - cx) < w / 2 + margin and abs(py - cy) < h / 2 + margin:
            return True
    return False


def random_scenario(rng, max_obstacles=5, size=C.ARENA_SIZE):
    """A random room: some boxes, a start pose and a goal, guaranteed not
    to be inside a box."""
    while True:
        boxes = []
        for _ in range(rng.integers(0, max_obstacles + 1)):
            if rng.random() < 0.25:                      # thin wall piece
                w, h = rng.uniform(0.08, 0.15), rng.uniform(0.5, 1.2)
                if rng.random() < 0.5:
                    w, h = h, w
            else:
                w, h = rng.uniform(0.2, 0.8, 2)
            cx, cy = rng.uniform(0.4, size - 0.4, 2)
            boxes.append((cx, cy, w, h))
        m = C.ROBOT_RADIUS + 0.15
        sx, sy, gx, gy = rng.uniform(m, size - m, 4)
        if np.hypot(gx - sx, gy - sy) < 1.0:
            continue
        if _inside_inflated(sx, sy, boxes, m) or _inside_inflated(gx, gy, boxes, m):
            continue
        segs = room_segments(size)
        for b in boxes:
            segs += box_segments(*b)
        return {
            "segments": np.array(segs, dtype=np.float64),
            "boxes": boxes,
            "start": np.array([sx, sy, rng.uniform(-np.pi, np.pi)]),
            "goal": np.array([gx, gy]),
            "size": size,
        }


class BatchEnv:
    def __init__(self, n, max_segments=4 + 4 * 8):
        self.n = n
        self.max_segments = max_segments

    # ------------------------------------------------------------------ setup
    def reset(self, scenarios, rng, randomize=True):
        n, M = self.n, self.max_segments
        assert len(scenarios) == n
        self.seg_a = np.full((n, M, 2), FAR)
        self.seg_b = np.full((n, M, 2), FAR)
        for i, sc in enumerate(scenarios):
            s = sc["segments"]
            self.seg_a[i, :len(s)] = s[:, 0]
            self.seg_b[i, :len(s)] = s[:, 1]
        self.pose = np.stack([sc["start"] for sc in scenarios]).astype(np.float64)
        self.est_pose = self.pose.copy()      # robot's own belief (odometry)
        self.goal = np.stack([sc["goal"] for sc in scenarios]).astype(np.float64)
        self.wheel = np.zeros((n, 2))         # actual wheel command after lag
        self.meas_speed = np.zeros((n, 2))
        self.meas_gyro = np.zeros(n)
        self.done = np.zeros(n, bool)
        self.success = np.zeros(n, bool)
        self.crashed = np.zeros(n, bool)
        self.steps = 0

        u = lambda lo, hi, shape=(n,): rng.uniform(lo, hi, shape)
        if randomize:
            self.speed_mult = u(0.75, 1.25)
            self.wheel_bias = u(-0.10, 0.10, (n, 2))   # one motor weaker
            self.lag = u(0.3, 0.9)                     # how fast motors respond
            self.ray_noise = u(0.0, 0.03)
            self.ray_dropout = 0.02
            self.enc_err = u(-0.03, 0.03, (n, 2))      # encoder calibration error
            self.enc_noise = 0.01
            self.gyro_bias = u(-0.004, 0.004)          # gyro drift left after start-up calibration, rad/s
            self.gyro_noise = 0.02
        else:
            self.speed_mult = np.ones(n)
            self.wheel_bias = np.zeros((n, 2))
            self.lag = np.full(n, 0.6)
            self.ray_noise = np.zeros(n)
            self.ray_dropout = 0.0
            self.enc_err = np.zeros((n, 2))
            self.enc_noise = 0.0
            self.gyro_bias = np.zeros(n)
            self.gyro_noise = 0.0
        self.rng = rng
        return self.observe()

    def set_goal(self, goal_xy):
        """Give a new goal without resetting the robot (used for multi-step commands)."""
        self.goal[:] = goal_xy
        self.done[:] = False
        self.success[:] = False
        self.steps = 0

    # --------------------------------------------------------------- sensors
    def raycast(self, pose):
        n = self.n
        ang = pose[:, 2:3] + C.RAY_ANGLES[None, :]                # (n,R)
        d = np.stack([np.cos(ang), np.sin(ang)], -1)[:, :, None]  # (n,R,1,2)
        p = pose[:, None, None, :2]                               # (n,1,1,2)
        a = self.seg_a[:, None]                                   # (n,1,M,2)
        e = (self.seg_b - self.seg_a)[:, None]
        ap = a - p
        cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
        denom = cross(d, e)
        safe = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        t = cross(ap, e) / safe
        s = cross(ap, d) / safe
        valid = (np.abs(denom) > 1e-12) & (t > 0) & (s >= 0) & (s <= 1)
        t = np.where(valid, t, np.inf).min(-1)
        return np.minimum(t, C.RAY_MAX)

    def wall_distance(self, xy):
        a, b = self.seg_a, self.seg_b
        e = b - a
        ee = np.maximum((e * e).sum(-1), 1e-12)
        t = np.clip(((xy[:, None] - a) * e).sum(-1) / ee, 0, 1)
        closest = a + t[..., None] * e
        return np.linalg.norm(xy[:, None] - closest, axis=-1).min(-1)

    def observe(self):
        rays = self.raycast(self.pose)
        if np.any(self.ray_noise > 0):
            rays = rays + self.rng.normal(0, 1, rays.shape) * self.ray_noise[:, None]
            drop = self.rng.random(rays.shape) < self.ray_dropout
            rays = np.where(drop, C.RAY_MAX, rays)
        self.last_rays = rays
        return make_observation(rays, self.est_pose, self.goal, self.meas_speed)

    # ------------------------------------------------------------------ step
    def step(self, action):
        """action (n, 2) in [-1, 1]. Returns obs, reward, done."""
        action = np.clip(action, -1, 1)
        active = ~self.done
        prev_dist = np.hypot(*(self.goal - self.pose[:, :2]).T)

        self.wheel += self.lag[:, None] * (action - self.wheel)
        v_wheels = (self.wheel * C.MAX_WHEEL_SPEED * self.speed_mult[:, None]
                    * (1 + self.wheel_bias))
        v_wheels *= active[:, None]
        v = v_wheels.mean(1)
        w = (v_wheels[:, 1] - v_wheels[:, 0]) / C.WHEELBASE

        new_pose = self.pose.copy()
        th = self.pose[:, 2] + 0.5 * w * C.DT
        new_pose[:, 0] += v * np.cos(th) * C.DT
        new_pose[:, 1] += v * np.sin(th) * C.DT
        new_pose[:, 2] = (self.pose[:, 2] + w * C.DT + np.pi) % (2 * np.pi) - np.pi

        # what the wheel encoders report (slightly wrong, like real ones)
        self.meas_speed = v_wheels * (1 + self.enc_err)
        if self.enc_noise:
            self.meas_speed += self.rng.normal(0, self.enc_noise, v_wheels.shape)
        # what the gyro (MPU6050) reports for turning speed
        self.meas_gyro = w + self.gyro_bias
        if self.gyro_noise:
            self.meas_gyro = self.meas_gyro + self.rng.normal(0, self.gyro_noise, w.shape)
        odometry_update(self.est_pose, self.meas_speed, self.meas_gyro)

        crash = active & (self.wall_distance(new_pose[:, :2]) < C.ROBOT_RADIUS)
        self.pose = np.where(crash[:, None], self.pose, new_pose)

        dist = np.hypot(*(self.goal - self.pose[:, :2]).T)
        est_dist = np.hypot(*(self.goal - self.est_pose[:, :2]).T)
        # like the real robot, it stops when its OWN estimate says "arrived"
        arrived = active & ~crash & (est_dist < C.GOAL_TOLERANCE)
        good = arrived & (dist < C.SUCCESS_TOLERANCE)
        self.steps += 1
        obs = self.observe()

        reward = (prev_dist - dist) - 0.002
        reward = reward - 0.005 * (self.last_rays.min(1) < C.ROBOT_RADIUS + 0.1)
        reward = reward + good * (5.0 + 0.01 * (C.MAX_STEPS - self.steps))
        reward = reward - crash * 3.0
        reward = reward * active

        self.crashed |= crash
        self.success |= good
        self.done |= crash | arrived | (self.steps >= C.MAX_STEPS)
        return obs, reward, self.done.copy()
