"""Turns raw sensor readings into the input vector for the neural network.

This one function is used by BOTH the simulator and the real robot, so the
model never notices which one it is running on.
"""
import numpy as np
from core import config as C


def make_observation(rays, est_pose, goal, wheel_speeds):
    """All arguments have a leading batch dimension N (use N=1 on the robot).

    rays         (N, 7)  distance readings in metres
    est_pose     (N, 3)  robot's OWN estimate of x, y, heading (from wheel encoders)
    goal         (N, 2)  goal x, y in the same map frame
    wheel_speeds (N, 2)  measured left/right wheel speed in m/s
    returns      (N, OBS_SIZE) float32
    """
    rays = np.clip(rays, 0.0, C.RAY_MAX) / C.RAY_MAX
    dx = goal[:, 0] - est_pose[:, 0]
    dy = goal[:, 1] - est_pose[:, 1]
    dist = np.hypot(dx, dy)
    bearing = np.arctan2(dy, dx) - est_pose[:, 2]
    obs = np.concatenate(
        [
            rays,
            (np.minimum(dist, 3.0) / 3.0)[:, None],
            np.sin(bearing)[:, None],
            np.cos(bearing)[:, None],
            wheel_speeds / C.MAX_WHEEL_SPEED,
        ],
        axis=1,
    )
    return obs.astype(np.float32)
