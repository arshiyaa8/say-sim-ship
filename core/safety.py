"""A simple reflex on top of the neural network, like real robots have.

If something is about to touch the robot, ignore the network for this
moment and turn away from it. Used in the simulator demo and on the real robot.
"""
import numpy as np
from core import config as C

DANGER = C.ROBOT_RADIUS + 0.07     # metres from the robot centre


def safety_filter(rays, action):
    """rays (N, 7), action (N, 2) -> safer action (N, 2)."""
    action = action.copy()
    mid = len(C.RAY_ANGLES) // 2
    right = rays[:, 1:mid].min(1)            # -60, -30 degrees
    front = rays[:, mid]
    left = rays[:, mid + 1:-1].min(1)        # +30, +60 degrees
    danger = np.minimum(np.minimum(right, left), front) < DANGER
    turn_right = left < right                # obstacle more on the left -> turn right
    action[danger & turn_right] = [0.35, -0.35]
    action[danger & ~turn_right] = [-0.35, 0.35]
    return action
