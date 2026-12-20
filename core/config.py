"""Shared settings. The SAME numbers are used by the simulator and the real robot,
so a model trained in the sim sees the same kind of inputs on hardware.

All distances are in metres, angles in radians, time in seconds.
"""
import numpy as np

# Arena (training uses a random square room of this size)
ARENA_SIZE = 4.0

# Robot body (a small 2-wheel differential-drive car)
ROBOT_RADIUS = 0.10      # half the width of the car
WHEELBASE = 0.16         # distance between left and right wheels
MAX_WHEEL_SPEED = 0.40   # top speed of one wheel, m/s

# Control loop
DT = 0.1                 # 10 decisions per second
MAX_STEPS = 300          # 30 seconds per goal before giving up
GOAL_TOLERANCE = 0.15    # robot stops when it BELIEVES it is within 15 cm of the goal
SUCCESS_TOLERANCE = 0.30 # counted as a real success if truly within 30 cm

# Distance sensors (7 cheap VL53L0X time-of-flight sensors on the real car)
RAY_ANGLES = np.deg2rad([-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0])
RAY_MAX = 1.5            # sensor range, readings above this are clipped

# Neural network size
OBS_SIZE = len(RAY_ANGLES) + 5   # 7 rays + dist + sin + cos + 2 wheel speeds
HIDDEN = (32, 32)
ACT_SIZE = 2                     # left wheel, right wheel, each in [-1, 1]
