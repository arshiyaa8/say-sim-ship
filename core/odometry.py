"""Keeps track of where the robot thinks it is.

Distance travelled comes from the wheel encoders, turning comes from the gyro
(MPU6050). Gyros are much better at turning than encoders, because wheels slip.
The same function is used by the simulator and the real robot.
"""
import numpy as np
from core import config as C


def odometry_update(pose, wheel_speeds, gyro_z, dt=C.DT):
    """pose (N,3) is updated in place. wheel_speeds (N,2) m/s, gyro_z (N,) rad/s."""
    v = wheel_speeds.mean(1)
    th = pose[:, 2] + 0.5 * gyro_z * dt
    pose[:, 0] += v * np.cos(th) * dt
    pose[:, 1] += v * np.sin(th) * dt
    pose[:, 2] += gyro_z * dt
    return pose


class Odometry:
    """Single-robot version used on the Raspberry Pi."""

    def __init__(self, x, y, heading):
        self.pose = np.array([[x, y, heading]], float)

    def update(self, wheel_speeds, gyro_z, dt=C.DT):
        odometry_update(self.pose, np.asarray(wheel_speeds, float)[None],
                        np.array([gyro_z], float), dt)
        return self.pose[0]
