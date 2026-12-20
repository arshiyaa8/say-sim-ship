"""Talks to the real parts on a Raspberry Pi robot car.

Parts (see hardware/WIRING.md):
  - 2 DC gear motors with an L298N motor driver
  - 2 wheel encoders (slotted disc + LM393 sensor, or motors with hall encoders)
  - 7 x VL53L0X distance sensors at -90, -60, -30, 0, 30, 60, 90 degrees
  - 1 x MPU6050 gyro (measures how fast the robot is turning)

MockHardware pretends to be all of this using the simulator, so you can test
the exact robot program on a laptop with no hardware.
"""
import time
import numpy as np
from core import config as C

# ---- change these to match your wiring (BCM pin numbers) --------------------
LEFT_MOTOR = dict(forward=17, backward=27, enable=12)
RIGHT_MOTOR = dict(forward=23, backward=24, enable=13)
LEFT_ENCODER_PIN = 5
RIGHT_ENCODER_PIN = 6
TOF_XSHUT_PINS = [4, 16, 20, 21, 26, 19, 25]   # in order: -90, -60, -30, 0, +30, +60, +90 degrees
TICKS_PER_REV = 20                         # slots on your encoder disc
WHEEL_DIAMETER = 0.065                     # metres
SENSOR_OFFSET = 0.08     # distance from robot centre to the front of the sensors, metres
# ----------------------------------------------------------------------------


class RealHardware:
    def __init__(self):
        from gpiozero import Motor, DigitalInputDevice
        import board, busio, digitalio
        import adafruit_vl53l0x
        import adafruit_mpu6050

        self.left = Motor(**LEFT_MOTOR, pwm=True)
        self.right = Motor(**RIGHT_MOTOR, pwm=True)
        self.cmd = np.zeros(2)

        self.ticks = [0, 0]
        self.enc = [DigitalInputDevice(LEFT_ENCODER_PIN), DigitalInputDevice(RIGHT_ENCODER_PIN)]
        for i, e in enumerate(self.enc):
            e.when_activated = lambda i=i: self._tick(i)
        self.last_ticks, self.last_time = [0, 0], time.monotonic()

        # all VL53L0X sensors start with the same I2C address, so we switch
        # them on one by one and give each a new address
        i2c = busio.I2C(board.SCL, board.SDA)
        pins = []
        for p in TOF_XSHUT_PINS:
            d = digitalio.DigitalInOut(getattr(board, f"D{p}"))
            d.switch_to_output(value=False)
            pins.append(d)
        self.tof = []
        for k, d in enumerate(pins):
            d.value = True
            time.sleep(0.01)
            s = adafruit_vl53l0x.VL53L0X(i2c)
            s.set_address(0x30 + k)
            s.measurement_timing_budget = 20000
            self.tof.append(s)
        self.imu = adafruit_mpu6050.MPU6050(i2c)
        print("Keep the robot still: measuring gyro drift for 2 seconds...")
        samples = []
        for _ in range(100):
            samples.append(self.imu.gyro[2]); time.sleep(0.02)
        self.gyro_offset = float(np.mean(samples))

    def _tick(self, i):
        self.ticks[i] += 1

    def read_rays(self):
        out = []
        for s in self.tof:
            try:
                # sensor measures from its own face; the model expects distance from the centre
                out.append(s.range / 1000.0 + SENSOR_OFFSET)
            except OSError:
                out.append(C.RAY_MAX)
        return np.minimum(np.array(out), C.RAY_MAX)

    def read_motion(self):
        """Returns (wheel speeds m/s, gyro rad/s, seconds since the last call)."""
        now = time.monotonic()
        dt = max(now - self.last_time, 1e-3)
        per_tick = np.pi * WHEEL_DIAMETER / TICKS_PER_REV
        speeds = []
        for i in range(2):
            d = (self.ticks[i] - self.last_ticks[i]) * per_tick
            # single-channel encoders can't tell direction, so use the motor command
            speeds.append(np.sign(self.cmd[i]) * d / dt)
        self.last_ticks, self.last_time = list(self.ticks), now
        gyro = self.imu.gyro[2] - self.gyro_offset     # turning left is positive
        return np.array(speeds), gyro, dt

    def set_wheels(self, left, right):
        self.cmd = np.clip([left, right], -1, 1)
        for m, c in ((self.left, self.cmd[0]), (self.right, self.cmd[1])):
            if c >= 0:
                m.forward(float(c))
            else:
                m.backward(float(-c))
        time.sleep(C.DT)

    def stop(self):
        self.left.stop(); self.right.stop(); self.cmd[:] = 0


class MockHardware:
    """Fake robot for testing on a laptop: the simulator plays the real world."""

    def __init__(self, arena, seed=None):
        from sim.env import BatchEnv
        self.env = BatchEnv(1)
        sc = {"segments": arena["segments"], "start": np.array(arena["home"], float),
              "goal": np.array(arena["home"][:2], float)}
        self.env.reset([sc], np.random.default_rng(seed), randomize=True)
        self.env.observe()
        self.moved = False

    def read_rays(self):
        return self.env.last_rays[0]

    def read_motion(self):
        if not self.moved:                 # nothing happened since the last reading
            return np.zeros(2), 0.0, 0.0
        self.moved = False
        return self.env.meas_speed[0].copy(), float(self.env.meas_gyro[0]), C.DT

    def set_wheels(self, left, right):
        self.env.done[:] = False        # the mock never "finishes" on its own
        self.env.steps = 0
        self.env.step(np.array([[left, right]]))
        self.moved = True

    def crashed(self):
        return bool(self.env.crashed[0])

    def true_pose(self):
        return self.env.pose[0]

    def stop(self):
        self.env.wheel[:] = 0
