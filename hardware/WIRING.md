# Building the real robot

Everything here is cheap and easy to find in India (Robu.in, Robocraze, local electronics shops).
Rough total: ₹5,500–7,500, plus a Raspberry Pi.

## Parts list

| Part | How many | Why |
|---|---|---|
| Raspberry Pi 4 or 5 (or Pi Zero 2 W) + SD card | 1 | the robot's computer, runs our model |
| 2WD robot car chassis with 2 DC gear motors | 1 | the body and wheels |
| L298N motor driver | 1 | lets the Pi control motor speed |
| Speed encoder discs + LM393 slot sensors (or motors with built-in encoders) | 2 | measures how far each wheel turned |
| VL53L0X time-of-flight distance sensor | 7 | the robot's "eyes" (same 7 rays as in the sim) |
| MPU6050 gyro module | 1 | measures turning, keeps the heading accurate |
| 2S Li-ion battery pack (7.4 V) + holder | 1 | powers the motors |
| 5 V power bank or buck converter | 1 | powers the Pi |
| Jumper wires, small breadboard | some | connections |

## Sensor placement

Mount the 7 distance sensors around the front half, facing **-90°, -60°, -30°, 0°, +30°, +60°, +90°**
(0° is straight ahead, positive is to the LEFT, ±90° look straight out to the sides). Tilt them slightly upward so they don't see the floor.
Measure the distance from the robot's centre to the front of the sensors and put it in
`SENSOR_OFFSET` in `hardware/drivers.py`.

## Wiring (BCM pin numbers; change them at the top of `hardware/drivers.py`)

**L298N motor driver**
- IN1 → GPIO17, IN2 → GPIO27, ENA → GPIO12 (left motor)
- IN3 → GPIO23, IN4 → GPIO24, ENB → GPIO13 (right motor)
- Remove the ENA/ENB jumpers so the Pi can control speed
- 12V pin → battery +, GND → battery − AND a Pi GND pin (the grounds must be shared)

**Encoders**
- Left encoder OUT → GPIO5, right encoder OUT → GPIO6, VCC → 3.3 V, GND → GND

**I²C bus (all 7 VL53L0X + MPU6050 share it)**
- SDA → GPIO2, SCL → GPIO3, VCC → 3.3 V, GND → GND

**VL53L0X XSHUT pins** (needed so each sensor gets its own address)
- sensor at -90° → GPIO4, -60° → GPIO16, -30° → GPIO20, 0° → GPIO21, +30° → GPIO26, +60° → GPIO19, +90° → GPIO25

## Software on the Pi

```bash
sudo raspi-config        # Interface Options -> I2C -> Enable, then reboot
git clone https://github.com/arshiyaa8/say-sim-ship.git
cd say-sim-ship
pip install -r requirements.txt -r hardware/requirements-pi.txt
python -m hardware.pi_robot
```

## Before the first run (calibration)

1. Set `WHEEL_DIAMETER` and `TICKS_PER_REV` in `hardware/drivers.py` for your wheels.
2. Lift the robot off the ground and run it. If a wheel spins backwards, swap that motor's two wires.
3. Measure your floor area and update `arena.json` (size, home, coloured paper targets, obstacles).
4. Put the robot on the home square, facing +x (right, along the bottom edge), and give it a command.

## Honest limits

- The robot only knows where it is from its wheels and gyro, so it drifts a little over time
  (in the sim test this is a few cm per goal). Bring it home and restart now and then.
- It only knows the obstacles its 7 sensors can see. Very thin chair legs can be missed.
- Big real-life differences from the sim (very slippery floor, very weak battery) can make it
  worse. If that happens, widen the randomization ranges in `sim/env.py` and retrain.
