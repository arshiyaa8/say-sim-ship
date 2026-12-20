"""The program that runs ON the real robot (Raspberry Pi).

It uses the exact same trained model files as the simulator: models/nav_policy.npz
and models/intent_model.npz. Nothing is re-written for hardware - the model is
simply copied onto the robot.

On the Pi:     python -m hardware.pi_robot
On a laptop:   python -m hardware.pi_robot --mock      (fake hardware, for testing)
One command:   python -m hardware.pi_robot --mock "go to the red box"
"""
import argparse
import numpy as np

from core import config as C
from core.obs import make_observation
from core.odometry import Odometry
from core.policy import Policy
from core.safety import safety_filter
from nlp.intent_model import IntentModel
from brain.planner import load_arena, plan_text
from brain.pathfinder import find_route

SAFETY_DISTANCE = 0.06   # emergency brake if something is closer than 6 cm in front


def drive_to(hw, odo, policy, goal, label):
    goal = np.array([goal], float)
    for step in range(C.MAX_STEPS):
        rays = hw.read_rays()
        speeds, gyro, dt = hw.read_motion()
        pose = odo.update(speeds, gyro, dt)
        if np.hypot(*(goal[0] - pose[:2])) < C.GOAL_TOLERANCE:
            hw.stop()
            return "reached"
        if rays[len(rays) // 2] < SAFETY_DISTANCE:     # the straight-ahead sensor
            hw.stop()
            return "blocked (safety stop)"
        obs = make_observation(rays[None], pose[None], goal, speeds[None])
        left, right = safety_filter(rays[None], policy.act(obs))[0]
        hw.set_wheels(left, right)
        if getattr(hw, "crashed", lambda: False)():
            hw.stop()
            return "crashed"
    hw.stop()
    return "timed out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?")
    ap.add_argument("--mock", action="store_true", help="use the simulator instead of real parts")
    a = ap.parse_args()

    arena = load_arena()
    policy = Policy.load("models/nav_policy.npz")
    nlu = IntentModel.load("models/intent_model.npz")
    if a.mock:
        from hardware.drivers import MockHardware
        hw = MockHardware(arena)
    else:
        from hardware.drivers import RealHardware
        hw = RealHardware()
    odo = Odometry(*arena["home"])   # put the robot on "home", facing along +x
    print("Robot ready. Put it on the home square facing right (+x).")

    def handle(text):
        parsed, goals, msg = plan_text(nlu, text, arena)
        print(f"understood {parsed['intent']} {parsed['colors']} -> {msg}")
        for label, xy in goals:
            for wp in find_route(arena, odo.pose[0, :2], xy):
                r = drive_to(hw, odo, policy, wp, label)
                if r != "reached":
                    break
            extra = ""
            if a.mock:
                err = np.hypot(*(hw.true_pose()[:2] - odo.pose[0, :2]))
                extra = f"  (odometry error {err * 100:.0f} cm)"
            print(f"   {label}: {r}{extra}")
            if r != "reached":
                break
        hw.stop()

    try:
        if a.command:
            handle(a.command)
        else:
            while True:
                text = input("> ").strip()
                if text in {"quit", "exit", "q"}:
                    break
                if text:
                    handle(text)
    finally:
        hw.stop()


if __name__ == "__main__":
    main()
