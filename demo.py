"""Type a command -> our own language model understands it -> our own trained
driving model drives the robot in the virtual room -> a GIF is saved.

Examples:
    python demo.py "go to the red box then the blue box"
    python demo.py "laal aur neela ke beech patrol karo"
    python demo.py                      (keeps asking you for commands)
    python demo.py "go to green" --perfect   (turn off sensor noise / motor errors)
"""
import argparse
import os
import numpy as np

from core import config as C
from core.policy import Policy
from core.safety import safety_filter
from nlp.intent_model import IntentModel
from brain.planner import load_arena, plan_text
from brain.pathfinder import find_route
from sim.env import BatchEnv


class SimRobot:
    """One simulated robot that keeps its position between commands."""

    def __init__(self, arena, randomize=True, seed=None):
        self.arena = arena
        self.rng = np.random.default_rng(seed)
        self.env = BatchEnv(1)
        sc = {"segments": arena["segments"], "start": np.array(arena["home"], float),
              "goal": np.array(arena["home"][:2], float)}
        self.obs = self.env.reset([sc], self.rng, randomize)
        self.frames = []

    def drive(self, policy, goals):
        results = []
        for label, xy in goals:
            # A* plans the route from where the robot BELIEVES it is
            route = find_route(self.arena, self.env.est_pose[0, :2], xy)
            for wp in route:
                self.env.set_goal(np.array(wp, float))
                self.obs = self.env.observe()
                for _ in range(C.MAX_STEPS):
                    act = safety_filter(self.env.last_rays, policy.act(self.obs))
                    self.obs, _, done = self.env.step(act)
                    self.frames.append((self.env.pose[0].copy(), self.env.est_pose[0].copy(),
                                        self.env.last_rays[0].copy(), label, np.array(wp)))
                    if done[0]:
                        break
                if self.env.crashed[0] or self.env.steps >= C.MAX_STEPS:
                    break
            if self.env.crashed[0]:
                results.append((label, "crashed"))
                break
            off = np.hypot(*(np.array(xy) - self.env.pose[0, :2])) * 100
            if self.env.success[0]:
                results.append((label, f"reached (real position {off:.0f} cm from the spot)"))
            elif self.env.steps >= C.MAX_STEPS:
                results.append((label, "timed out"))
            else:
                results.append((label, f"stopped, but odometry drift left it {off:.0f} cm away"))
        return results


def save_gif(arena, all_frames, path, title, every=2):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.patches import Circle, Rectangle

    a = arena
    fig, ax = plt.subplots(figsize=(5, 5.4), dpi=90)
    ax.set_xlim(0, a["size"]); ax.set_ylim(0, a["size"]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    for cx, cy, w, h in a["boxes"]:
        ax.add_patch(Rectangle((cx - w / 2, cy - h / 2), w, h, color="#555"))
    colors = {"red": "#e53935", "blue": "#1e88e5", "green": "#43a047"}
    for name, (x, y) in a["targets"].items():
        ax.add_patch(Rectangle((x - 0.12, y - 0.12), 0.24, 0.24, color=colors[name], alpha=0.8))
    hx, hy = a["home"][:2]
    ax.add_patch(Rectangle((hx - 0.12, hy - 0.12), 0.24, 0.24, fill=False, ls="--", ec="k"))
    ax.text(hx, hy - 0.22, "home", ha="center", fontsize=7)

    body = Circle((0, 0), C.ROBOT_RADIUS, color="#ffb300", zorder=5)
    ghost = Circle((0, 0), C.ROBOT_RADIUS, fill=False, ec="#999", ls=":", zorder=4)
    ax.add_patch(body); ax.add_patch(ghost)
    head, = ax.plot([], [], "k-", lw=2, zorder=6)
    trail, = ax.plot([], [], "-", color="#ffb300", lw=1, alpha=0.7)
    rays = [ax.plot([], [], "-", color="#ff7043", lw=0.6, alpha=0.6)[0] for _ in C.RAY_ANGLES]
    goal_mark, = ax.plot([], [], "kx", ms=10, mew=2)
    status = ax.text(0.02, -0.04, "", transform=ax.transAxes, fontsize=8, va="top")
    frames = all_frames[::every] + [all_frames[-1]] * 8
    path_xy = np.array([f[0][:2] for f in all_frames])

    def draw(i):
        pose, est, r, label, g = frames[i]
        x, y, th = pose
        body.center = (x, y); ghost.center = (est[0], est[1])
        head.set_data([x, x + 0.15 * np.cos(th)], [y, y + 0.15 * np.sin(th)])
        tr = path_xy[:min(len(path_xy), i * every + 1)]
        trail.set_data(tr[:, 0], tr[:, 1])
        for line, ang, d in zip(rays, C.RAY_ANGLES, r):
            line.set_data([x, x + d * np.cos(th + ang)], [y, y + d * np.sin(th + ang)])
        goal_mark.set_data([g[0]], [g[1]])
        status.set_text(f"heading to: {label}   x = next waypoint   dotted = where it THINKS it is")
        return [body, ghost, head, trail, goal_mark, status, *rays]

    FuncAnimation(fig, draw, frames=len(frames), blit=False).save(
        path, writer=PillowWriter(fps=int(1 / C.DT / every * 2)))
    plt.close(fig)


def run_command(text, nlu, policy, robot, out):
    parsed, goals, msg = plan_text(nlu, text, robot.arena, robot.rng)
    print(f"\nyou said : {text}")
    print(f"understood: {parsed['intent']}  colours={parsed['colors']}  "
          f"(confidence {parsed['confidence']:.0%})")
    print(f"robot     : {msg}")
    if not goals:
        return
    start = len(robot.frames)
    results = robot.drive(policy, goals)
    for label, r in results:
        print(f"   - {label}: {r}")
    save_gif(robot.arena, robot.frames[start:], out, f'"{text}"')
    print(f"animation saved to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", help="what the robot should do (leave empty to chat)")
    ap.add_argument("--perfect", action="store_true", help="no sensor noise or motor errors")
    ap.add_argument("--out", default="assets/demo.gif")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    nlu = IntentModel.load("models/intent_model.npz")
    policy = Policy.load("models/nav_policy.npz")
    robot = SimRobot(load_arena(), randomize=not a.perfect, seed=a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    if a.command:
        run_command(a.command, nlu, policy, robot, a.out)
        return
    print("Type a command for the robot (or 'quit'). Each run is saved as a GIF.")
    n = 1
    while True:
        text = input("\n> ").strip()
        if text.lower() in {"quit", "exit", "q"}:
            break
        if text:
            run_command(text, nlu, policy, robot, a.out.replace(".gif", f"_{n}.gif"))
            n += 1


if __name__ == "__main__":
    main()
