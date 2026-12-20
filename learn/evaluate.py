"""Test the trained driving model in 300 random rooms it has never seen.

Run:  python -m learn.evaluate
"""
import numpy as np
from core.policy import Policy
from sim.env import random_scenario
from learn.train import rollout_population


def main(path="models/nav_policy.npz", n=300):
    p = Policy.load(path)
    print(f"{'obstacles':>10} | {'sim mode':<28} | success | crash | gave up")
    for max_obs in (0, 3, 5):
        for randomize, name in ((False, "perfect robot"), (True, "messy robot (real-life-like)")):
            rng = np.random.default_rng(999)
            rooms = [random_scenario(rng, max_obstacles=max_obs) for _ in range(n)]
            _, s, c = rollout_population(p, p.theta[None], rooms, rng, randomize)
            s, c = s.mean(), c.mean()
            print(f"{'up to ' + str(max_obs):>10} | {name:<28} | {s:6.1%} | {c:5.1%} | {max(0.0, 1 - s - c):6.1%}")


if __name__ == "__main__":
    main()
