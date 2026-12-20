"""Train the robot's driving brain inside the simulator.

Method: Evolution Strategies (ES), our own implementation in numpy.
Every generation we make many slightly-changed copies of the network,
let each copy drive in the same random rooms, and move the network
towards the copies that drove best. Repeat a few hundred times.

Run:  python -m learn.train            (about 5-15 minutes on a laptop)
      python -m learn.train --quick    (1-2 minute smoke test)
"""
import argparse
import time
import numpy as np

from core import config as C
from core.policy import Policy
from sim.env import BatchEnv, random_scenario


def rollout_population(policy, thetas, scenarios, rng, randomize=True):
    """Each of the P networks drives in each of the K rooms. Returns (P, K) returns
    and (P, K) success flags."""
    P, K = len(thetas), len(scenarios)
    env = BatchEnv(P * K)
    obs = env.reset([scenarios[k] for _ in range(P) for k in range(K)], rng, randomize)
    total = np.zeros(P * K)
    for _ in range(C.MAX_STEPS):
        act = policy.act_population(obs.reshape(P, K, -1), thetas).reshape(P * K, 2)
        obs, r, done = env.step(act)
        total += r
        if done.all():
            break
    return total.reshape(P, K), env.success.reshape(P, K), env.crashed.reshape(P, K)


def evaluate(policy, n=200, seed=123, randomize=True):
    rng = np.random.default_rng(seed)
    scen = [random_scenario(rng) for _ in range(n)]
    ret, succ, crash = rollout_population(policy, policy.theta[None], scen, rng, randomize)
    return succ.mean(), crash.mean(), ret.mean()


def centered_ranks(x):
    r = np.empty(len(x)); r[x.argsort()] = np.arange(len(x))
    return r / (len(x) - 1) - 0.5


def train(generations=400, pairs=24, rooms=12, sigma=0.05, lr=0.03, seed=0,
          out="models/nav_policy.npz"):
    rng = np.random.default_rng(seed)
    policy = Policy(seed=seed)
    D = policy.num_params
    print(f"network has {D} parameters; population {2 * pairs}, {rooms} rooms per generation")
    m, v = np.zeros(D), np.zeros(D)   # Adam optimiser state
    best = -1.0
    t0 = time.time()
    for g in range(1, generations + 1):
        scen = [random_scenario(rng) for _ in range(rooms)]
        eps = rng.normal(0, 1, (pairs, D)).astype(np.float32)
        thetas = np.concatenate([policy.theta + sigma * eps, policy.theta - sigma * eps])
        ret, succ, _ = rollout_population(policy, thetas, scen, rng)
        fit = centered_ranks(ret.mean(1))
        grad = ((fit[:pairs] - fit[pairs:]) @ eps) / (2 * pairs * sigma)
        grad -= 0.005 * policy.theta                     # keep weights small
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        step = lr * (m / (1 - 0.9 ** g)) / (np.sqrt(v / (1 - 0.999 ** g)) + 1e-8)
        policy.theta = (policy.theta + step).astype(np.float32)

        if g % 20 == 0 or g == generations:
            s, c, r = evaluate(policy, n=100)
            tag = ""
            if s >= best:
                best = s
                policy.save(out, generation=g, success=s)
                tag = "  <- saved"
            print(f"gen {g:4d} | success {s:5.1%} | crashes {c:5.1%} | "
                  f"avg score {r:6.2f} | {time.time() - t0:5.0f}s{tag}", flush=True)
    print(f"done. best success rate {best:.1%}, model saved to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", type=int, default=400)
    ap.add_argument("--quick", action="store_true", help="tiny run just to check it works")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/nav_policy.npz")
    a = ap.parse_args()
    train(generations=40 if a.quick else a.generations, seed=a.seed, out=a.out)
