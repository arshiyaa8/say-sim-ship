# Say it, Sim it, Ship it 🤖

**Tell a robot what to do in plain English (or Hinglish). It learns to drive in a virtual room and the same brain runs on a real robot car.**

Every bit of AI here is our own: no ChatGPT, no Claude, no PyTorch, no downloaded models.
Everything is written from scratch in Python + numpy.

![demo](assets/demo.gif)

## How it works

```
 "laal aur neela ke beech patrol karo"
              │
              ▼
 ┌─────────────────────────┐   our own text model (TF-IDF + softmax classifier, numpy)
 │ 1. UNDERSTAND           │   -> intent = PATROL, colours = [red, blue]
 └─────────────────────────┘
              ▼
 ┌─────────────────────────┐   A* search on the known map
 │ 2. PLAN THE ROUTE       │   -> a few waypoints around obstacles
 └─────────────────────────┘
              ▼
 ┌─────────────────────────┐   our own neural network, trained by reinforcement
 │ 3. DRIVE                │   learning (Evolution Strategies) in the simulator.
 │    (sim OR real robot)  │   Reads 7 distance sensors + position -> wheel speeds.
 └─────────────────────────┘   A safety reflex turns away if something is too close.
```

**Why it can work on a real robot:** during training, every simulated robot is a bit "broken"
in a random way: weaker motors, a lazy left wheel, noisy sensors, encoders that are slightly off,
a drifting gyro. This is called **domain randomization**. The model learns to drive well even
when things aren't perfect, which is how real life is.

## Results (from `python -m learn.evaluate`, 300 rooms the model never saw)

| Room | Robot | Success | Crash |
|---|---|---|---|
| empty | perfect | 100% | 0% |
| empty | messy (real-life-like) | 100% | 0% |
| up to 3 obstacles | messy | 93.7% | 5.7% |
| up to 5 obstacles | messy | 90.7% | 8.7% |

That's the neural network **alone**. With the full system (A* route + network + safety reflex)
on the demo map in `arena.json`, 360 trips between home and the 3 targets with a messy robot:
**95% reach the target, about 4% crash** (the rest stop a bit off because of odometry drift).
The robot program itself (`hardware/pi_robot.py --mock`) finished 95% of 40 full tours home → green → red → blue.

Command model: 100% on generated test sentences and 13/14 on hand-written sentences it never saw
(it still gets *"don't go anywhere"* wrong; add more examples in `nlp/dataset.py` to fix it).

## Run it on your laptop (step by step)

You need Python 3.10 or newer.

1. Open a terminal (on Windows: press the Windows key, type `cmd`, press Enter).
2. Download the code:
   ```
   git clone https://github.com/arshiyaa8/say-sim-ship.git
   cd say-sim-ship
   ```
3. Install the 3 libraries it needs:
   ```
   pip install -r requirements.txt
   ```
4. Give the robot a command:
   ```
   python demo.py "go to the red box then the blue box"
   ```
   It prints what it understood and saves an animation to `assets/demo.gif`. Open that file to watch.
5. Or chat with it, one command at a time:
   ```
   python demo.py
   ```

**Things you can say:** "go to the green box", "pehle hara phir laal", "patrol between red and blue",
"explore the room", "come back home", "ruk jao", "go to red then come back home".

## Train the brains yourself

The trained models are already in `models/`, but you can retrain them from zero:

```
python -m nlp.train_intent     # command model, about 1 second
python -m learn.train          # driving model, about 10-15 minutes on a laptop
python -m learn.evaluate       # test it
```

## Run on a real robot

See **[hardware/WIRING.md](hardware/WIRING.md)** for the parts list (about ₹6,000 + a Raspberry Pi),
wiring and calibration. Then on the Pi:

```
python -m hardware.pi_robot
```

Test the exact same robot program on your laptop with fake hardware first:

```
python -m hardware.pi_robot --mock "go to the green box then come back home"
```

## Project map

| Folder | What's inside |
|---|---|
| `core/` | settings, our numpy neural network, sensor-to-input conversion, odometry (shared by sim and robot) |
| `sim/env.py` | the virtual environment: physics, 7 distance sensors, crashes, domain randomization |
| `learn/` | reinforcement learning trainer (Evolution Strategies) and evaluation |
| `nlp/` | sentence generator + our own command-understanding model |
| `brain/` | turns a command into goals, A* route planner |
| `hardware/` | Raspberry Pi code (motors, encoders, gyro, sensors) + wiring guide |
| `arena.json` | the map: size, home, coloured targets, obstacles (measure your real room!) |
| `demo.py` | type a command, watch the robot in the sim |

## Honest limits

- The robot only knows where it is from wheel encoders and a gyro, so it slowly drifts.
  The demo shows this: the dotted circle is where the robot *thinks* it is.
- It needs a map of the room (`arena.json`). New obstacles it can see are dodged, but it can't plan around them.
- The command model knows 5 kinds of command and 3 colours. Adding more takes a few lines in `nlp/dataset.py`.
- Sim-to-real is never perfect. Expect to tune `hardware/drivers.py` and maybe retrain with wider randomization.

## Ideas for next steps

- Train a walking robot or a robot arm instead of a car (same ES trainer, new `sim/` environment)
- Add a camera and train a small model to find the coloured targets, so no map is needed
- Let it learn new words from you live ("this is the kitchen")
