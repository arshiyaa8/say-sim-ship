"""Generates training sentences for our command model (English + Hinglish).

We do not download any data: we write sentence patterns ourselves and fill
them with words, which gives a few thousand different example commands.
Add your own patterns here to teach the robot new ways of speaking.
"""
import random

INTENTS = ["GO_TO", "PATROL", "RETURN_HOME", "EXPLORE", "STOP"]

COLORS = ["red", "blue", "green", "laal", "neela", "hara"]
THINGS = ["box", "block", "cube", "one", "target", "", "dabba", "wala box"]
POLITE = ["", "please", "can you", "could you please", "hey robot", "robot", "bhai", "jaldi se"]
GO = ["go to", "drive to", "move to", "head to", "reach", "navigate to", "take me to",
      "get to", "run to", "go near", "approach", "find"]
ARTICLE = ["the", "", "that"]

TEMPLATES = {
    "GO_TO": [
        "{p} {go} {a} {c} {t}",
        "{p} {go} {a} {c} {t} and stop there",
        "{p} {go} {a} {c} {t} then {go} {a} {c2} {t}",
        "first {go} {a} {c} {t} then the {c2} {t}",
        "{c} {t} pe jao",
        "{c} {t} ke paas jao",
        "{p} {c} {t} tak chalo",
        "pehle {c} {t} phir {c2} {t} pe jao",
        "i want you at {a} {c} {t}",
        "{c} {t} please",
        "can you reach {a} {c} {t} without hitting anything",
    ],
    "PATROL": [
        "{p} patrol between {a} {c} {t} and {a} {c2} {t}",
        "{p} keep going between {c} and {c2}",
        "{p} go back and forth between {a} {c} {t} and {a} {c2} {t}",
        "{p} guard the {c} and {c2} {t}",
        "{c} aur {c2} ke beech patrol karo",
        "{c} aur {c2} ke beech chakkar lagao",
        "{p} loop between {c} {t} and {c2} {t}",
        "{p} do rounds between the {c} and the {c2}",
        "{p} patrol the room",
        "{p} keep patrolling",
    ],
    "RETURN_HOME": [
        "{p} go home", "{p} come back", "{p} return to base", "{p} return home",
        "{p} come back to the start", "{p} go back to where you started",
        "{p} go to the charging station", "{p} back to base", "wapas aao", "ghar jao",
        "{p} wapas start pe aao", "{p} come here", "{p} mission over come back",
        "{p} head back home", "{p} go back to the dock",
    ],
    "EXPLORE": [
        "{p} explore the room", "{p} look around", "{p} wander around",
        "{p} roam around the area", "{p} explore", "{p} go anywhere", "{p} move around randomly",
        "{p} map the room", "{p} check the whole room", "ghoom lo", "{p} idhar udhar ghoomo",
        "{p} pura room dekho", "{p} scout the area", "{p} take a tour of the room",
        "{p} explore without crashing", "{p} just wander", "{p} roam freely",
    ],
    "STOP": [
        "{p} stop", "{p} halt", "{p} freeze", "{p} stay there", "{p} don't move",
        "{p} wait", "{p} stop right now", "ruko", "ruk jao", "{p} bas karo",
        "{p} pause", "{p} stand still", "{p} cancel", "{p} emergency stop", "{p} hold on",
        "{p} stop moving", "{p} do not move", "{p} don't move at all", "{p} stay where you are",
    ],
}


def _fill(t, rng):
    c, c2 = rng.sample(COLORS, 2)
    s = t.format(p=rng.choice(POLITE), go=rng.choice(GO), a=rng.choice(ARTICLE),
                 c=c, c2=c2, t=rng.choice(THINGS))
    s = " ".join(s.split())
    if rng.random() < 0.15:
        s = s.capitalize()
    if rng.random() < 0.2:
        s += rng.choice(["!", ".", "?", " now", " fast", " slowly"])
    return s


def generate(per_intent=600, seed=0):
    rng = random.Random(seed)
    data = []
    for intent, temps in TEMPLATES.items():
        for _ in range(per_intent):
            data.append((_fill(rng.choice(temps), rng), intent))
    rng.shuffle(data)
    return data


# Sentences written by hand, NOT made from the patterns above.
# Used only to test whether the model understands new phrasings.
HELD_OUT = [
    ("yo robot hit up the red box", "GO_TO"),
    ("make your way over to the green cube", "GO_TO"),
    ("blue wale ke paas chale jao", "GO_TO"),
    ("visit the red box and then the green one", "GO_TO"),
    ("keep moving between blue and red until i say stop", "PATROL"),
    ("do a patrol of red and green", "PATROL"),
    ("ok we're done, come back home", "RETURN_HOME"),
    ("return to where you began", "RETURN_HOME"),
    ("wapas base pe aa jao", "RETURN_HOME"),
    ("just roam and look at stuff", "EXPLORE"),
    ("go explore the whole place", "EXPLORE"),
    ("stop stop stop", "STOP"),
    ("ruk ja bhai", "STOP"),
    ("don't go anywhere", "STOP"),
]
