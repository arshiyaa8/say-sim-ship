"""Turns an understood command into a list of places to drive to."""
import json
import re
import numpy as np

from sim.env import box_segments, room_segments


def load_arena(path="arena.json"):
    with open(path) as f:
        a = json.load(f)
    boxes = [(*o["center"], *o["size"]) for o in a["obstacles"]]
    segs = room_segments(a["size"])
    for b in boxes:
        segs += box_segments(*b)
    a["boxes"] = boxes
    a["segments"] = np.array(segs, dtype=np.float64)
    return a


def _free(arena, x, y, margin=0.3):
    if not (margin < x < arena["size"] - margin and margin < y < arena["size"] - margin):
        return False
    return not any(abs(x - cx) < w / 2 + margin and abs(y - cy) < h / 2 + margin
                   for cx, cy, w, h in arena["boxes"])


def plan(parsed, arena, rng=None):
    """Returns (goals, message). goals is a list of (label, [x, y])."""
    rng = rng or np.random.default_rng()
    intent, colors = parsed["intent"], parsed["colors"]
    T = arena["targets"]
    colors = [c for c in colors if c in T]

    if intent == "UNKNOWN":
        return [], "Sorry, I did not understand. Try: 'go to the red box'."
    if intent == "STOP":
        return [], "Stopping."
    if intent == "RETURN_HOME":
        return [("home", arena["home"][:2])], "Going home."
    if intent == "GO_TO":
        if not colors:
            return [], f"Which one? I know: {', '.join(T)}."
        return [(c, T[c]) for c in colors], "Going to " + " then ".join(colors) + "."
    if intent == "PATROL":
        route = colors if len(colors) >= 2 else list(T)
        laps = 2
        return [(c, T[c]) for _ in range(laps) for c in route], \
            f"Patrolling {' -> '.join(route)} ({laps} laps)."
    if intent == "EXPLORE":
        pts = []
        while len(pts) < 5:
            x, y = rng.uniform(0, arena["size"], 2)
            if _free(arena, x, y):
                pts.append((f"spot {len(pts) + 1}", [x, y]))
        return pts, "Exploring 5 random spots."
    return [], "Nothing to do."


_SPLIT = re.compile(r"\b(?:and then|then|after that|phir|uske baad|aur phir)\b")


def plan_text(nlu, text, arena, rng=None):
    """Understands longer commands like 'go to red, then come back home'
    by splitting them into parts and planning each part."""
    parts = [p.strip(" ,.") for p in _SPLIT.split(text.lower()) if p.strip(" ,.")]
    whole = nlu.parse(text)
    if len(parts) <= 1:
        goals, msg = plan(whole, arena, rng)
        return whole, goals, msg
    goals, msgs, last = [], [], "GO_TO"
    for part in parts:
        parsed = nlu.parse(part)
        if parsed["colors"] and parsed["intent"] in ("UNKNOWN", "EXPLORE", "RETURN_HOME"):
            if not re.search(r"\b(home|base|back|wapas|ghar|start)\b", part):
                parsed["intent"] = "GO_TO"      # "... then the blue one"
        if parsed["intent"] == "UNKNOWN":
            parsed["intent"] = last if parsed["colors"] else "UNKNOWN"
        if parsed["intent"] == "STOP":
            if not goals:
                return parsed, [], "Stopping."
            msgs.append("Then stopping.")
            break
        g, m = plan(parsed, arena, rng)
        goals += g
        msgs.append(m)
        last = parsed["intent"]
    return whole, goals, " ".join(msgs)
