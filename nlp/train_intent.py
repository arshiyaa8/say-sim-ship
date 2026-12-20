"""Train the command model.   Run:  python -m nlp.train_intent   (a few seconds)"""
import numpy as np
from nlp.dataset import generate, HELD_OUT
from nlp.intent_model import IntentModel

OUT = "models/intent_model.npz"


def main():
    data = generate()
    split = int(0.8 * len(data))
    train, test = data[:split], data[split:]
    print(f"{len(train)} training sentences, {len(test)} test sentences")
    model = IntentModel().fit([t for t, _ in train], [l for _, l in train])

    pred = [model.parse(t)["intent"] for t, _ in test]
    acc = np.mean([p == l for p, (_, l) in zip(pred, test)])
    print(f"accuracy on generated test sentences: {acc:.1%}")

    print("\nhand-written sentences the model never saw:")
    right = 0
    for text, label in HELD_OUT:
        r = model.parse(text)
        ok = r["intent"] == label
        right += ok
        print(f"  {'OK ' if ok else 'XX '} {text!r:55} -> {r['intent']:12} {r['colors']} ({r['confidence']:.2f})")
    print(f"held-out accuracy: {right}/{len(HELD_OUT)}")
    model.save(OUT)
    print(f"saved to {OUT}")


if __name__ == "__main__":
    main()
