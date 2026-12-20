"""Our own command-understanding model, built from scratch with numpy.

Step 1  turn a sentence into numbers (TF-IDF of words, word pairs and
        3-letter pieces, so typos and new words still partly match)
Step 2  a softmax classifier (one-layer neural network) picks the intent
Step 3  simple rules pull out the details (which colours, in what order)
"""
import json
import re
import numpy as np

COLOR_WORDS = {
    "red": "red", "laal": "red", "lal": "red",
    "blue": "blue", "neela": "blue", "nila": "blue",
    "green": "green", "hara": "green", "hra": "green",
}

_word_re = re.compile(r"[a-z']+")


def tokenize(text):
    return _word_re.findall(text.lower())


def features(text):
    words = tokenize(text)
    feats = [f"w:{w}" for w in words]
    feats += [f"b:{a}_{b}" for a, b in zip(words, words[1:])]
    for w in words:
        padded = f"<{w}>"
        feats += [f"c:{padded[i:i + 3]}" for i in range(len(padded) - 2)]
    return feats


class IntentModel:
    def __init__(self):
        self.vocab, self.idf, self.W, self.b, self.labels = {}, None, None, None, []

    # ---------------------------------------------------------------- vectors
    def _vectorize(self, texts):
        X = np.zeros((len(texts), len(self.vocab)), np.float32)
        for i, t in enumerate(texts):
            for f in features(t):
                j = self.vocab.get(f)
                if j is not None:
                    X[i, j] += 1
        X = np.log1p(X) * self.idf
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        return X

    # --------------------------------------------------------------- training
    def fit(self, texts, labels, epochs=400, lr=0.05, l2=1e-4, min_count=2):
        counts, doc_freq = {}, {}
        for t in texts:
            fs = features(t)
            for f in fs:
                counts[f] = counts.get(f, 0) + 1
            for f in set(fs):
                doc_freq[f] = doc_freq.get(f, 0) + 1
        keep = sorted(f for f, c in counts.items() if c >= min_count)
        self.vocab = {f: i for i, f in enumerate(keep)}
        n = len(texts)
        self.idf = np.array([np.log((1 + n) / (1 + doc_freq[f])) + 1 for f in keep], np.float32)
        self.labels = sorted(set(labels))
        y = np.array([self.labels.index(l) for l in labels])
        X = self._vectorize(texts)
        K, D = len(self.labels), X.shape[1]
        Y = np.eye(K, dtype=np.float32)[y]
        self.W = np.zeros((D, K), np.float32)
        self.b = np.zeros(K, np.float32)
        mW, vW = np.zeros_like(self.W), np.zeros_like(self.W)   # Adam optimiser
        mb, vb = np.zeros_like(self.b), np.zeros_like(self.b)
        for ep in range(epochs):
            P = self._softmax(X @ self.W + self.b)
            G = (P - Y) / n
            gW, gb = X.T @ G + l2 * self.W, G.sum(0)
            t = ep + 1
            mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW ** 2
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb ** 2
            c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
            self.W -= lr * (mW / c1) / (np.sqrt(vW / c2) + 1e-8)
            self.b -= lr * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
            if ep % 100 == 0 or ep == epochs - 1:
                loss = -np.log(P[np.arange(n), y] + 1e-9).mean()
                print(f"  epoch {ep:3d}  loss {loss:.4f}")
        return self

    @staticmethod
    def _softmax(z):
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    # -------------------------------------------------------------- inference
    def predict_proba(self, texts):
        return self._softmax(self._vectorize(texts) @ self.W + self.b)

    def parse(self, text, min_confidence=0.45):
        """Returns e.g. {'intent': 'GO_TO', 'colors': ['red', 'blue'], 'confidence': 0.97}"""
        p = self.predict_proba([text])[0]
        k = int(p.argmax())
        colors = [COLOR_WORDS[w] for w in tokenize(text) if w in COLOR_WORDS]
        intent = self.labels[k] if p[k] >= min_confidence else "UNKNOWN"
        return {"intent": intent, "colors": colors, "confidence": float(p[k])}

    # ----------------------------------------------------------- save / load
    def save(self, path):
        np.savez(path, W=self.W, b=self.b, idf=self.idf)
        with open(str(path).replace(".npz", ".json"), "w") as f:
            json.dump({"vocab": self.vocab, "labels": self.labels}, f)

    @classmethod
    def load(cls, path):
        m = cls()
        d = np.load(path)
        m.W, m.b, m.idf = d["W"], d["b"], d["idf"]
        with open(str(path).replace(".npz", ".json")) as f:
            meta = json.load(f)
        m.vocab, m.labels = meta["vocab"], meta["labels"]
        return m
