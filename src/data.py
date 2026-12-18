"""Instance generator for PCP-TPO (Personalized Competitive-Programming Training-Path Optimization)."""
import numpy as np
from dataclasses import dataclass, field

TOPICS = ["AR", "NT", "SB", "BG", "DS", "DP1", "DP2"]
TOPIC_W = {"AR": 10.0, "NT": 10.0, "SB": 12.0, "BG": 12.0, "DS": 14.0, "DP1": 15.0, "DP2": 18.0}
TOPIC_Q = {"AR": 2, "NT": 2, "SB": 2, "BG": 2, "DS": 2, "DP1": 2, "DP2": 1}
# topic order rank (pedagogical axis) used for cross-topic prerequisite edges
TOPIC_RANK = {k: i for i, k in enumerate(TOPICS)}


@dataclass
class Instance:
    name: str
    S: int
    P: int
    K: int
    T: int
    topic: np.ndarray          # k(p)
    d: np.ndarray              # difficulty
    r: np.ndarray              # teacher review minutes
    base: np.ndarray           # base hours
    E: list                    # prerequisite edges (u,v)
    ell: np.ndarray            # S x K initial skill
    h: np.ndarray              # S x P mastered
    B: np.ndarray              # S x T self-study hours
    R: np.ndarray              # T teacher minutes
    q: np.ndarray              # K coverage threshold
    w: np.ndarray              # K coverage weight
    lam: float = 1.0
    Delta: float = 3.0         # initial challenge band
    delta: float = 1.0         # static widening per week (model M1)
    eta: float = 1.0           # dynamic widening per solved problem of same topic (model M2)
    zpd: str = "dynamic"       # "static" (M1) or "dynamic" (M2)
    g: np.ndarray = None       # S x P gain
    tau: np.ndarray = None     # S x P hours
    pid: list = None
    topics: list = None

    def finalize(self):
        gap = self.d[None, :] - self.ell[:, self.topic]
        self.g = np.round(np.maximum(1.0, 10.0 - 1.2 * np.abs(gap - 2.0)), 2)
        self.tau = np.round(self.base[None, :] * np.clip(1.0 + 0.08 * gap, 0.7, 1.5), 2)
        self.g = np.where(self.h == 1, 0.0, self.g)
        self.pred = [[] for _ in range(self.P)]
        self.succ = [[] for _ in range(self.P)]
        for u, v in self.E:
            self.pred[v].append(u)
            self.succ[u].append(v)
        self.Pk = [np.where(self.topic == k)[0] for k in range(self.K)]
        return self


def _gen_dag(rng, topic, d, K, n_intra_extra, n_cross):
    """Intra-topic chains + extra intra edges + cross-topic edges, always from lower to higher difficulty/rank."""
    P = len(topic)
    E = set()
    for k in range(K):
        ps = [p for p in range(P) if topic[p] == k]
        ps.sort(key=lambda p: (d[p], p))
        # spanning structure: each problem (except the first two) gets one predecessor among earlier ones
        for i in range(2, len(ps)):
            j = rng.integers(max(0, i - 3), i)
            E.add((ps[j], ps[i]))
    intra = list(E)
    tries = 0
    while len(E) < len(intra) + n_intra_extra and tries < 10000:
        tries += 1
        k = rng.integers(K)
        ps = sorted([p for p in range(P) if topic[p] == k], key=lambda p: (d[p], p))
        i = rng.integers(2, len(ps)); j = rng.integers(0, i)
        E.add((ps[j], ps[i]))
    n_in = len(E)
    tries = 0
    while len(E) < n_in + n_cross and tries < 10000:
        tries += 1
        u = rng.integers(P); v = rng.integers(P)
        if topic[u] < topic[v] and d[u] < d[v] and d[u] <= 5:
            E.add((int(u), int(v)))
    return sorted(E)


def depth_of(P, E):
    pred = [[] for _ in range(P)]
    for u, v in E:
        pred[v].append(u)
    memo = {}
    def dep(v):
        if v in memo: return memo[v]
        memo[v] = 1 + max([dep(u) for u in pred[v]], default=0)
        return memo[v]
    return max(dep(v) for v in range(P))


def generate(name, S, per_topic, T, seed, K=7, R_mean=150.0, n_intra_extra=None, n_cross=None,
             budget=(5.0, 8.0)):
    rng = np.random.default_rng(seed)
    P = K * per_topic
    topic = np.repeat(np.arange(K), per_topic)
    d = np.zeros(P, dtype=float)
    for k in range(K):
        lo = 2 + min(k, 3) * 0.5
        vals = np.sort(rng.integers(int(lo), 10, size=per_topic))
        vals[0] = max(2, min(vals[0], 3)); d[topic == k] = vals
    r = rng.choice([15, 20, 25, 30, 35, 40], size=P, p=[.15, .25, .2, .2, .12, .08]).astype(float)
    base = np.round(0.8 + (d - 2) / 7 * 2.2 + rng.uniform(-0.3, 0.5, size=P), 1)
    base = np.clip(base, 0.8, 3.5)
    if n_intra_extra is None: n_intra_extra = max(1, int(0.12 * P))
    if n_cross is None: n_cross = max(2, int(0.36 * P))
    E = _gen_dag(rng, topic, d, K, n_intra_extra, n_cross)
    # students: 4 profile groups
    groups = rng.permutation(np.arange(S) % 4)
    ell = np.zeros((S, K))
    for s in range(S):
        gtype = groups[s]
        if gtype == 0:   ell[s] = rng.integers(4, 7, K)       # core, all-round
        elif gtype == 1:                                      # lopsided
            ell[s] = rng.integers(2, 4, K); strong = rng.choice(K, 3, replace=False); ell[s, strong] = rng.integers(5, 7, 3)
        elif gtype == 2: ell[s] = rng.integers(3, 5, K)       # balanced fair
        else:            ell[s] = rng.integers(2, 3, K)       # newcomer
    ell = np.clip(ell, 2, 6)
    # mastery: problems with d <= ell-1 in topic, then closed downward over prerequisites
    pred = [[] for _ in range(P)]
    for u, v in E: pred[v].append(u)
    h = np.zeros((S, P), dtype=int)
    for s in range(S):
        for p in range(P):
            if d[p] <= ell[s, topic[p]] - 1 and rng.random() < 0.85:
                h[s, p] = 1
        # downward closure: if mastered v, all ancestors mastered
        changed = True
        while changed:
            changed = False
            for u, v in E:
                if h[s, v] == 1 and h[s, u] == 0:
                    h[s, u] = 1; changed = True
    B = np.round(rng.uniform(*budget, size=(S, 1)) + np.linspace(0, 1.0, T)[None, :], 1)
    R = np.round(np.linspace(R_mean * 0.9, R_mean * 1.1, T) / 15) * 15
    inst = Instance(name, S, P, K, T, topic, d, r, base, E, ell, h, B, R,
                    np.array([TOPIC_Q[k] for k in TOPICS[:K]], float),
                    np.array([TOPIC_W[k] for k in TOPICS[:K]], float))
    inst.pid = [f"{TOPICS[topic[p]]}{(p % per_topic) + 1:02d}" for p in range(P)]
    inst.topics = TOPICS[:K]
    return inst.finalize()


def toy():
    """Numerical example of Section 2.2 (2 students, 5 problems, 2 weeks)."""
    topic = np.array([0, 0, 1, 1, 0])
    d = np.array([3, 6, 3, 6, 5], float)
    r = np.array([20, 30, 20, 30, 25], float)
    E = [(0, 1), (2, 3)]
    ell = np.array([[4, 2], [2, 4]], float)
    h = np.array([[1, 0, 0, 0, 0], [0, 0, 1, 0, 0]])
    B = np.array([[4.0, 5.0], [4.0, 5.0]])
    R = np.array([45.0, 60.0])
    inst = Instance("Toy", 2, 5, 2, 2, topic, d, r, np.zeros(5), E, ell, h, B, R,
                    np.array([1, 1.0]), np.array([5, 5.0]))
    inst.finalize()
    inst.g = np.array([[0, 9, 6, 10, 5], [6, 10, 0, 9, 5]], float)
    inst.tau = np.array([[0, 2.5, 2.0, 2.5, 2.0], [2.0, 2.5, 0, 2.5, 2.0]])
    inst.pid = ["P1", "P2", "P3", "P4", "P5"]; inst.topics = ["SB", "DP1"]
    return inst


def suite(seed0=2027):
    return {
        "Small":  generate("Small", 5, 4, 4, seed0 + 1, R_mean=90),     # 28 problems
        "Medium": generate("Medium", 10, 8, 5, seed0 + 2, R_mean=120),  # 56 problems
        "Real-7T": generate("Real-7T", 12, 10, 6, seed0 + 3, R_mean=150),  # 70 problems
        "Large":  generate("Large", 30, 20, 6, seed0 + 4, R_mean=210),  # 140 problems
        "XLarge": generate("XLarge", 40, 40, 8, seed0 + 5, R_mean=300),  # 280 problems
    }


if __name__ == "__main__":
    for n, I in suite().items():
        print(n, I.S, I.P, I.T, len(I.E), "depth", depth_of(I.P, I.E), "mastered", int(I.h.sum()),
              "R", I.R, "Bmean", I.B.mean().round(2))
