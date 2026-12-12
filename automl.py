"""Assignment 4: hyperparameter tuning (batch size B, hidden activation) with a Genetic Algorithm and
Bayesian Optimization. Model: 784-128-10 MLP trained with mini-batch SGD; metric: macro-F1."""
import os
import io
import contextlib
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
HW3_DATA = os.path.join(HERE, "..", "RL-HW3", "data", "Assignment3-data")
N_CLASSES = 10
ACTS = ("relu", "sigmoid", "tanh")
B_MIN, B_MAX = 16, 1024
torch.set_num_threads(4)


# data
def prepare_data():
    if all(os.path.exists(os.path.join(DATA_DIR, f)) for f in ["train_X.npy", "train_y.npy", "test_X.npy", "test_y.npy"]):
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    tr = np.load(os.path.join(HW3_DATA, "train_data.npy"), allow_pickle=True)
    te = np.load(os.path.join(HW3_DATA, "test_data.npy"), allow_pickle=True)[0]
    x = np.concatenate([np.asarray(c["images"], np.float32) for c in tr])
    y = np.concatenate([np.asarray(c["labels"], np.int64) for c in tr])
    xt, yt = np.asarray(te["images"], np.float32), np.asarray(te["labels"], np.int64)
    np.save(os.path.join(DATA_DIR, "train_X.npy"), x[y < 10]); np.save(os.path.join(DATA_DIR, "train_y.npy"), y[y < 10])
    np.save(os.path.join(DATA_DIR, "test_X.npy"), xt[yt < 10]); np.save(os.path.join(DATA_DIR, "test_y.npy"), yt[yt < 10])


def preprocess(x):
    return torch.from_numpy((1.0 - x).reshape(len(x), -1).astype(np.float32))


def load_splits(val_frac=0.2, seed=0):
    prepare_data()
    X = np.load(os.path.join(DATA_DIR, "train_X.npy")); y = np.load(os.path.join(DATA_DIR, "train_y.npy"))
    Xt = np.load(os.path.join(DATA_DIR, "test_X.npy")); yt = np.load(os.path.join(DATA_DIR, "test_y.npy"))
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in range(N_CLASSES):                       # stratified: every class keeps 80/20 in both splits
        idx = rng.permutation(np.where(y == c)[0])
        n_va = int(round(val_frac * len(idx)))
        va.append(idx[:n_va]); tr.append(idx[n_va:])
    tr, va = rng.permutation(np.concatenate(tr)), rng.permutation(np.concatenate(va))
    t = lambda a: torch.from_numpy(a.astype(np.int64))
    return dict(xtr=preprocess(X[tr]), ytr=t(y[tr]), xva=preprocess(X[va]), yva=t(y[va]),
                xte=preprocess(Xt), yte=t(yt), idx_tr=tr, idx_va=va)


# metric
def macro_f1(pred, y, n_classes=N_CLASSES):
    cm = torch.bincount(y * n_classes + pred, minlength=n_classes ** 2).view(n_classes, n_classes).double()
    tp = cm.diag(); fp = cm.sum(0) - tp; fn = cm.sum(1) - tp
    denom = 2 * tp + fp + fn
    present = (cm.sum(1) > 0)                         # classes present in y_true (as sklearn's labels=unique(y))
    present |= (cm.sum(0) > 0)
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1), torch.zeros_like(tp))
    return f1[present].mean().item()


# model + training
class MLP(nn.Module):
    def __init__(self, act="relu", hidden=128):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(784, hidden), nn.Linear(hidden, N_CLASSES)
        self.act = {"relu": torch.relu, "sigmoid": torch.sigmoid, "tanh": torch.tanh}[act]

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


@torch.no_grad()
def f1_of(model, x, y):
    return macro_f1(model(x).argmax(1), y)


def train(B, act, xtr, ytr, xva=None, yva=None, lr=0.1, max_epochs=300, patience=10, min_delta=1e-4,
          epochs=None, seed=0, track_train=False):
    B = int(np.clip(int(B), 1, len(ytr)))             
    torch.manual_seed(seed)
    model = MLP(act)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    n = len(ytr)
    g = torch.Generator().manual_seed(seed)
    info = dict(val_f1=[], train_f1=[], diverged=False)
    best, best_ep, best_state, wait = -1.0, 0, None, 0
    for ep in range(epochs if epochs is not None else max_epochs):
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, B):
            b = perm[s:s + B]
            loss = F.cross_entropy(model(xtr[b]), ytr[b])
            if not torch.isfinite(loss):
                info["diverged"] = True; break
            opt.zero_grad(); loss.backward(); opt.step()
        if info["diverged"]:
            break
        if track_train:
            info["train_f1"].append(f1_of(model, xtr, ytr))
        if xva is not None:
            v = f1_of(model, xva, yva); info["val_f1"].append(v)
            if v > best + min_delta:
                best, best_ep, wait = v, ep + 1, 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience and epochs is None:
                    break
    if xva is not None:
        if best_state is not None:
            model.load_state_dict(best_state)
        info.update(best_val_f1=max(best, 0.0), best_epoch=best_ep, epochs_run=len(info["val_f1"]))
    return model, info


class Objective:
    def __init__(self, data, seed=0, memo=None, **kw):
        self.d, self.seed, self.kw = data, seed, kw
        self.memo = {} if memo is None else memo    
        self.cache, self.log = {}, []

    def __call__(self, B, act):
        assert B_MIN <= int(B) <= B_MAX and act in ACTS, (B, act)
        key = (int(B), act)
        mkey = (int(B), act, self.seed, tuple(sorted(self.kw.items())))
        if mkey not in self.memo:
            _, info = train(B, act, self.d["xtr"], self.d["ytr"], self.d["xva"], self.d["yva"], seed=self.seed, **self.kw)
            self.memo[mkey] = (info["best_val_f1"], info["best_epoch"], info["epochs_run"])
        self.cache[key] = self.memo[mkey]
        self.log.append(key)
        return self.cache[key][0]

    def best_so_far(self):
        seen, out, best = set(), [], -np.inf
        for k in self.log:
            if k not in seen:
                seen.add(k); best = max(best, self.cache[k][0]); out.append(best)
        return np.array(out)

    @property
    def n_unique(self):
        return len(self.cache)


# Genetic Algorithm
N_BITS_B, N_BITS_A = 10, 2
N_BITS = N_BITS_B + N_BITS_A


def decode_B(bits):
    v = int("".join(str(int(b)) for b in bits[:N_BITS_B]), 2)
    return int(round(2 ** (4 + 6 * v / (2 ** N_BITS_B - 1))))


def decode(bits):
    a = 2 * int(bits[N_BITS_B]) + int(bits[N_BITS_B + 1])
    return decode_B(bits), (ACTS[a] if a < len(ACTS) else None)


def repair(bits, rng):
    bits = bits.copy()
    while 2 * bits[N_BITS_B] + bits[N_BITS_B + 1] >= len(ACTS):
        bits[N_BITS_B:] = rng.integers(0, 2, N_BITS_A)
    return bits


def roulette(fitness, rng, k=1, scaling="window"):
    f = np.asarray(fitness, float)
    if scaling == "uniform":                          # ablation: no selection pressure at all
        return rng.integers(0, len(f), k)
    ok = np.isfinite(f)
    f = np.where(ok, f, f[ok].min() if ok.any() else 0.0)
    if scaling == "window":
        span = f.max() - f.min()
        f = f - f.min() + (0.1 * span if span > 0 else 1.0)
    f = np.clip(f, 0, None)
    p = f / f.sum() if f.sum() > 0 else np.full(len(f), 1 / len(f))
    cum = np.cumsum(p); cum[-1] = 1.0 
    return np.searchsorted(cum, rng.random(k), side="right")


def one_point_crossover(p1, p2, rng, cut=None):
    c = int(rng.integers(1, len(p1))) if cut is None else cut
    return np.concatenate([p1[:c], p2[c:]]), np.concatenate([p2[:c], p1[c:]]), c


def mutate(bits, rng, pm):
    flip = rng.random(len(bits)) < pm
    return np.where(flip, 1 - bits, bits)


def genetic_algorithm(f, pop_size=12, n_offspring=4, generations=20, pc=0.9, pm=1 / N_BITS, seed=0,
                      scaling="window", verbose=False):
    rng = np.random.default_rng(seed)
    next_id = [0]

    def new(bits, parents=(), gen=0):
        bits = repair(bits.astype(int), rng)
        B, act = decode(bits)
        ind = dict(id=next_id[0], bits=bits, B=B, act=act, age=0, fit=f(B, act), parents=tuple(parents), born=gen)
        next_id[0] += 1
        return ind

    pop = [new(rng.integers(0, 2, N_BITS)) for _ in range(pop_size)]
    hist = [snapshot(pop, 0)]
    for g in range(1, generations + 1):
        fit = [p["fit"] for p in pop]
        kids = []
        while len(kids) < n_offspring:
            i = roulette(fit, rng, 1, scaling)[0]
            j = roulette(fit, rng, 1, scaling)[0]
            for _ in range(10):                       # avoid mating an individual with itself when possible
                if j != i: break
                j = roulette(fit, rng, 1, scaling)[0]
            if rng.random() < pc:
                c1, c2, _ = one_point_crossover(pop[i]["bits"], pop[j]["bits"], rng)
            else:
                c1, c2 = pop[i]["bits"].copy(), pop[j]["bits"].copy()
            for c in (c1, c2)[: n_offspring - len(kids)]:
                kids.append(new(mutate(c, rng, pm), (pop[i]["id"], pop[j]["id"]), g))
        for p in pop:
            p["age"] += 1
        order = sorted(range(len(pop)), key=lambda k: (-pop[k]["age"], pop[k]["fit"]))   # oldest, then worst
        dead = set(order[:n_offspring])
        pop = [p for k, p in enumerate(pop) if k not in dead] + kids
        hist.append(snapshot(pop, g))
        if verbose:
            fs = [p["fit"] for p in pop]
            best = max(pop, key=lambda p: p["fit"])
            print(f"gen {g:2d}  mean {np.mean(fs):.4f}  best {max(fs):.4f}  ({best['B']}, {best['act']})")
    return hist


def snapshot(pop, g):
    return dict(gen=g, pop=[dict(p, bits=p["bits"].copy()) for p in pop])


# Bayesian Optimization
def bayes_opt(f, init_points=5, n_iter=20, seed=0, verbose=2):
    import warnings
    from bayes_opt import BayesianOptimization

    def target(logB, act):
        return f(int(round(2 ** logB)), act)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        opt = BayesianOptimization(target, {"logB": (4.0, 10.0), "act": ACTS}, random_state=seed, verbose=verbose)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            opt.maximize(init_points=init_points, n_iter=n_iter)
    return opt, buf.getvalue()


def bo_best(opt):
    p = opt.max["params"]
    return int(round(2 ** p["logB"])), p["act"], opt.max["target"]


# synthetic objective for validation
class Synthetic:
    def __init__(self, c=6.5, base=None, k=0.03, noise=0.0, seed=0):
        self.c, self.k, self.noise = c, k, noise
        self.base = base or {"relu": 0.96, "tanh": 0.95, "sigmoid": 0.93}
        self.rng = np.random.default_rng(seed)
        self.cache, self.log = {}, []

    def value(self, B, act):
        return self.base[act] - self.k * (np.log2(B) - self.c) ** 2

    def __call__(self, B, act):
        key = (int(B), act)
        if key not in self.cache:
            self.cache[key] = (self.value(B, act) + self.noise * self.rng.standard_normal(),)
        self.log.append(key)
        return self.cache[key][0]

    @property
    def optimum(self):
        a = max(self.base, key=self.base.get)
        return int(round(2 ** np.clip(self.c, 4, 10))), a, self.base[a]

    n_unique = Objective.n_unique
    best_so_far = Objective.best_so_far


def random_search(f, n, seed=0):
    rng = np.random.default_rng(seed)
    while len(f.cache) < n:
        f(int(round(2 ** rng.uniform(4, 10))), ACTS[rng.integers(3)])
    return f


# final model
def final_fit(B, act, d, epochs, seed=0):
    x = torch.cat([d["xtr"], d["xva"]]); y = torch.cat([d["ytr"], d["yva"]])
    model, info = train(B, act, x, y, epochs=epochs, seed=seed, track_train=True)
    return info["train_f1"], f1_of(model, d["xte"], d["yte"]), model
