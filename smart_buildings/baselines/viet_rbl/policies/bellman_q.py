"""Learned Q function of the empty period (Bellman formulation), deployable: plain numpy, no scikit-learn needed.

Q(s, a) = expected cost from now to the next closing, relative to the night's default cost, for taking action a for
the next hour and acting optimally afterwards (fitted by tools/bellman_fqi.py, backward induction over hours with the
next day's cost as terminal value). Features: tools/bellman_data.py FEATURES, then a one-hot of the model's actions
(stored in the JSON: d1 models have LEGACY, without "base"; later models the actions present in their data).
"""
import json
from pathlib import Path

import numpy as np

ACTIONS = ("base", "drift", "hold", "comfort", "r1", "r2", "r4", "r8")    # canonical order; a model uses a subset
LEGACY = ("drift", "hold", "comfort", "r1", "r2", "r4", "r8")             # d1 data / models (no "base")
PUSH = ("comfort", "base")                                                # last hour: the comfort deadline


def allowed(to_open, actions):
    """The comfort deadline as a constraint: the last hour before opening is always the push to the comfort band
    (comfort, or base = cpu_b's own push); "comfort" is not used earlier (holding the band in an empty building;
    a hard earlier rise is r8). Without it every learner exploited the plans the data barely covers (2026-11-12)."""
    if float(to_open) < 1.5:
        return [a for a in actions if a in PUSH]
    return [a for a in actions if a != "comfort"]
FEATURES = ("to_open", "weekend", "T_mean", "T_min", "slow", "out_now", "out_6h", "out_24h", "out_trend")


def design(x, actions, model_actions):
    """Rows (one per action in actions) for state dict x; one-hot columns follow model_actions."""
    base = np.nan_to_num(np.array([float(x[f]) for f in FEATURES]), nan=0.0)
    rows = np.zeros((len(actions), len(FEATURES) + len(model_actions)))
    rows[:, :len(FEATURES)] = base
    for i, a in enumerate(actions):
        rows[i, len(FEATURES) + model_actions.index(a)] = 1.0
    return rows


class QModel:
    def __init__(self, baseline, trees, actions=LEGACY):
        self.actions = tuple(actions)
        self.baseline = float(baseline)
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in trees]   # V(s) + A(s, a) trees, summed

    @classmethod
    def from_sklearn(cls, model, actions):
        trees = []
        for (tr,) in model._predictors:
            n = tr.nodes
            trees.append(dict(feature=n["feature_idx"].astype(int).tolist(), threshold=n["num_threshold"].tolist(),
                              left=n["left"].astype(int).tolist(), right=n["right"].astype(int).tolist(),
                              leaf=n["is_leaf"].astype(bool).tolist(), value=n["value"].tolist(),
                              nan_left=n["missing_go_to_left"].astype(bool).tolist()))
        return cls(np.asarray(model._baseline_prediction).ravel()[0], trees, actions)

    def save(self, path):
        Path(path).write_text(json.dumps(dict(baseline=self.baseline, actions=list(self.actions), trees=[{k: v.tolist() for k, v in t.items()}
                                                                              for t in self.trees])))

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        if d.get("kind") == "bi":
            return BIModel.from_json(d)
        if "ensemble" in d:
            return QEnsemble([cls(m["baseline"], m["trees"], d["actions"]) for m in d["ensemble"]], d["kappa"],
                             d["actions"])
        return cls(d["baseline"], d["trees"], d.get("actions", LEGACY))

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = np.full(len(X), self.baseline)
        rows = np.arange(len(X))
        for t in self.trees:
            node = np.zeros(len(X), dtype=int)
            active = ~t["leaf"][node]
            while active.any():
                n = node[active]
                xv = X[rows[active], t["feature"][n]]
                go_left = np.where(np.isnan(xv), t["nan_left"][n], xv <= t["threshold"][n])
                node[active] = np.where(go_left, t["left"][n], t["right"][n])
                active = ~t["leaf"][node]
            out += t["value"][node]
        return out

    def q_values(self, x, actions=None):
        actions = actions or allowed(x["to_open"], self.actions)
        return dict(zip(actions, self.predict(design(x, actions, self.actions))))

    def best(self, x, actions=None):
        q = self.q_values(x, actions)
        return min(q, key=q.get)


class QEnsemble(QModel):
    """Bootstrap ensemble of QModels; predicts mean + kappa * std over members (pessimistic cost)."""

    def __init__(self, members, kappa, actions):
        self.members, self.kappa, self.actions = list(members), float(kappa), tuple(actions)

    def save(self, path):
        Path(path).write_text(json.dumps(dict(kappa=self.kappa, actions=list(self.actions), ensemble=[
            dict(baseline=m.baseline, trees=[{k: v.tolist() for k, v in t.items()} for t in m.trees])
            for m in self.members])))

    def predict(self, X):
        P = np.array([m.predict(X) for m in self.members])
        return P.mean(0) + self.kappa * P.std(0)


def phi(X):
    """Physics-shaped features for the linear per-hour Q (tools/bellman_bi.py). X: rows of FEATURES (relative to the
    comfort band's lower edge lo). Column 0 is the intercept."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    f = {n: X[:, i] for i, n in enumerate(FEATURES)}
    dm, dn, ds = np.maximum(0, -f["T_mean"]), np.maximum(0, -f["T_min"]), np.maximum(0, -f["slow"])
    cols = [np.ones(len(X)), f["weekend"], f["T_mean"], f["T_min"], f["slow"], dm, dn, ds,
            f["out_now"], f["out_6h"], f["out_24h"], f["out_trend"],
            dm * f["out_now"] / 10, dn * f["out_now"] / 10, ds * f["out_now"] / 10, dn * dn / 10]
    return np.column_stack(cols)


class BIModel:
    """Linear Q per (hours to opening k, action) from exact backward induction (tools/bellman_bi.py). Same interface
    as QModel: q_values(x) over the actions allowed at k (behaviour support), best(x)."""

    def __init__(self, coef, allowed, actions):
        self.coef = {tuple(k) if not isinstance(k, tuple) else k: np.asarray(v, float) for k, v in coef.items()}
        self.allowed = {int(k): list(v) for k, v in allowed.items()}
        self.actions = tuple(actions)
        self.kmax = max(self.allowed)

    def save(self, path):
        Path(path).write_text(json.dumps(dict(kind="bi", actions=list(self.actions),
                                              allowed={str(k): v for k, v in self.allowed.items()},
                                              coef=[[k, a, w.tolist()] for (k, a), w in self.coef.items()])))

    @classmethod
    def from_json(cls, d):
        return cls({(int(k), a): w for k, a, w in d["coef"]}, d["allowed"], d["actions"])

    def _k(self, x):
        k = int(np.clip(np.rint(float(x["to_open"])), 1, self.kmax))
        while k not in self.allowed and k > 1:
            k -= 1
        return k

    def q_values(self, x, actions=None):
        k = self._k(x)
        p = phi(np.nan_to_num(np.array([[float(x[f]) for f in FEATURES]]), nan=0.0))[0]
        acts = [a for a in (actions or allowed(x["to_open"], self.allowed[k])) if (k, a) in self.coef]
        return {a: float(p @ self.coef[(k, a)]) for a in acts}

    def best(self, x, actions=None):
        q = self.q_values(x, actions)
        return min(q, key=q.get)


def stop_hours(H):
    """Hours after closing at which the stopping rule may start the warm-up (= where tools/bellman_stop.py branched):
    every hour on a weeknight; over a weekend every 6 h, then every hour in the last 24 h."""
    return list(range(H)) if H <= 24 else sorted(set(range(0, H - 24, 6)) | set(range(H - 24, H)))


class StopModel:
    """Optimal stopping of the empty period (tools/bellman_stop.py): G(s) = cost of starting the gentle warm-up now,
    C(s) = cost of waiting one more hour and following the rule; start when G(s) <= C(s). Both relative to the default's
    cost; numpy trees (QModel without action columns)."""

    def __init__(self, g, c):
        self.g, self.c = g, c

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        return cls(QModel(d["g"]["baseline"], d["g"]["trees"], ()), QModel(d["c"]["baseline"], d["c"]["trees"], ()))

    def values(self, x):
        v = np.nan_to_num(np.array([[float(x[f]) for f in FEATURES]]), nan=0.0)
        return float(self.g.predict(v)[0]), float(self.c.predict(v)[0])

    def stop(self, x):
        g, c = self.values(x)
        return g <= c
