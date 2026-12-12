"""Runtime of the confidence-gated release (2026-11-25): departure features, the numpy tree model, the gate.

Used by policies/gated_occ.py (submission) and by the test tools (tools/event_logger.py logs the same features as
calibration data; tools/confidence_gate.py fits the model and adds the harness arms jq_<config>). Moved here from the
tools so the submission and the tests run the same code.

install_hooks(pol, on_event): wraps a DetectorMPC's get_action / _learn / tracker._assign and calls on_event with the
    features of the top candidates of every departure the tracker scores (read-only; the feature list is FEATURES).
load(path) / predict(model, X): a boosted-tree classifier exported to JSON (tools/confidence_gate.py fit), evaluated in
    numpy (equal to sklearn's predict_proba).
install_gate(pol, model, cfg): every assignment that completes a zone (left + 1 >= cap) gets P(vacant) from the model;
    the policy's own release is switched off and the release is set from P (ladder or price, see tools/confidence_gate).
"""
import collections
import json
from pathlib import Path

import numpy as np

TOP = 3
# model inputs (tools/calibrate_detector.py, tools/confidence_gate.py); share_present = count / max(max_count, 1)
FEATURES = ["score", "s_err", "s_dT", "lead", "rank", "k", "n_cand", "left", "cap", "d_hi", "d_lo", "reheat_w", "cond",
            "zone_w", "noise", "noise2", "ahu_flagged", "ahu_new3", "bld_new3", "since_ahu", "count", "share_present",
            "hour", "outside"]


def install_hooks(pol, on_event, labels=True):
    """Wrap pol.get_action / pol._learn / tracker._assign; call on_event(tracker, rows, picks) for every scored
    departure event (rows = feature dicts of the top candidates, best first; picks = the tracker's assignments).
    Read-only: nothing the policy computes is changed. labels=True adds occ_m4..occ_m0 from pol.occupants (harness)."""
    ahu = np.asarray(pol.zone_ahu)
    hist = collections.deque(maxlen=5)
    st = dict(t=0, hour=np.nan, T=None, onset=np.full(pol.n_zones, -10 ** 6), prev=np.zeros(pol.n_zones, bool))
    inner_get, inner_learn = pol.get_action, pol._learn
    key = f"_hooked_{id(on_event)}"                                     # one marker per install

    def get_action(obs):
        if not getattr(pol.tracker, key, False):                        # a reset() builds a new tracker
            wrap(pol.tracker)
        if labels:
            hist.append(np.asarray(pol.occupants, dtype=float).copy())  # set by the harness before get_action
        st["hour"] = float(pol._hour(np.asarray(obs, dtype=float).reshape(-1)))
        action = inner_get(obs)
        empty = pol.tracker.empty.copy()
        st["onset"][empty & ~st["prev"]] = st["t"]
        st["prev"] = empty
        st["t"] += 1
        return action

    def learn(observed):
        st["T"] = np.asarray(observed, dtype=float).copy()
        return inner_learn(observed)

    def wrap(tr):
        inner_assign = tr._assign

        def assign(err, k, base, sign, cand, err2=None, base2=None):
            picks = inner_assign(err, k, base, sign, cand, err2, base2)
            if sign < 0 and len(cand) > k and st["T"] is not None:
                try:
                    on_event(tr, candidate_rows(tr, err, k, base, cand, err2, base2, picks), picks)
                except Exception as e:                                  # must never change the run
                    on_event(tr, [dict(t=st["t"], error=repr(e)[:200])], [])
            return picks
        tr._assign = assign
        setattr(tr, key, True)

    def candidate_rows(tr, err, k, base, cand, err2, base2, picks):
        s1 = -(err[cand] - base[cand]) / np.maximum(tr.noise[cand] * 1.25, 1e-6)
        s2 = np.full(len(cand), np.nan)
        score = s1
        if err2 is not None and base2 is not None:
            s2 = -(err2[cand] - base2[cand]) / np.maximum(tr.noise2[cand] * 1.25, 1e-6)
            score = (s1 + s2) / np.sqrt(2.0)
        order = np.argsort(-score)
        ref = score[order[k]]
        picked = {int(z) for z, _, _ in picks}
        T = st["T"]
        lo_c, hi_c = pol.comfort_band
        last = pol.history[-1] if len(pol.history) else None
        if labels:
            occ = np.array(list(hist))                                  # (<=5, n_zones), oldest first
            occ = np.vstack([np.full((5 - len(occ), pol.n_zones), np.nan), occ]) if len(occ) < 5 else occ
        t = st["t"]
        new3 = (t - st["onset"]) <= 3
        out = float(np.mean(last["outside"])) if last is not None else np.nan
        rows = []
        for j in range(min(len(cand), max(TOP, k + 2))):
            i = order[j]
            z = int(cand[i])
            same = (ahu == ahu[z]) & (np.arange(pol.n_zones) != z)
            row = dict(
                t=t, hour=st["hour"], k=int(k), rank=j, zone=z, ahu=int(ahu[z]),
                score=float(score[i]), s_err=float(s1[i]), s_dT=float(s2[i]), lead=float(score[i] - ref),
                assigned=z in picked, left=float(tr.left[z]), cap=float(tr.cap[z]), n_cand=int(len(cand)),
                T=float(T[z]), d_hi=float(T[z] - hi_c), d_lo=float(T[z] - lo_c),
                reheat_w=float(last["reheat"][z]) if last is not None else np.nan,
                cond=float(last["conductance"][z]) if last is not None else np.nan,
                zone_w=float(pol.zone_watts[z]), noise=float(tr.noise[z]), noise2=float(tr.noise2[z]),
                ahu_flagged=int(tr.empty[same].sum()), ahu_new3=int((new3 & same).sum()), bld_new3=int(new3.sum()),
                since_ahu=int(min(t - st["onset"][same].max(), 10 ** 4)) if same.any() else 10 ** 4,
                count=float(pol.count), max_count=float(pol.max_count), outside=out)
            if labels:
                row.update({f"occ_m{4 - r}": float(occ[r, z]) for r in range(5)})
            rows.append(row)
        return rows

    pol.get_action, pol._learn = get_action, learn
    wrap(pol.tracker)
    return wrap


def load(path):
    m = json.loads(Path(path).read_text())
    for t in m["trees"]:
        for k in ("feature", "left", "right"):
            t[k] = np.asarray(t[k], dtype=int)
        for k in ("threshold", "value"):
            t[k] = np.asarray(t[k], dtype=float)
        for k in ("leaf", "nan_left"):
            t[k] = np.asarray(t[k], dtype=bool)
    m["medians"] = np.asarray(m["medians"], dtype=float)
    return m


def predict(m, X):
    """P(vacant) for rows X (n, len(FEATURES)); NaN -> the training median (as in the fit)."""
    X = np.asarray(X, dtype=float).reshape(-1, len(m["features"]))
    X = np.where(np.isnan(X), m["medians"], X)
    raw = np.full(len(X), m["baseline"])
    rows = np.arange(len(X))
    for t in m["trees"]:
        idx = np.zeros(len(X), dtype=int)
        for _ in range(16):
            leaf = t["leaf"][idx]
            if leaf.all():
                break
            go_left = X[rows, t["feature"][idx]] <= t["threshold"][idx]
            idx = np.where(leaf, idx, np.where(go_left, t["left"][idx], t["right"][idx]))
        raw += t["value"][idx]
    return 1.0 / (1.0 + np.exp(-raw))


def install_gate(pol, model, cfg):
    n = pol.n_zones
    pol.gate_p = np.zeros(n)              # calibrated P(vacant) of each zone's flag (set when the flag is raised)
    pol.gate_w = np.zeros(n)              # the zone's fan + chiller W at the flag
    pol.gate_reheat = np.zeros(n)         # its reheat W at the flag
    pol.gate_stats = dict(flags=0, errors=0)
    feats = model["features"]

    def on_event(tr, rows, picks):
        if rows and "error" in rows[0]:
            pol.gate_stats["errors"] += 1
            return
        by_zone = {r["zone"]: r for r in rows}
        for z, _, _ in picks:
            z = int(z)
            if tr.left[z] + 1 >= tr.cap[z] and z in by_zone:          # this assignment flags the zone (rule "cap")
                r = dict(by_zone[z])
                r["share_present"] = r["count"] / max(r["max_count"], 1.0)
                pol.gate_p[z] = float(predict(model, [[r[k] for k in feats]])[0])
                pol.gate_w[z] = r["zone_w"]
                pol.gate_reheat[z] = r["reheat_w"] if np.isfinite(r["reheat_w"]) else 0.0
                pol.gate_stats["flags"] += 1

    install_hooks(pol, on_event, labels=False)
    inner_band = pol._band
    std_max = pol.parameters["standby_maximum"]

    def band(obs, temperature):
        tr = pol.tracker
        flags = tr.empty
        tr.empty = np.zeros_like(flags)                               # the policy's own release off
        try:
            low, high, now = inner_band(obs, temperature)
        finally:
            tr.empty = flags
        if not now or not pol.act or pol.hol["holiday"] or not flags.any():
            return low, high, now
        low = np.array(np.broadcast_to(low, (n,)), dtype=float)
        high = np.array(np.broadcast_to(high, (n,)), dtype=float)
        p = np.where(flags, pol.gate_p, 0.0)
        if cfg.get("price"):
            o = np.asarray(obs, dtype=float).reshape(-1)
            elec, gas = pol.rates.per_watt(pol._hour(o), pol._workday(o))
            odds = np.clip(p, 0.0, 0.9999) / (1.0 - np.clip(p, 0.0, 0.9999))
            per_kelvin = 0.6 / 5.0 * tr.cap / max(pol.count, 1.0)
            up = odds * 0.55 * pol.gate_w * elec / per_kelvin
            down = np.minimum(odds * 0.4 * pol.gate_reheat / 0.5 * gas / per_kelvin, 3.0)
            high = np.where(flags, np.minimum(high + up, np.maximum(high, std_max)), high)
            low = np.where(flags, low - down, low)
            return low, high, now
        up = np.zeros(n)
        free = np.zeros(n, dtype=bool)
        for p_min, k in cfg.get("cool", []):
            hit = p >= p_min
            if k is None:
                free |= hit
            else:
                up = np.where(hit, k, up)
        down = np.zeros(n)
        for p_min, k in cfg.get("heat", []):
            down = np.where(p >= p_min, k, down)
        high = np.where(free, np.maximum(high, std_max), np.minimum(high + up, np.maximum(high, std_max)))
        low = low - down
        return low, high, now

    pol._band = band
    return pol
