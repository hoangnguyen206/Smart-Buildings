"""Value-RL step 3: the learned night chooser, deployed on top of the LB policy (LeadBandMPC = cpu_b + t17 + D1b).

cpu_b keeps choosing every 5-minute action. Once per night, at closing, this policy looks at the building's state and picks
cpu_b's two slow knobs for the night and the next day: the night floor S (standby_minimum) and the extra warm-up lead L
(lead_hours). The choice comes from a learned value function Q(s, a) = predicted cost of option a relative to the
default (S 278, L 0) until the next closing; it was fitted on simulator branches (tools/night_oracle.py, every option run
from the same state) by tools/night_value.py --export. The default is kept unless some option is predicted to save at
least `margin` (2%): on unseen buildings the model is wrong often enough that small predicted gains are noise.

The model is a gradient-boosted tree ensemble stored as plain arrays (JSON), evaluated here with numpy, so the submission
does not depend on the sklearn version.
"""
import json

import numpy as np

from planner_mpc import LeadBandMPC

DEFAULT = (278.0, 0.0)


def raw_state(pol, obs):
    """The state at a closing, as tools/night_oracle.py records it (same keys as the oracle CSVs)."""
    T = pol._zone_temperatures(obs)
    out = [float(np.mean(h["outside"])) for h in list(pol.history)[-288:]] if pol.history else [float("nan")]
    return dict(to_open=pol._hours_to_open(obs), T_mean=float(T.mean()), T_min=float(T.min()), T_max=float(T.max()),
                slow_mean=float(pol.slow_temperature.mean()), out_now=out[-1], out_24h_mean=float(np.mean(out)),
                out_24h_min=float(np.min(out)), out_24h_max=float(np.max(out)),
                comfort_lo=pol.comfort_band[0], comfort_hi=pol.comfort_band[1])


def night_vector(s):
    """Building-independent features: temperatures relative to the comfort band, hours to opening, weekend flag."""
    lo, hi = s["comfort_lo"], s["comfort_hi"]
    x = np.array([s["to_open"], float(s["to_open"] > 24.0),
                  s["T_mean"] - lo, s["T_min"] - lo, hi - s["T_max"], s["slow_mean"] - lo,
                  s["out_now"] - lo, s["out_24h_mean"] - lo, s["out_24h_max"] - s["out_24h_min"]], dtype=float)
    return np.nan_to_num(x, nan=0.5)


class Trees:
    """Gradient-boosted regression trees as arrays: init + rate * sum of leaf values."""

    def __init__(self, path):
        d = json.load(open(path))
        self.init, self.rate, self.options = d["init"], d["rate"], [tuple(o) for o in d["options"]]
        self.trees = [{k: np.asarray(v) for k, v in t.items()} for t in d["trees"]]

    def predict(self, X):
        X = np.atleast_2d(X)
        out = np.full(len(X), self.init)
        for t in self.trees:
            node = np.zeros(len(X), dtype=int)
            while True:
                leaf = t["left"][node] < 0
                if leaf.all():
                    break
                go_left = X[np.arange(len(X)), np.maximum(t["feature"][node], 0)] <= t["threshold"][node]
                nxt = np.where(go_left, t["left"][node], t["right"][node])
                node = np.where(leaf, node, nxt)
            out += self.rate * t["value"][node]
        return out


COLD = (276.0, 4.0)
COLD_BELOW = -21.0      # K: outside minus the comfort band's lower edge; the rule fitted on all 450 nights


class NightChooserMPC(LeadBandMPC):
    """water_floor (K, optional): on cold nights (same test as ColdRuleMPC) keep the hot-water setpoint at least this warm
    for 36 h after any reheat demand, instead of letting cpu_b drop the tank to 310 K (penguin069's idea; a low floor
    of 320 K saved 1-3% in Fairbanks, a hot one costs in mild climates)."""

    def __init__(self, building_meta_data, action_spec=None, model="results/oracle/night_q.json", margin=0.02,
                 cool_water=True, water_floor=None, parameters=None, **kw):
        params = {"standby_minimum": DEFAULT[0]}
        params.update(parameters or {})
        self.q = Trees(model) if model else None
        self.margin, self.water_floor = float(margin), water_floor
        super().__init__(building_meta_data, action_spec, parameters=params, cool_water=cool_water, **kw)

    def reset(self):
        super().reset()
        self.was_now, self.choices, self.cold = None, [], False
        self.n, self.last_heat = 0, -10 ** 6
        self.parameters["standby_minimum"], self.lead_hours = DEFAULT

    def choose(self, s):
        """Tonight's (S, L) from the state at closing (raw_state), and a score for the log."""
        x = night_vector(s)
        q = self.q.predict(np.array([np.concatenate([x, o]) for o in self.q.options]))
        return (self.q.options[int(np.argmin(q))] if q.min() < -self.margin else DEFAULT), float(q.min())

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        now = bool(obs[self.comfort_now_index] > 0.5)
        if self.was_now and not now:                                  # closing: choose tonight's knobs
            s = raw_state(self, obs)
            pick, score = self.choose(s)
            self.cold = s["out_24h_mean"] - s["comfort_lo"] < COLD_BELOW
            self.parameters["standby_minimum"], self.lead_hours = pick
            self.choices.append((pick, score))
        self.was_now = now
        action = super().get_action(obs)
        self.n += 1
        if np.sum(self.history[-1]["reheat"]) > 10.0:
            self.last_heat = self.n
        if self.water_floor and self.cold and self.water_indices and self.n - self.last_heat < 36 * 12:
            i = self.water_indices[0]
            native = (action["continuous_action"][i] + 1.0) / 2.0 * 40.0 + 310.0
            action["continuous_action"][i] = self._native_action("supply_water_temperature_setpoint",
                                                                 max(native, self.water_floor), 310.0, 350.0)
        return action


class ColdRuleMPC(NightChooserMPC):
    """The one-threshold physical rule instead of the learned Q: on a cold night (outside more than 21 K below the comfort
    band) use the low floor and the 4 h warm-up, otherwise the default. LOBO -2.0% vs the learned Q's -1.6%."""

    def __init__(self, building_meta_data, action_spec=None, **kw):
        super().__init__(building_meta_data, action_spec, model=None, **kw)

    def choose(self, s):
        cold = s["out_24h_mean"] - s["comfort_lo"] < COLD_BELOW
        return (COLD if cold else DEFAULT), s["out_24h_mean"] - s["comfort_lo"]


class FixedNightMPC(NightChooserMPC):
    """Ablation: the same night option every night, no state."""

    def __init__(self, building_meta_data, action_spec=None, option=COLD, **kw):
        self.option = tuple(option)
        super().__init__(building_meta_data, action_spec, model=None, **kw)

    def choose(self, s):
        return self.option, 0.0
