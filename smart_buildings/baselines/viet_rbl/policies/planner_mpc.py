"""Two-level controller: an hours-ahead planner on top of cpu_b's 5-minute solve.

cpu_b plans 5 minutes ahead, and the hours-ahead decisions (how cold to let the building get at night, when to start the
morning warm-up) are hand rules (standby_minimum, the 1-hour comfort_mode_soon flag). Its zone model has no skill beyond
an hour with its floor-plan weights, but the SAME model structure fitted to the building's own data predicts 6 h ahead to
0.1-0.6 K (tools/fit_full_model.py). This policy uses that:

  fast level  cpu_b + t17 + D1b (ObjectiveMPC), unchanged, every 5 minutes.
  slow level  every hour of an empty period (nights, weekends), once 2 days of data exist:
              1. fit the zone model on the last 7 days (per zone: 5 drift weights + HVAC gain, bounded least squares;
                 refitted once per empty period),
              2. simulate from now to 4 h after opening for every (night floor S, warm-up lead L) candidate,
                 with a simple stand-in for cpu_b (air handler on when a zone leaves its band, minimum airflow,
                 reheat or extra airflow to land on the band edge, total reheat capped at the most the plant delivered
                 in the fit window) and the outside temperature of the same hour yesterday,
              3. price each with the score's own rates (energy and carbon per watt by hour, comfort per kelvin),
              4. hand the cheapest (S, L) to cpu_b as its empty-building band, if it beats the default (S 278, L 0)
                 by at least MIN_GAIN (the stand-in controller is optimistic: it always lands exactly on the band edge).
The lead L is EXTRA warm-up before cpu_b's own last hour: during the hour the simulator flags comfort_mode_soon,
cpu_b snaps the band to the night setpoints and ramps to comfort; with L > 0 the band instead ramps from the standby band
to the comfort band over the L hours before that hour and holds the comfort band through it. L = 0 is cpu_b's band.
(v1 used ObjectiveMPC's clock ramp, which only reaches the comfort band at opening; with cpu_b's recovery limiter every
such lead opened ~2 K out of band, +7-13% cost on all 30 scenarios. EXPERIMENT_LOG.md, planner step 3.)
Before 2 days of data it behaves exactly like the LB-0.01020 policy (S = 278 K, cpu_b's own 1-hour warm-up).
"""
import math

import numpy as np
from scipy.optimize import lsq_linear

from objective_mpc import ObjectiveMPC

FLOORS = (276.0, 278.0, 280.0, 282.45, 285.0)
LEADS = (0.0, 1.0, 2.0, 3.0, 4.0)                              # extra hours before cpu_b's own hour
LOWER = np.array([-np.inf, 0.0, 0.0, 0.0, -np.inf, 0.0])      # bias, outside, slow, group, mode, gain
WINDOW = 288 * 7                                                # fit on the last 7 days
READY = 288 * 2                                                 # plan once 2 days of data exist
AFTER_OPEN_H = 4.0                                              # simulate this long into the comfort period
MIN_GAIN = 0.01                                                 # leave the default only for a predicted 1% saving


class LeadBandMPC(ObjectiveMPC):
    """LB policy (ObjectiveMPC) with the empty-building band set by a night floor S (standby_minimum) and an extra
    warm-up lead L (lead_hours): ramp from the standby band to the comfort band over the L hours before cpu_b's own last
    hour, hold the comfort band through that hour. L = 0 (or None) is cpu_b's band exactly."""

    def _band(self, obs, temperature):
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        lead = self.lead_hours or 0.0
        if now or lead <= 0.0:
            return super(ObjectiveMPC, self)._band(obs, temperature)       # cpu_b's own band (standby floor S)
        p = self.parameters
        remaining = self._hours_to_open(obs)
        progress = 1.0 if remaining <= 1.0 else float(np.clip(1.0 - (remaining - 1.0) / lead, 0.0, 1.0))
        low = np.full(self.n_zones, p["standby_minimum"] + progress * (self.comfort_band[0] - p["standby_minimum"]))
        high = np.full(self.n_zones, p["standby_maximum"] + progress * (self.comfort_band[1] - p["standby_maximum"]))
        if progress > 0.0:
            low += p["comfort_margin"]
            high -= p["comfort_margin"]
        recovery = max(1.0, p["recovery_steps"])
        low = np.minimum(low, temperature + np.maximum((low - temperature) / recovery, 0.0))
        high = np.maximum(high, temperature - np.maximum((temperature - high) / recovery, 0.0))
        return low, high, now


class PlannerMPC(LeadBandMPC):

    def __init__(self, building_meta_data, action_spec=None, cool_water=True, parameters=None, verbose=False, **kw):
        params = {"standby_minimum": 278.0}
        params.update(parameters or {})
        super().__init__(building_meta_data, action_spec, parameters=params, cool_water=cool_water, **kw)
        self.verbose = verbose

    def reset(self):
        super().reset()
        self.measured, self.applied = [], []      # measured[t] = reading at call t (= T at step t-1); applied[t]
        self.fitted, self.plans = None, []
        self.was_now = True
        G = np.zeros((self.n_zones, self.n_zones))
        for g in self.groups:
            if g.size:
                G[np.ix_(g, g)] = (self.zone_area[g] / self.zone_area[g].sum())[None, :]
        self.G = G

    # ---- bookkeeping ------------------------------------------------------------------------------------------------
    def _band(self, obs, temperature):
        self._estimate = temperature.copy()        # delay-compensated temperature cpu_b plans from
        return super()._band(obs, temperature)

    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        self.measured.append(self._zone_temperatures(obs))
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        hour = self._hour(obs)
        if not now and len(self.measured) > READY and (self.was_now or self.plans and self._new_hour(hour)):
            self._plan(obs, hour, refit=self.was_now or self.fitted is None)
        self.was_now = now
        action = super().get_action(obs)
        h = self.history[-1]
        self.applied.append(dict(C=h["conductance"].copy(), Ts=h["supply"].copy(), Q=h["reheat"].copy(),
                                 out=h["outside"].copy(), mode=float(h["mode"]), slow=h["slow"].copy(), hour=hour))
        return action

    def _new_hour(self, hour):
        return int(hour) != int(self.plans[-1]["hour"])

    # ---- model ------------------------------------------------------------------------------------------------------
    def _features(self, temperature, outside, mode, slow):
        if np.ndim(temperature) == 1:
            return super()._features(temperature, outside, mode, slow)
        mode = np.broadcast_to(np.asarray(mode, dtype=float)[..., None], temperature.shape)
        return np.stack([np.ones_like(temperature), np.clip((outside - temperature) / 20.0, -5, 5),
                         np.clip((slow - temperature) / 5.0, -5, 5),
                         np.clip((temperature @ self.G.T - temperature) / 5.0, -5, 5), mode], -1)

    def _fit(self):
        """Bounded least squares per zone on the last 7 days: T' - T = theta.f + g (C (Ts - T') + Q) / 1000."""
        last = len(self.measured) - 2              # step k needs T_k = measured[k+1] and T_k+1 = measured[k+2]
        ks = np.arange(max(1, last - WINDOW), last)
        T = np.array([self.measured[k + 1] for k in ks])
        Tn = np.array([self.measured[k + 2] for k in ks])
        a = [self.applied[k] for k in ks]
        f = self._features(T, np.array([x["out"] for x in a]), np.array([x["mode"] for x in a]),
                           np.array([x["slow"] for x in a]))
        p = (np.array([x["C"] for x in a]) * (np.array([x["Ts"] for x in a]) - Tn) + np.array([x["Q"] for x in a])) / 1000.0
        X, y = np.concatenate([f, p[..., None]], -1), Tn - T
        theta = np.zeros((self.n_zones, 6))
        for z in range(self.n_zones):
            theta[z] = lsq_linear(X[:, z], y[:, z], bounds=(LOWER, np.full(6, np.inf))).x
        self.fitted = theta

    # ---- slow level -------------------------------------------------------------------------------------------------
    def _plan(self, obs, hour, refit):
        if refit:
            self._fit()
        theta, g = self.fitted[:, :5], np.maximum(self.fitted[:, 5], 1e-6) / 1000.0
        cands = [(s, l) for s in FLOORS for l in LEADS]
        S = np.array([c[0] for c in cands])[:, None]
        L = np.array([c[1] for c in cands])[:, None]
        p = self.parameters
        lo_c, hi_c, margin = self.comfort_band[0], self.comfort_band[1], p["comfort_margin"]
        eco_lo, eco_hi = self.eco_band
        to_open = self._hours_to_open(obs)
        steps = int(round((to_open + AFTER_OPEN_H) * 12))
        day0 = self._weekday(obs)

        max_flow = np.full(self.n_zones, 2.0)
        valid = self.zone_flow_obs >= 0
        if np.any(valid):
            reading = obs[self.zone_flow_obs[valid]]
            max_flow[valid] = np.where(np.isfinite(reading) & (reading > 0.0), reading, 2.0)
        c_max = np.clip(max_flow, 0.01, 100.0) * self.AIR_CAPACITY
        c_min = c_max * self.MIN_DAMPER * math.sqrt(self.MIN_PRESSURE / self.DESIGN_PRESSURE)

        T = np.repeat(getattr(self, "_estimate", self.measured[-1])[None], len(cands), 0)
        slow = np.repeat(self.slow_temperature[None], len(cands), 0)
        outside_past = np.array([x["out"] for x in self.applied[-288:]])
        reheat_cap = max(max(float(x["Q"].sum()) for x in self.applied[-WINDOW:]), 1.0)  # most the plant delivered
        n_now = len(self.applied)
        energy, comfort = np.zeros(len(cands)), np.zeros(len(cands))
        traj, on_frac, heat = [], [], []
        for j in range(steps):
            remaining = to_open - j / 12.0
            h = (hour + j / 12.0) % 24.0
            workday = (day0 + int((hour + j / 12.0) // 24)) % 7 < 5
            out = outside_past[j % 288]                        # same time of day, last 24 h
            now = remaining <= 0.0
            if now:
                low, high = np.full_like(S, lo_c + margin), np.full_like(S, hi_c - margin)
            elif remaining <= 1.0:                           # cpu_b's hour: night setpoints ramped to comfort (L 0)
                prog = 1.0 - remaining
                low = np.where(L > 0, lo_c, eco_lo + prog * (lo_c - eco_lo)) + margin
                high = np.where(L > 0, hi_c, eco_hi + prog * (hi_c - eco_hi)) - margin
            else:
                prog = np.clip(1.0 - (remaining - 1.0) / np.maximum(L, 1e-9), 0.0, 1.0) * (L > 0)
                low = S + prog * (lo_c - S) + np.where(prog > 0, margin, 0.0)
                high = p["standby_maximum"] + prog * (hi_c - p["standby_maximum"]) - np.where(prog > 0, margin, 0.0)
            d = np.einsum("czf,zf->cz", self._features(T, out, float(now), slow), theta)
            free = T + d
            leave = (free < low) | (free > high)
            on = (leave @ self.G.T) > 0                     # AHU on when any zone of its group leaves the band
            mixed = 0.7 * (T @ self.G.T) + 0.3 * out
            cooling_group = ((free > high) @ self.G.T) > 0
            Ts = np.where(cooling_group, np.minimum(mixed, 285.0), mixed)
            need_lo, need_hi = (low - free) / g, (high - free) / g      # net heat (W) to land on each band edge
            vent = c_min * (Ts - T)
            P = np.where(vent < need_lo, np.minimum(need_lo, c_max * (self.MAX_DISCHARGE_K - T)), vent)
            P = np.where(vent > need_hi, np.maximum(need_hi, c_max * np.minimum(Ts - T, -0.1)), P)
            P = np.where(on, P, 0.0)
            heating = P > vent
            flow_c = np.where(heating, np.maximum(c_min, P / np.maximum(self.MAX_DISCHARGE_K - T, 0.5)),
                              np.where(P < vent, P / np.minimum(Ts - T, -0.1), c_min))
            flow_c = np.where(on, np.maximum(flow_c, c_min), 0.0)
            reheat = np.where(heating & on, np.maximum(P - flow_c * (Ts - T), 0.0), 0.0)
            scale = np.minimum(1.0, reheat_cap / np.maximum(reheat.sum(1, keepdims=True), 1e-9))
            reheat = reheat * scale
            P = np.where(heating & on, flow_c * (Ts - T) + reheat, P)
            flow = flow_c / self.AIR_CAPACITY
            fan = flow.sum(1) * self.MIN_PRESSURE * 1.3 / 0.9
            chiller = (flow_c * np.maximum(mixed - Ts, 0.0)).sum(1) / 3.5
            e_rate, g_rate = self.rates.per_watt(h, workday)
            energy += e_rate * (fan + chiller) + g_rate * reheat.sum(1)
            T_next = free + g * P
            if now:
                v = np.minimum(np.maximum(lo_c - T_next, 0.0) + np.maximum(T_next - hi_c, 0.0), 5.0)
                comfort += self.rates.per_kelvin_zone() * v.sum(1)
            slow = slow + (T - slow) / 48.0
            T = T_next
            traj.append(T_next.copy()); on_frac.append(on.mean(1)); heat.append(reheat.sum(1))
        total = energy + comfort
        default = cands.index((278.0, 0.0))
        best = raw = int(np.argmin(total))
        if total[best] > (1.0 - MIN_GAIN) * total[default]:
            best = default
        self.parameters["standby_minimum"], self.lead_hours = cands[best]
        self.plans.append(dict(step=n_now, hour=hour, to_open=to_open, S=cands[best][0], L=cands[best][1],
                               cost=float(total[best]), default=float(total[default]),
                               traj=np.array(traj)[:, best], on=np.array(on_frac)[:, best], heat=np.array(heat)[:, best],
                               refit=refit, raw=cands[raw], raw_cost=float(total[raw])))
        if self.verbose:
            x = self.plans[-1]
            print(f"  plan step {n_now:5d} hour {hour:5.2f} open in {to_open:5.1f} h: S {x['S']:.2f} L {x['L']:.0f} "
                  f"cost {x['cost']:.4f} (S 278 L 0: {x['default']:.4f}; cheapest S {x['raw'][0]:.2f} L {x['raw'][1]:.0f} "
                  f"{x['raw_cost']:.4f})", flush=True)
