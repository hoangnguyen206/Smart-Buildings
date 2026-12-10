"""D1 and D2 from LITERATURE_REVIEW_MPC_RL.md, as small changes on top of cpu_b + t17.

D1, objective-consistent weights. cpu_b picks each air-handler operating point by minimising
    fan W + chiller W + gas_cost_ratio x reheat W + comfort_cost x sum over zones of (v + 2 v^2)
where v is the predicted band violation in K. t17 found comfort_cost and gas_cost_ratio by search. D1 instead derives both
from the scored reward (ScoreRates below): the reward charges electricity, gas and comfort at known exchange rates, so the
only free number left is `horizon`, how many steps a violation is expected to last (cpu_b looks one step ahead, but a
zone that is out of band now usually stays out for a while).
But cpu_b sizes every candidate to land exactly inside the band, so its weights only matter when the plant is saturated
(checked: comfort_cost 5,000 to 1,000,000 gives the same cost). So D1 also offers "relaxed" candidates, sized for a band
widened by delta in `relax` (K), and picks among them with the score's rates (_choose_relaxed). Only while occupied.

D2, online identification. cpu_b's zone model has six coefficients theta per zone, set once from the floor plan; only an
additive disturbance filter adapts. D2 adds recursive least squares (RLS) for two scales: s_out on the envelope term
(theta[:, 1]) and s_gain on the actuator response (theta[:, 5]); s = 1 is the floor-plan guess.
    d2="closed": learn from every step. Biased: cpu_b sets heating/cooling to cancel the disturbances it sees, so the
                 actuator input is correlated with the noise in the regression (closed-loop identification).
    d2="open":   learn only from open-loop steps: building empty (comfort is not scored) and the zone's air handler
                 off or running a random test pulse. Those inputs do not react to disturbances.
    excite=True: the random test pulses. While the building is empty and an air handler would be off, run it at the
                 minimum fan pressure for `excite_on` of every `excite_period` steps with each damper set at random to
                 the minimum or `excite_damper`. Fan energy only; no cooling, no reheat.

Usage (from the repository root):
    python tools/run_eval.py --policy objective_mpc:ObjectiveMPC \
        --kwargs '{"d1": true, "horizon": 4}' --scenarios b8/atlanta_1 --steps 576 --tag d1_h4_smoke
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blend import CPU_B_GUARDS, EXT  # noqa: E402

sys.path.insert(0, str(EXT / "cpu_b"))
from round2.runtime import ResidualEnsemble, ResidualPolicy  # noqa: E402

T17 = json.loads((Path(__file__).resolve().parents[1] / "results" / "tune" / "c1" / "t17_kwargs.json").read_text())["parameters"]

# Public tables of the simulator's reward (smart_control/reward/*_energy_cost.py and utils/constants.py).
WEEKDAY_CENTS_KWH = np.array([16.0] * 6 + [18.0] * 6 + [20.0] * 7 + [16.0] * 5)
WEEKEND_CENTS_KWH = np.full(24, 16.0)
GRID_KG_PER_MWH = np.array([88.20, 87.79, 87.88, 87.83, 88.00, 88.20, 89.71, 93.98, 98.86, 100.79, 101.39, 101.78,
                            102.59, 103.44, 104.14, 104.74, 102.07, 97.04, 93.58, 92.46, 91.73, 90.69, 89.77, 89.00])
GAS_USD_PER_KFT3 = np.array([9.02, 8.35, 7.77, 7.26, 6.69, 6.86, 6.77, 6.76, 6.99, 7.19, 7.96, 8.98])
KWH_PER_KFT3 = 293.07107
GAS_KG_PER_KFT3 = 53.12
MAX_ELEC_W_PER_AHU, MAX_GAS_W_PER_AHU = 80_000.0, 205_000.0   # config.gin: max rates = per-AHU value x K
WEIGHTS = {"comfort": 0.6, "energy": 0.2, "carbon": 0.2}
DEVIATION_REF_K = 5.0                                            # productivity_deviation_ref


class ScoreRates:
    """What one more watt, or one more kelvin of violation, costs in the score for one 5-minute step.

    Per step the reward is 0.6 comfort + 0.2 energy + 0.2 carbon, each normalised:
      comfort = occupancy-weighted mean over zones of v / 5 K   (v <= 5 K; zero when nobody is in)
      energy  = (p_e P_e + p_g P_g) / (p_e E_max + p_g G_max)   (p = price, P = power, E_max = 80 kW x K, G_max = 205 kW x K)
      carbon  = (c_e P_e + c_g P_g) / (c_e E_max + c_g G_max)   (c = kg per kWh)
    The step length cancels. The month is not observed, so the gas price is the yearly median (the gas/electricity
    ratio moves only 0.43-0.55 over the year).
    """

    def __init__(self, n_ahu, n_zones):
        self.e_max, self.g_max, self.n_zones = MAX_ELEC_W_PER_AHU * n_ahu, MAX_GAS_W_PER_AHU * n_ahu, n_zones
        self.p_gas = float(np.median(GAS_USD_PER_KFT3)) / KWH_PER_KFT3 / 1000.0   # USD per Wh
        self.c_gas = GAS_KG_PER_KFT3 / KWH_PER_KFT3 / 1000.0                       # kg per Wh

    def per_watt(self, hour, workday):
        """(electricity, gas): score cost of 1 W for one step."""
        h = int(hour) % 24
        p_e = (WEEKDAY_CENTS_KWH if workday else WEEKEND_CENTS_KWH)[h] / 100.0 / 1000.0
        c_e = GRID_KG_PER_MWH[h] / 1e6
        cost_den = p_e * self.e_max + self.p_gas * self.g_max
        co2_den = c_e * self.e_max + self.c_gas * self.g_max
        elec = WEIGHTS["energy"] * p_e / cost_den + WEIGHTS["carbon"] * c_e / co2_den
        gas = WEIGHTS["energy"] * self.p_gas / cost_den + WEIGHTS["carbon"] * self.c_gas / co2_den
        return elec, gas

    def per_kelvin_zone(self):
        """Score cost of one zone 1 K outside its band for one step (equal occupancy in every zone)."""
        return WEIGHTS["comfort"] / DEVIATION_REF_K / self.n_zones

    def cpu_b_weights(self, hour, workday):
        """The same rates in cpu_b's units (electric watts): (comfort_cost W per K, gas_cost_ratio)."""
        elec, gas = self.per_watt(hour, workday)
        return self.per_kelvin_zone() / elec, gas / elec


def _ensemble():
    return ResidualEnsemble([EXT / "cpu_b" / "member_0.npz", EXT / "cpu_b" / "member_1.npz"])


class ObjectiveMPC(ResidualPolicy):
    """cpu_b + t17 (with its guarded neural drift correction), plus D1 and/or D2. All flags off = cpu_b + t17 exactly."""

    RLS_PRIOR = np.array([0.01, 0.25, 0.25])      # prior variance of (bias K/step, s_out, s_gain)
    WATER_HEADROOM, WATER_MARGIN = 0.7, 2.0          # D1b hot water: valve headroom, K above the need (2026-12-01: names)
    SCALE_RANGE = (0.3, 3.0)

    def __init__(self, building_meta_data, action_spec=None, parameters=None,
                 d1=False, horizon=4.0, relax=(0.0, 0.1, 0.2, 0.4), cool_water=False,
                 d2=None, forgetting=0.999, excite=False, excite_period=24, excite_on=2, excite_damper=0.4, seed=0,
                 lead_hours=None):
        params = dict(T17)
        params.update(parameters or {})
        if d2 not in (None, False, "closed", "open"):
            raise ValueError("d2 must be None, 'closed' or 'open'")
        self.d1, self.horizon, self.relax = bool(d1), float(horizon), tuple(float(r) for r in relax)
        self.cool_water = bool(cool_water)
        self.d2, self.forgetting = d2 or None, float(forgetting)
        self.excite, self.excite_period, self.excite_on = bool(excite), int(excite_period), int(excite_on)
        self.excite_damper, self.seed = float(excite_damper), int(seed)
        self.lead_hours = None if lead_hours is None else float(lead_hours)
        names = [str(x) for x in building_meta_data["observation_field_names"]]
        self.dow_sin = names.index("dow_sin_000") if "dow_sin_000" in names else None
        super().__init__(building_meta_data, action_spec, params, ensemble=_ensemble(), **CPU_B_GUARDS)
        self.rates = ScoreRates(self.num_ahus, self.n_zones)

    def reset(self):
        super().reset()
        n = self.n_zones
        self.theta0 = self.theta.copy()           # the floor-plan model, before any identification
        self.rls_p = np.zeros((n, 3))
        self.rls_p[:, 1:] = 1.0                   # (bias, s_out, s_gain)
        self.rls_cov = np.repeat(np.diag(self.RLS_PRIOR)[None], n, axis=0)
        self.rng = np.random.default_rng(self.seed)
        self.empty, self.now = False, False
        self._pulse = np.full(n, self.MIN_DAMPER)
        self._open = np.zeros(n, dtype=bool)
        self.diag = []                            # one row per step, for the notebook

    # ---- calendar ---------------------------------------------------------------------------------------------------
    def _weekday(self, obs):
        """dow is encoded as the angle weekday/7 (Monday = 0), one value per day (conversion_utils.get_radian_time)."""
        if self.dow_sin is None:
            return 0
        s, c = float(obs[self.dow_sin]), float(obs[self.field_index["dow_cos_000"]])
        return int(round((math.atan2(s, c) % (2 * math.pi)) * 7 / (2 * math.pi))) % 7

    def _workday(self, obs):
        return self._weekday(obs) < 5

    def _hours_to_open(self, obs):
        """Hours until the next comfort period starts (next workday at morning_start_hour). Holidays are not observable."""
        hour, day = self._hour(obs), self._weekday(obs)
        if day < 5 and hour < self.start_hour:
            return self.start_hour - hour
        k = next(k for k in range(1, 8) if (day + k) % 7 < 5)
        return 24.0 * k - hour + self.start_hour

    # ---- pre-heating lead (headroom study) --------------------------------------------------------------------------
    def _band(self, obs, temperature):
        """With lead_hours set, the empty-building band ramps linearly from the standby band to the comfort band over the
        last lead_hours before opening, driven by the clock instead of the simulator's 60-minute comfort_mode_soon flag.
        Occupied hours are unchanged. lead_hours=None = cpu_b's own band."""
        now = bool(obs[self.comfort_now_index] > 0.5) if self.comfort_now_index is not None else True
        if self.lead_hours is None or now:
            return super()._band(obs, temperature)
        p = self.parameters
        remaining = self._hours_to_open(obs)
        progress = float(np.clip(1.0 - remaining / max(self.lead_hours, 0.1), 0.0, 1.0))
        low = np.full(self.n_zones, p["standby_minimum"] + progress * (self.comfort_band[0] - p["standby_minimum"]))
        high = np.full(self.n_zones, p["standby_maximum"] + progress * (self.comfort_band[1] - p["standby_maximum"]))
        if progress > 0.0:
            low += p["comfort_margin"]
            high -= p["comfort_margin"]
        recovery = max(1.0, p["recovery_steps"])
        low = np.minimum(low, temperature + np.maximum((low - temperature) / recovery, 0.0))
        high = np.maximum(high, temperature - np.maximum((temperature - high) / recovery, 0.0))
        return low, high, now

    # ---- D1, and bookkeeping for D2 ---------------------------------------------------------------------------------
    def get_action(self, obs):
        obs = np.asarray(obs, dtype=float).reshape(-1)
        now = obs[self.comfort_now_index] > 0.5 if self.comfort_now_index is not None else True
        soon = obs[self.comfort_soon_index] > 0.5 if self.comfort_soon_index is not None else now
        self.empty, self.now = not (now or soon), bool(now)
        if self.d1:
            comfort_w_per_k, gas_ratio = self.rates.cpu_b_weights(self._hour(obs), self._workday(obs))
            self.parameters["comfort_cost"] = self.horizon * comfort_w_per_k
            self.parameters["gas_cost_ratio"] = gas_ratio
        self._open[:] = False                     # _choose_ahu marks the zones whose input is open-loop this step
        action = super().get_action(obs)
        self.history[-1]["open"] = self._open & self.empty
        if self.cool_water and self.water_indices:
            self._cool_water(obs, action)
        return action

    def _cool_water(self, obs, action):
        """D1b, bill-aware hot water. The bill charges the boiler for heating the tank and for losses that grow with water
        temperature, while the pump that pushes water through the valves costs almost nothing (7-80 W measured).
        cpu_b runs hot water (345 K) with the least pump pressure; here the setpoint is the coolest water that still
        delivers this step's reheat with 30% valve-and-pump headroom, back to 345 K as soon as a valve saturates."""
        water_now = self._temperature(obs, self.water_sensor, "supply_water_temperature_sensor", 340.0)
        native = (action["continuous_action"][self.water_indices[0]] + 1.0) / 2.0 * 40.0 + 310.0
        if native <= 310.5:
            return                                # cpu_b already lets the water cool (no recent heating)
        last = self.history[-1]
        reheat, supply = last["reheat"], last["supply"]
        full = self.WATER_VALVE_CAPACITY * math.sqrt(20.0)                  # W per K at valve 1.0 and 20 bar
        saturated = np.any(reheat / (full * np.maximum(water_now - supply, 1.0)) > 0.9)
        need = float(np.max(supply + reheat / (self.WATER_HEADROOM * full))) if np.any(reheat > 10.0) else 310.0
        target = (self.parameters["hot_water_target"] if saturated
                  else float(np.clip(need + self.WATER_MARGIN, 315.0, native)))
        action["continuous_action"][self.water_indices[0]] = self._native_action(
            "supply_water_temperature_setpoint", target, 310.0, 350.0)

    # ---- D2: identification -----------------------------------------------------------------------------------------
    def _learn(self, observed):
        """cpu_b's own _learn (disturbance filter), preceded by RLS on (bias, s_out, s_gain) when d2 is set.

        Model, per zone:  dT = theta . x,  x = [1, (Tout-T)/20, (slow-T)/5, (group-T)/5, mode, power].
        With theta_1 = s_out theta0_1 and theta_5 = s_gain theta0_5 the target is linear in (bias, s_out, s_gain):
            y = dT - (theta0_0 + theta_2 x_2 + theta_3 x_3 + theta_4 x_4)  =  bias + s_out (theta0_1 x_1) + s_gain (theta0_5 x_5)
        The bias soaks up the mean disturbance so that it does not leak into the scales; it is NOT added to the model
        (cpu_b's disturbance filter below already tracks offsets, and a night-time bias would be wrong by day).
        """
        delay = int(self.parameters["observation_delay"])
        if self.previous_observed is None or len(self.history) <= delay:
            return
        applied = list(self.history)[-(delay + 1)]
        old = self.previous_observed
        power = (applied["conductance"] * (applied["supply"] - observed) + applied["reheat"]) / 1000.0
        x = np.column_stack((self._features(old, applied["outside"], applied["mode"], applied["slow"]), power))
        delta = np.clip(observed - old, -15.0, 15.0)
        err_before = delta - np.einsum("ij,ij->i", self.theta, x) - self.residual   # one-step error with the current model

        if self.d2:
            use = np.abs(delta) < 3.0             # skip setpoint jumps and sensor glitches
            if self.d2 == "open":
                use &= applied.get("open", np.zeros(self.n_zones, dtype=bool))
            if np.any(use):
                self._rls(x, delta, use)

        # cpu_b's disturbance filter on what the (possibly updated) model still misses
        remaining = delta - np.einsum("ij,ij->i", self.theta, x)
        rate = float(self.parameters["disturbance_rate"])
        self.model_error = 0.94 * self.model_error + 0.06 * np.minimum(np.abs(remaining - self.residual), 2.0)
        self.residual = np.clip((1.0 - rate) * self.residual + rate * remaining, -5.0, 5.0)
        self.diag.append((self.step_count, float(np.sqrt(np.mean(err_before ** 2))), not self.empty, int(use.sum()) if self.d2 else 0,
                          float(np.median(self.rls_p[:, 1])), float(np.median(self.rls_p[:, 2]))))

    def _rls(self, x, delta, use):
        """One recursive-least-squares step with forgetting, for the zones in `use` (vectorised over zones)."""
        y = delta - self.theta0[:, 0] - np.einsum("ij,ij->i", self.theta[:, 2:5], x[:, 2:5])
        z = np.column_stack((np.ones(self.n_zones), self.theta0[:, 1] * x[:, 1], self.theta0[:, 5] * x[:, 5]))
        pz = np.einsum("ijk,ik->ij", self.rls_cov, z)
        k = pz / (self.forgetting + np.einsum("ij,ij->i", z, pz))[:, None]
        e = y - np.einsum("ij,ij->i", z, self.rls_p)
        self.rls_p[use] += k[use] * e[use, None]
        self.rls_cov[use] = (self.rls_cov[use] - np.einsum("ij,ik->ijk", k[use], pz[use])) / self.forgetting
        # forgetting inflates the covariance when the input does not vary; cap it at the prior
        cap = np.diag(self.RLS_PRIOR)[None]
        diag = np.einsum("ijj->ij", self.rls_cov)
        shrink = np.sqrt(np.minimum(1.0, np.diag(cap[0])[None] / np.maximum(diag, 1e-12)))
        self.rls_cov *= shrink[:, :, None] * shrink[:, None, :]
        self.rls_p[:, 0] = np.clip(self.rls_p[:, 0], -0.5, 0.5)
        self.rls_p[:, 1:] = np.clip(self.rls_p[:, 1:], *self.SCALE_RANGE)
        self.theta[:, 1] = self.theta0[:, 1] * self.rls_p[:, 1]
        self.theta[:, 5] = self.theta0[:, 5] * self.rls_p[:, 2]

    # ---- D1: let the score decide how much comfort to buy -----------------------------------------------------------
    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        if self.d1 and self.now:
            return self._choose_relaxed(group, temperature, free, low, high, max_flow, outside, water)
        return self._choose_excited(group, temperature, free, low, high, max_flow, outside, water)

    def _choose_relaxed(self, group, temperature, free, low, high, max_flow, outside, water):
        """cpu_b sizes every candidate to land exactly inside the band, so its comfort weight only matters when the
        equipment is saturated. Here cpu_b's search is run once per relaxation delta (band widened by delta K), and each
        result is scored with the score's own rates against the real band: energy + horizon x rate x violation."""
        best, best_cost = None, np.inf
        for delta in self.relax:
            c = super()._choose_ahu(group, temperature, free, low - delta, high + delta, max_flow, outside, water)
            cost = self._score_choice(c, group, temperature, free, low, high, outside)
            if cost < best_cost:
                best, best_cost = c, cost
        return best

    def _score_choice(self, c, group, temperature, free, low, high, outside):
        """Electric-watt cost of a cpu_b choice under cpu_b's own one-step model (same formulas as _choose_ahu)."""
        t, d, g = temperature[group], free[group], self.theta[group, 5] / 1000.0
        cond, sa, reheat = c["conductance"], c["supply"], c["reheat"]
        predicted = (t + d + g * (cond * sa + reheat)) / (1.0 + g * cond)
        violation = np.maximum(low[group] - predicted, 0.0) + np.maximum(predicted - high[group], 0.0)
        comfort = self.parameters["comfort_cost"] * float(np.sum(violation))      # linear, like the score below 5 K
        if c["run"] == 0:
            return comfort
        flow = float(np.sum(cond)) / self.AIR_CAPACITY
        inside = float(np.average(t, weights=self.zone_area[group]))
        mixed = c["recirc"] * inside + (1.0 - c["recirc"]) * outside
        fan = flow * c["pressure"] * (2.0 - c["recirc"]) / 0.9
        chiller = flow * self.AIR_CAPACITY * max(mixed - float(sa[0]), 0.0) / 3.5
        return fan + chiller + self.parameters["gas_cost_ratio"] * float(np.sum(reheat)) + comfort

    # ---- D2: night-time excitation ----------------------------------------------------------------------------------
    def _choose_excited(self, group, temperature, free, low, high, max_flow, outside, water):
        choice = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        if choice["run"] == 1:
            return choice                         # cpu_b is controlling these zones: closed loop
        self._open[group] = True                  # air handler off: the zones float freely
        t = temperature[group]
        if not (self.excite and self.empty and self.step_count % self.excite_period < self.excite_on):
            return choice
        if np.any(t < self.parameters["standby_minimum"] + 2.0) or np.any(t > self.parameters["standby_maximum"] - 2.0):
            return choice                         # never push a zone towards its night limits
        if self.step_count % self.excite_period == 0:
            self._pulse = self.rng.choice([self.MIN_DAMPER, self.excite_damper], size=self.n_zones)
        damper = self._pulse[group]
        pressure = self.MIN_PRESSURE
        flow = damper * max_flow[group] * math.sqrt(pressure / self.DESIGN_PRESSURE)
        inside = float(np.average(t, weights=self.zone_area[group]))
        mixed = self.MAX_RECIRCULATION * inside + (1.0 - self.MAX_RECIRCULATION) * outside
        # fan only: setpoint at the top of its range so the coil does not cool, no reheat
        return {"run": 1, "pressure": pressure, "setpoint": 305.0, "recirc": self.MAX_RECIRCULATION, "damper": damper,
                "conductance": flow * self.AIR_CAPACITY, "supply": np.full(group.size, mixed),
                "reheat": np.zeros(group.size)}
