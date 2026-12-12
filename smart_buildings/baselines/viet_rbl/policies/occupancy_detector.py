"""holiday + a per-zone "everyone has left" detector: zones whose occupants have gone home stop being cooled.

The comfort term of the score averages the band shortfall over the people present each step, so a zone nobody is in
has no comfort weight. Occupants leave between 13:00 and 19:00 and do not come back the same day. With the true
occupancy (tools/occupancy_oracle.py, a cheat) relaxing the cooling limit of zones whose occupants have all left saves
2.1% of the score on the 30 training scenarios (EXPERIMENT_LOG 2026-11-10).

The policy sees only the building's head count. Each person adds 70 W to their zone, which cpu_b's zone model does not
know, so it shows in the model's one-step error ("remaining" in cpu_b's _learn): when the head count drops, the zones
that just lost a person show a negative jump in that error.
"""
import numpy as np

from holiday import HolidayMPC

# P(the departure went to this zone) from the detector's score and its lead over the runner-up, binned and smoothed
# ((k + 1) / (n + 2)), made monotone in both. Built from 4,617 departures on 8 training scenarios x 12 days
# (EXPERIMENT_LOG 2026-11-11); leave-one-scenario-out, assignments it rates above 0.995 were right 99.7% of the time.
SCORE_EDGES, GAP_EDGES = (2.0, 3.0, 4.0, 5.0, 7.0), (1.0, 2.0, 3.0)
CALIBRATION = np.array([[0.6179, 0.9693, 0.9693, 0.9693], [0.6179, 0.9693, 0.9705, 0.9705],
                        [0.6795, 0.9693, 0.9723, 0.9959], [0.7083, 0.9693, 0.9723, 0.9959],
                        [0.7083, 0.9693, 0.9780, 0.9959], [0.7083, 0.9693, 0.9780, 0.9984]])


# The same table for the whitened score (tools/detector_learned.py; 1,384 single departures, 8 scenarios x 12 days, in sample).
SCORE_EDGES_W = (2.0, 3.0, 4.0, 5.0, 7.0)
CALIBRATION_W = np.array([[0.7, 0.7, 0.7, 0.7], [0.7143, 0.7143, 0.75, 0.75], [0.7143, 0.9091, 0.9333, 0.9333],
                          [0.7143, 0.913, 0.9333, 0.9737], [0.7143, 0.913, 0.9333, 0.9962],
                          [0.7143, 0.913, 0.9333, 0.9962]])


def assignment_probability(score, gap, whitened=False):
    table, edges = (CALIBRATION_W, SCORE_EDGES_W) if whitened else (CALIBRATION, SCORE_EDGES)
    return float(table[np.searchsorted(edges, score, side="right"), np.searchsorted(GAP_EDGES, gap, side="right")])


class LeaveTracker:
    """Which zones have all their occupants gone for the day, from the head count and cpu_b's one-step model error.

    Measured on 8 training scenarios x 12 days (tools/occupancy_log.py, 1,427 single departures): the zone a person
    left shows a negative step in its model error one step after the head count drops. Scoring each candidate zone by
    err[t+1] - mean(err[t-1], err[t]), in units of the zone's own noise, ranks the true zone first 90% of the time
    (97% on the more confident half; a longer window is worse: the step is fast, the noise slow).

    Arrivals are tracked the same way (head count up, positive step; 78% top-1 among zones not yet full). An event
    is assigned to the best candidate only if its score is clear and clearly ahead of the runner-up; otherwise it is
    dropped (missing an empty zone is cheap, calling an occupied zone empty costs comfort). Nobody arrives after
    13:00 and nobody returns, so a head-count drop is always a departure; everything resets when the comfort period
    ends. `cap` = people per zone (the same in every zone; DetectorMPC infers it from the largest head count seen).
    rule "cap":   departures go to any zone not yet empty; a zone is empty after `cap` assigned departures.
    rule "track": departures go only to zones with a detected arrival still inside (arrivals - departures > 0); a zone
                  is empty when all its detected arrivals have left and it got `cap` arrivals, or (loose) at least one.
    """

    def __init__(self, cap, threshold=3.0, gap=1.5, noise_rate=0.01, rule="cap", loose=False, whitened=False):
        self.whitened = bool(whitened)
        self.cap = np.asarray(cap, dtype=float)
        self.threshold, self.gap, self.noise_rate = float(threshold), float(gap), float(noise_rate)
        self.rule, self.loose = rule, bool(loose)
        n = len(self.cap)
        self.noise = np.full(n, np.nan)
        self.noise2 = np.full(n, np.nan)                          # second signal (DetectorMPC signal="both")
        self.came, self.left, self.prob = np.zeros(n), np.zeros(n), np.ones(n)
        self.empty = np.zeros(n, dtype=bool)
        self.prev_err, self.prev_count, self.pending = None, None, None
        self.prev_err2 = None

    def _assign(self, err, k, base, sign, cand, err2=None, base2=None):
        """Up to k (zone, score, lead over the runner-up) from cand with the clearest step of the given sign (+1 arrival,
        -1 departure). With a second signal the score is (score_1 + score_2) / sqrt(2)."""
        if len(cand) <= k:
            return []
        score = sign * (err[cand] - base[cand]) / np.maximum(self.noise[cand] * 1.25, 1e-6)
        if err2 is not None and base2 is not None:
            score2 = sign * (err2[cand] - base2[cand]) / np.maximum(self.noise2[cand] * 1.25, 1e-6)
            score = (score + score2) / np.sqrt(2.0)
        order = np.argsort(-score)
        picks = [(cand[order[j]], score[order[j]], score[order[j]] - score[order[k]]) for j in range(k)]
        return [x for x in picks if x[1] >= self.threshold and x[2] >= self.gap]

    def update(self, err, count, now, err2=None):
        err = np.asarray(err, dtype=float)
        err2 = None if err2 is None else np.asarray(err2, dtype=float)
        if self.prev_err is not None and now:                     # running noise scale: mean |step change| of the error
            change = np.abs(err - self.prev_err)
            self.noise = np.where(np.isnan(self.noise), change, (1 - self.noise_rate) * self.noise
                                  + self.noise_rate * change)
            if err2 is not None and self.prev_err2 is not None:
                change2 = np.abs(err2 - self.prev_err2)
                self.noise2 = np.where(np.isnan(self.noise2), change2, (1 - self.noise_rate) * self.noise2
                                       + self.noise_rate * change2)
        if self.pending is not None and now:
            k, base, sign, base2 = self.pending
            if sign > 0:
                for z, _, _ in self._assign(err, k, base, +1, np.flatnonzero(self.came < self.cap), err2, base2):
                    self.came[z] += 1
            else:
                inside = self.came - self.left > 0.5
                cand = np.flatnonzero(inside if self.rule == "track" else ~self.empty)
                for z, sc, lead in self._assign(err, k, base, -1, cand, err2, base2):
                    self.left[z] += 1
                    self.prob[z] *= assignment_probability(sc, lead, self.whitened)
                    if self.rule == "track":
                        full = self.came[z] >= self.cap[z] or self.loose
                        self.empty[z] = full and self.left[z] >= self.came[z]
                    else:
                        self.empty[z] = self.left[z] >= self.cap[z]
        self.pending = None
        if not now:
            self.came[:], self.left[:], self.prob[:], self.empty[:] = 0, 0, 1, False
        elif self.prev_count is not None and self.prev_err is not None and abs(count - self.prev_count) > 0.5:
            self.pending = (int(round(abs(count - self.prev_count))), 0.5 * (self.prev_err + err),
                            1 if count > self.prev_count else -1,
                            None if err2 is None or self.prev_err2 is None else 0.5 * (self.prev_err2 + err2))
        self.prev_err, self.prev_count = err, count
        self.prev_err2 = err2
        return self.empty

    @property
    def p_empty(self):
        """P(nobody in the zone) for zones called empty (product of their departures' assignment probabilities), else 0."""
        return np.where(self.empty, self.prob, 0.0)


class DetectorMPC(HolidayMPC):
    """holiday + LeaveTracker. While the comfort period is on, zones the tracker calls empty get a raised upper limit.
    relax "hard":  the standby upper limit (no cooling), or both standby limits with evening_mode "cool".
    relax "price": the upper limit is raised by the drift at which the expected comfort cost of one more step equals
                   the cooling it saves, with the score's own prices:
                       P(empty) x (cooling power the zone needs, in electric W) x (score per electric W)
                     = (1 - P(empty)) x 0.6 / 5 K x (people in the zone / people in the building) x drift
                   so a certain zone drifts freely, a doubtful one a little, and less as the building empties (the
                   comfort term averages over the people present). Cooling power from cpu_b's own model: the zone's
                   free warming per step x 1000 / response, at chiller COP 3.5.
    act=False: tracker runs but does not act (the policy is holiday; `remaining` is exposed for logging).
    gate=(K, until_hour[, heat_side]): a zone newly flagged before until_hour while within K of a comfort edge it is being
                   held at (the upper edge; also the lower one when the heating limit is released too) is not released
                   for the rest of the day. Offline on the dt1 traces (EXPERIMENT_LOG 2026-11-23): 34 of
                   44 wrong flags hit zones at the cooling limit and carry 98% of the wrong-flag cost.

    The holiday detector is re-implemented here as a method (holiday.py wraps _band in a closure bound to the policy,
    which a deepcopy does not follow); same rule, same confirm_steps."""

    def __init__(self, building_meta_data, action_spec=None, act=True, evening_mode="warm", threshold=3.0, gap=1.5,
                 relax="hard", early=None, whiten=False, whiten_phi=None, drop_k=3.0, cool_k=None, gate=None,
                 signal="err", **kw):
        self.act, self.evening_mode, self.threshold, self.gap = bool(act), evening_mode, float(threshold), float(gap)
        self.gate = None if gate is None else tuple(float(v) for v in gate)   # (K, until_hour[, heat side]), class doc
        # signal "both": the tracker also scores the zone temperature change per step and combines the two scores
        # (Stouffer). cpu_b's model error is ~3x noisier in heated zones, which hides their departures (log 2026-11-24:
        # recall 8% -> 38% on heated zones, precision 98.7%, offline replay of 7 cold scenarios)
        self.signal = signal
        # whiten: the tracker scores the AR(1) innovation of the model error (err - phi_z * previous err, phi_z fitted
        # online per zone over comfort steps) instead of the error: the model error is slow and the departure step
        # is fast (tools/detector_window.py: top-1 zone accuracy 91% -> 96%; tools/detector_frontier.py)
        self.whiten = bool(whiten)
        self.whiten_phi = None if whiten_phi is None else float(whiten_phi)   # constant phi (None: fitted online per zone)
        self.drop_k = float(drop_k)      # evening_mode "drop": a flagged zone's heating limit also falls by drop_k K
        self.cool_k = None if cool_k is None else float(cool_k)   # partial release: cooling limit + cool_k K (None: standby max)
        # early = (threshold, gap, until_hour): looser assignment before until_hour, when a wrong flag is diluted over
        # more people present and more hours of cooling are left to save (None = the same thresholds all day)
        self.early = None if early is None else tuple(float(v) for v in early)
        self.relax_mode = relax                                   # (cpu_b has its own `relax`)
        super().__init__(building_meta_data, action_spec, **kw)
        del self._band                                            # use the method below, not holiday's closure
        self.occupant_index = (self.field_names.index("num_occupants") if "num_occupants" in self.field_names
                               else None)

    def reset(self):
        super().reset()
        self.remaining = np.zeros(self.n_zones)
        self.max_count, self.count, self.now = 0.0, 0.0, False
        self.hol = dict(step=None, zero=0, seen=False, holiday=False)
        self.tracker = LeaveTracker(np.full(self.n_zones, 2.0), self.threshold, self.gap, whitened=self.whiten)
        self.zone_watts = np.zeros(self.n_zones)                  # electric W each zone costs (last action)
        self.saving_watts = np.zeros(self.n_zones)                # zone_watts when the zone was flagged
        self.drift_allowed = np.zeros(self.n_zones)
        self.flagged = np.zeros(self.n_zones, dtype=bool)
        self.held = np.zeros(self.n_zones, dtype=bool)            # flagged but kept in band by the gate (today)
        self.flag_step = None
        self.phi_xy, self.phi_xx, self.prev_err = np.zeros(self.n_zones), np.zeros(self.n_zones), None

    def _choose_ahu(self, group, temperature, free, low, high, max_flow, outside, water):
        c = super()._choose_ahu(group, temperature, free, low, high, max_flow, outside, water)
        flow = c["conductance"] / self.AIR_CAPACITY
        if c["run"] and flow.sum() > 0:                           # the same fan and chiller formulas as cpu_b's search
            inside = float(np.average(temperature[group], weights=self.zone_area[group]))
            mixed = c["recirc"] * inside + (1.0 - c["recirc"]) * float(outside)
            fan = flow.sum() * c["pressure"] * (2.0 - c["recirc"]) / 0.9
            chiller = flow.sum() * self.AIR_CAPACITY * max(mixed - float(c["supply"][0]), 0.0) / 3.5
            self.zone_watts[group] = (fan + chiller) * flow / flow.sum()
        else:
            self.zone_watts[group] = 0.0
        return c

    def get_action(self, obs):
        o = np.asarray(obs, dtype=float).reshape(-1)
        if self.occupant_index is not None and np.isfinite(o[self.occupant_index]):
            self.count = float(o[self.occupant_index])
            self.max_count = max(self.max_count, self.count)
        self.now = bool(o[self.comfort_now_index] > 0.5)
        if self.max_count > 0:                                    # people per zone: the same in every zone
            self.tracker.cap[:] = max(1.0, float(np.ceil(self.max_count / self.n_zones - 0.3)))
        if self.early is not None:
            loose = self._hour(o) < self.early[2]
            self.tracker.threshold = self.early[0] if loose else self.threshold
            self.tracker.gap = self.early[1] if loose else self.gap
        return super().get_action(obs)

    def _band(self, obs, temperature):
        low, high, now = super(HolidayMPC, self)._band(obs, temperature)
        h, p = self.hol, self.parameters
        if self.flag_step != self.step_count:                    # once per step: freeze the cost of newly flagged zones
            self.flag_step = self.step_count
            new = self.tracker.empty & ~self.flagged
            self.saving_watts[new] = self.zone_watts[new]         # from the last action, before the zone drifts
            if not now:
                self.held[:] = False
            elif self.gate is not None and new.any() and self._hour(obs) < self.gate[1]:
                T = np.asarray(temperature, dtype=float).reshape(-1)
                lo_c, hi_c = self.comfort_band
                near = T >= hi_c - self.gate[0]
                heat_side = self.gate[2] > 0 if len(self.gate) > 2 else True
                if heat_side and self.evening_mode in ("cool", "drop"):   # the heating limit is released too
                    near |= T <= lo_c + self.gate[0]
                self.held |= new & near
            self.flagged = self.tracker.empty.copy()
        if self.occupant_index is not None and h["step"] != self.step_count:     # holiday.holiday_band, as a method
            h["step"] = self.step_count
            if not now:
                h.update(zero=0, seen=False, holiday=False)
            elif not np.isfinite(self.count) or self.count > 0.5:
                h.update(seen=True, holiday=False)
            elif not h["seen"]:
                h["zero"] += 1
                h["holiday"] = h["zero"] > self.confirm
        if now and h["holiday"]:
            return np.full(self.n_zones, p["standby_minimum"]), np.full(self.n_zones, p["standby_maximum"]), now
        empty = self.tracker.empty & ~self.held
        if now and self.act and empty.any():
            low = np.array(np.broadcast_to(low, (self.n_zones,)), dtype=float)
            high = np.array(np.broadcast_to(high, (self.n_zones,)), dtype=float)
            if self.relax_mode == "price":
                prob = np.clip(self.tracker.p_empty, 0.0, 0.9999)
                watts = self.saving_watts
                per_watt = self.rates.per_watt(self._hour(obs), self._workday(obs))[0]
                per_kelvin = 0.6 / 5.0 * self.tracker.cap / max(self.count, 1.0)
                drift = prob / (1.0 - prob) * watts * per_watt / per_kelvin
                self.drift_allowed = np.where(empty, drift, 0.0)
                high[empty] = np.minimum(high[empty] + drift[empty], np.maximum(high[empty], p["standby_maximum"]))
            else:
                if self.cool_k is None:
                    high[empty] = p["standby_maximum"]
                else:                                              # a wrong flag on a zone held at its
                    high[empty] = np.minimum(high[empty] + self.cool_k,  # cooling limit costs 7-10x more comfort (log 11-21)
                                             np.maximum(high[empty], p["standby_maximum"]))
                if self.evening_mode == "cool":
                    low[empty] = p["standby_minimum"]
                elif self.evening_mode == "drop":                 # a milder heating release than the standby floor, which
                    low[empty] = low[empty] - self.drop_k          # the night chooser sets (265 K on freezing nights)
        return low, high, now

    def _learn(self, observed):
        """The raw one-step model error per zone (as cpu_b's _learn computes it), then the usual _learn."""
        delay = int(self.parameters["observation_delay"])
        self.remaining = np.zeros(self.n_zones)
        if self.previous_observed is not None and len(self.history) > delay:
            applied = list(self.history)[-(delay + 1)]
            power = (applied["conductance"] * (applied["supply"] - observed) + applied["reheat"]) / 1000.0
            x = np.column_stack((self._features(self.previous_observed, applied["outside"], applied["mode"],
                                                applied["slow"]), power))
            self.remaining = np.clip(observed - self.previous_observed, -15.0, 15.0) - np.einsum("ij,ij->i", self.theta, x)
        err = self.remaining
        if self.whiten:
            if not self.now:
                self.prev_err = None
            elif self.whiten_phi is not None:                       # constant phi (0.9-1.0 all work offline: 0.984 +- 0.01)
                if self.prev_err is not None:
                    err = self.remaining - self.whiten_phi * self.prev_err
                self.prev_err = self.remaining.copy()
            else:
                if self.prev_err is not None:                       # forgetting-factor least squares for phi_z
                    self.phi_xy = 0.9995 * self.phi_xy + self.prev_err * self.remaining
                    self.phi_xx = 0.9995 * self.phi_xx + self.prev_err ** 2
                    err = self.remaining - self.phi_xy / np.maximum(self.phi_xx, 1e-12) * self.prev_err
                self.prev_err = self.remaining.copy()
        err2 = None
        if self.signal == "both":                                   # zone temperature change since the last step
            prev = self.previous_observed
            err2 = np.zeros(self.n_zones) if prev is None else np.asarray(observed, float) - np.asarray(prev, float)
        self.tracker.update(err, self.count, self.now, err2)
        super()._learn(observed)
