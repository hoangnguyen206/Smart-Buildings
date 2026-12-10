"""Proactive saving: the afternoon release of an empty room planned together with its night (the paper, Q2b).

ColdOccMPC (detector + cold night rule) with three extra knobs, used by tools/occupancy_oracle.py (arms px_*):
  drop_k      depth of the heating release: a flagged zone's lower comfort edge falls by drop_k K (evening_mode "drop").
  ramp_rate   gradual release: the lower edge falls at ramp_rate K per hour from the moment the zone is flagged, down to
              drop_k (None = the whole drop at once).
  lead_kappa  per-room warm-up: on nights with a warm-up line (lead_hours > 0), each zone's line starts earlier or later
              by its own deficit at closing: L_z = L * (1 + kappa * (mean zone temperature - T_z at closing) / 1 K),
              clipped to [0.5 L, 2 L]. A colder room starts warming earlier, as the coast-boost switch time of the
              planning view (Pontryagin) asks. kappa = 0 is the building-wide line.
"""
import numpy as np

from cold_occ import ColdOccMPC


class ProactiveMPC(ColdOccMPC):

    def __init__(self, building_meta_data, action_spec=None, ramp_rate=None, lead_kappa=0.0, **kw):
        self.ramp_rate = None if ramp_rate in (None, 0, 0.0) else float(ramp_rate)
        self.lead_kappa = float(lead_kappa)
        super().__init__(building_meta_data, action_spec, **kw)

    def reset(self):
        super().reset()
        self.flag_hour = np.full(self.n_zones, np.nan)            # clock hour at which each zone was flagged today
        self.closing_dev = None                                   # mean zone temperature - T_z at closing (K)
        self._px_open = False

    def _band(self, obs, temperature):
        low, high, now = super()._band(obs, temperature)
        temperature = np.asarray(temperature, dtype=float)
        hour = float(self._hour(obs))
        if now:
            self._px_open, self.closing_dev = True, None
            empty = self.tracker.empty
            new = empty & np.isnan(self.flag_hour)
            self.flag_hour[new] = hour
            if self.act and self.ramp_rate and self.evening_mode == "drop" and empty.any():
                since = np.clip(hour - self.flag_hour[empty], 0.0, None)
                low = np.array(low, dtype=float)
                low[empty] += self.drop_k - np.minimum(self.ramp_rate * since, self.drop_k)   # undo the step, ramp down
            return low, high, now
        if self._px_open:                                          # first step after closing: each zone's state
            self._px_open = False
            self.flag_hour[:] = np.nan
            self.closing_dev = float(np.mean(temperature)) - temperature
        lead = self.lead_hours or 0.0
        if self.lead_kappa == 0.0 or lead <= 0.0 or self.closing_dev is None or self.hol.get("holiday"):
            return low, high, now
        p = self.parameters
        remaining = self._hours_to_open(obs)
        if remaining > 2.0 * lead + 1.0:                          # far from opening: every zone still coasting
            return low, high, now
        lead_z = np.clip(lead * (1.0 + self.lead_kappa * self.closing_dev), 0.5 * lead, 2.0 * lead)
        progress = np.where(remaining <= 1.0, 1.0, np.clip(1.0 - (remaining - 1.0) / lead_z, 0.0, 1.0))
        low = p["standby_minimum"] + progress * (self.comfort_band[0] - p["standby_minimum"])
        low = low + np.where(progress > 0.0, p["comfort_margin"], 0.0)
        recovery = max(1.0, p["recovery_steps"])
        low = np.minimum(low, temperature + np.maximum((low - temperature) / recovery, 0.0))
        return low, high, now
