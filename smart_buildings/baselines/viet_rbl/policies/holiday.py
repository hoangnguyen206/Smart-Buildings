"""finegrid + holiday detector: on a scheduled workday that nobody comes to, hold the empty-building band.

Comfort regret is occupancy-weighted per zone and 0 when the building is empty (reward/base_setpoint_energy_carbon_reward
`_sum_zone_productivities`). Occupants skip weekends *and US federal holidays* (conversion_utils.is_work_day), but the
comfort schedule only skips holidays listed in the config, and no scenario lists any. So on a weekday holiday
`comfort_mode_now` is on all day with zero occupants, and every joule spent keeping the band is wasted (EXPERIMENT_LOG
2026-11-08: one holiday ≈ 3% of a scenario's month under nightq). Idea from penguin069's "Empty Day Consistent Model".

The policy sees no date, only `num_occupants` (building total). Occupants arrive from the start of the comfort period,
each with probability 1/36 per 5-min step (RandomizedArrivalDepartureOccupancy, arrivals 6-12 h; p = 1 / half the
window). With at least one occupant per zone, a normal day shows nobody after k steps with probability
(35/36)^(k * zones); `confirm_steps` picks the smallest k that keeps this under FALSE_ALARM. After k empty comfort
steps the day is declared empty and cpu_b gets the empty-building band (standby limits); anyone arriving ends it at once.
The schedule mode itself is passed on unchanged, so the zone model keeps its usual daytime drift.
"""
import math

import numpy as np

from fine_grid import FineGridMPC

ARRIVAL_P = 1.0 / 36.0
FALSE_ALARM = 1e-3


def confirm_steps(n_zones, false_alarm=FALSE_ALARM):
    """Empty comfort steps before declaring a holiday, for at least one occupant per zone."""
    k = math.log(false_alarm) / (max(n_zones, 1) * math.log(1.0 - ARRIVAL_P))
    return int(np.clip(math.ceil(k), 6, 36))


def holiday_band(pol, confirm):
    """Wrap pol._band with the empty-day detector (state kept in the closure, updated once per policy step)."""
    inner = pol._band
    index = pol.field_names.index("num_occupants") if "num_occupants" in pol.field_names else None
    state = dict(step=None, zero=0, seen=False, holiday=False)

    def band(obs, temperature):
        low, high, now = inner(obs, temperature)
        if index is None:
            return low, high, now
        if state["step"] != pol.step_count:
            state["step"] = pol.step_count
            if not now:
                state.update(zero=0, seen=False, holiday=False)
            else:
                occupants = float(obs[index])
                if not np.isfinite(occupants) or occupants > 0.5:
                    state.update(seen=True, holiday=False)
                elif not state["seen"]:
                    state["zero"] += 1
                    state["holiday"] = state["zero"] > confirm
        if now and state["holiday"]:
            p = pol.parameters
            return np.full(pol.n_zones, p["standby_minimum"]), np.full(pol.n_zones, p["standby_maximum"]), now
        return low, high, now
    band.state = state
    return band


class HolidayMPC(FineGridMPC):
    """FineGridMPC (submission finegrid) + the holiday detector. confirm=None: from the zone count."""

    def __init__(self, building_meta_data, action_spec=None, confirm=None, **kw):
        super().__init__(building_meta_data, action_spec, **kw)
        self.confirm = confirm_steps(self.n_zones) if confirm is None else int(confirm)
        self._band = holiday_band(self, self.confirm)
