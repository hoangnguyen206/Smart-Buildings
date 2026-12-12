"""occ-gate-t2 (GatedOccMPC, return air by airflow) with every setting exposed for joint tuning (2026-12-01,
tools/tune_e2e.py).

TunedGatedMPC(meta, action_spec, gate_model=..., parameters={cpu_b knobs}, cold=(S, L), base=(S_b, 0), cold_below=-21.0,
              water_margin=2.0, water_headroom=0.7, **GatedOccMPC kwargs)
With the defaults it is GatedOccMPC(return_air="flow") exactly: the night rule's freezing test (outside minus the comfort
band's lower edge < cold_below) is night_chooser.COLD_BELOW = -21 K, and the hot-water constants are ObjectiveMPC's.
The gate's bars (0.987 cooling, 0.93 heating 1 K) and the tracker stay as given: they are break-evens, not tuned.

cold_min_hours (2026-12-03, default 0 = unchanged): use the cold option only when the night is longer than this many
hours (24 = weekends only). On weeknights the tuned cold option cost more than the base night on 25 of 30 cold Fairbanks
weeknights (tools/stop_final.py, sf1), while removing it costs 1.08% over whole months: it pays over weekends.
"""
import json
import os

import cold_occ
import gated_occ


class TunedGatedMPC(gated_occ.GatedOccMPC):

    def __init__(self, building_meta_data, action_spec=None, cold_below=-21.0, water_margin=2.0, water_headroom=0.7,
                 cold_min_hours=0.0, **kw):
        kw.setdefault("return_air", "flow")
        self.cold_below, self.cold_min_hours = float(cold_below), float(cold_min_hours)
        super().__init__(building_meta_data, action_spec, **kw)
        self.WATER_MARGIN, self.WATER_HEADROOM = float(water_margin), float(water_headroom)

    def choose(self, s):
        x = s["out_24h_mean"] - s["comfort_lo"]
        cold = x < self.cold_below and s["to_open"] > self.cold_min_hours
        return (self.cold_option if cold else self.base_option), x


class TunedColdOccMPC(cold_occ.ColdOccMPC):
    """ColdOccMPC (raw tracker, no gate) with the same tunable settings, return air by airflow: for re-logging the gate's
    calibration events under tuned settings (harness arm je_ with SB_TUNED set)."""

    def __init__(self, building_meta_data, action_spec=None, cold_below=-21.0, water_margin=2.0, water_headroom=0.7,
                 return_air="flow", cold_min_hours=0.0, **kw):
        self.RETURN_AIR = return_air
        self.cold_below, self.cold_min_hours = float(cold_below), float(cold_min_hours)
        super().__init__(building_meta_data, action_spec, **kw)
        self.WATER_MARGIN, self.WATER_HEADROOM = float(water_margin), float(water_headroom)

    def choose(self, s):
        x = s["out_24h_mean"] - s["comfort_lo"]
        cold = x < self.cold_below and s["to_open"] > self.cold_min_hours
        return (self.cold_option if cold else self.base_option), x


CPU_B_KEYS = ("comfort_margin", "precondition_hours", "recovery_steps", "comfort_cost", "gas_cost_ratio",
              "standby_maximum", "response_scale", "disturbance_rate", "hot_water_target")


def tuned_kwargs(values=None):
    """Policy kwargs from the 15 tuned values (dict, or the JSON file named by SB_TUNED); {} when neither is given."""
    if values is None:
        path = os.environ.get("SB_TUNED")
        if not path:
            return {}
        values = json.loads(open(path).read())
    return dict(parameters={k: float(values[k]) for k in CPU_B_KEYS},
                cold=(float(values["cold_S"]), float(values["cold_L"])), base=(float(values["base_S"]), 0.0),
                cold_below=float(values["cold_below"]), water_margin=float(values["water_margin"]),
                water_headroom=float(values["water_headroom"]))
