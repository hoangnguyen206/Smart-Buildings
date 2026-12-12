"""Confidence-gated occupancy release (2026-11-25): the deployed controller (cold_occ.ColdOccMPC: night rule + holiday +
departure tracker) with the combined detector input (signal "both"), whose releases are decided by a CALIBRATED
P(zone vacant) instead of the tracker's raw thresholds.

Why: the raw tracker's flags were right 86-92% of the time at the cooling limit (break-even 98.7%)
and every release variant netted ~0 (EXPERIMENT_LOG 2026-11-21..24). A shallow boosted-tree model on what the policy
sees at the departure (score parts, lead, distance to the cooling limit, head count, zone power, ...; policies/occ_gate
FEATURES), fitted on 30 training scenarios, is right 99.1-100% at P >= 0.987 on each held-out building. In closed loop
(od3, 30 x 30 days, each building run with the model fitted WITHOUT it; vs the rule): cooling free at P >= 0.987 +
heating -1 K at P >= 0.93 -> -0.60% [-1.06, -0.26] with tracker 2/0.5, -0.54% [-0.96, -0.25] (worst +0.33%) with 3/1.5.

GatedOccMPC(building_meta_data, action_spec, gate_model=<json from tools/confidence_gate.py fit>,
            cool=[[p_min, K or None (free)], ...], heat=[[p_min, K], ...], threshold=3.0, gap=1.5,
            return_air="area" | "flow", **ColdOccMPC kwargs)
Defaults = od3 arm jq_c987h93s. For a submission use gate_all.json (fitted on all 6 training buildings).
"""
import cold_occ
import occ_gate


class GatedOccMPC(cold_occ.ColdOccMPC):
    def __init__(self, building_meta_data, action_spec=None, gate_model=None, cool=((0.987, None),),
                 heat=((0.93, 1.0),), threshold=3.0, gap=1.5, return_air="area", **kw):
        if gate_model is None:
            raise ValueError("gate_model: path to a gate JSON (tools/confidence_gate.py fit)")
        if return_air not in ("area", "flow"):
            raise ValueError("return_air: 'area' (cpu_b) or 'flow' (the simulator's VAV-airflow mixing)")
        self.RETURN_AIR = return_air             # cpu_b's return-air model (policies/ext/cpu_b/policy.py, 2026-11-25)
        kw.setdefault("cold", (265.0, 8.0))
        kw.setdefault("base", (278.0, 0.0))
        kw.setdefault("early", (float(threshold), float(gap), 16.0))
        kw.setdefault("signal", "both")
        kw.setdefault("evening_mode", "drop")
        super().__init__(building_meta_data, action_spec, threshold=float(threshold), gap=float(gap), **kw)
        cfg = dict(cool=[(float(p), None if k is None else float(k)) for p, k in cool],
                   heat=[(float(p), float(k)) for p, k in heat])
        occ_gate.install_gate(self, occ_gate.load(gate_model), cfg)
