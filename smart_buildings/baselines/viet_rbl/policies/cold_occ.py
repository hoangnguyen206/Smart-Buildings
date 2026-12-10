"""occ-det (DetectorMPC, LB 0.00990) with the learned night chooser replaced by the one-threshold cold rule.

Same test as night_chooser.ColdRuleMPC: on a cold closing (outside more than 21 K below the comfort band's lower edge)
use the cold option for the night, otherwise the default (S 278, L 0). The cold option is configurable, for the
wide-grid test of 2026-11-11 (EXPERIMENT_LOG): S 276 L 4 is the original rule; S 270 L 6 was the best on the 22
freezing nights of the wide grid (Kaggle nw1-5).
"""
from night_chooser import COLD_BELOW, DEFAULT
from occupancy_detector import DetectorMPC


class ColdOccMPC(DetectorMPC):

    def __init__(self, building_meta_data, action_spec=None, cold=(270.0, 6.0), base=None, **kw):
        self.cold_option = tuple(float(v) for v in cold)
        self.base_option = DEFAULT if base is None else tuple(float(v) for v in base)   # ablation: other nights' knobs
        kw.setdefault("threshold", 4.0)                  # occ-det's detector settings
        kw.setdefault("gap", 2.0)
        super().__init__(building_meta_data, action_spec, model=None, **kw)

    def choose(self, s):
        x = s["out_24h_mean"] - s["comfort_lo"]
        return (self.cold_option if x < COLD_BELOW else self.base_option), x
