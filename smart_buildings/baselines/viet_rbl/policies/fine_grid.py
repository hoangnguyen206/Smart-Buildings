"""nightq with a finer one-step search: cpu_b's AHU action solved over 252 candidates instead of 22.

cpu_b solves each AHU's 5-minute action by enumeration: supply-air targets x {recirculation at its 0.7 maximum, the
economizer mix that lands on the target}, each closed-form inverted to the band edges, argmin of its one-step objective.
Its grid has 11 targets (2-3 K apart) and only two recirculation choices. Here: 0.5 K targets (42) and four more fixed
recirculation levels when the outside air is cooler (an economizer mix between "just enough to hit the target" and the
maximum). Same model, same objective; only the search is finer. Checked in closed loop with tools/grid_oracle.py.
"""
import numpy as np

from night_chooser import NightChooserMPC

FINE_TARGETS = tuple(float(t) for t in np.arange(285.0, 305.01, 0.5))
FINE_RECIRCULATION = (0.0, 0.2, 0.4, 0.55)


class FineGridMPC(NightChooserMPC):
    """NightChooserMPC (submission nightq) with the fine candidate grid."""
    SUPPLY_TARGETS = FINE_TARGETS
    EXTRA_RECIRCULATION = FINE_RECIRCULATION
