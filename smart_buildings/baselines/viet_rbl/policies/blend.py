"""Two public controllers behind our policy interface, and a blend of them.

- CpuBPolicy: danielwuu's model-based controller with its neural drift correction ("alpha075",
  public LB 0.01062). Code in policies/ext/cpu_b/, decoded from the notebook's _ARCHIVE.
- RLPolicy: alexchilton's residual PPO on the zt rule (version 12 weights; version 10 had public LB 0.01132).
  Code and weights in policies/ext/rl/, from the dataset alexchilton/smart-buildings-residual-rl.
- BlendPolicy: picks ONE of the two per episode from the first observation and keeps it.
  Each controller keeps internal state (PI integrals, learned disturbances) that assumes its own
  actions were applied, so switching mid-episode or averaging actions would corrupt that state.

torch is needed only for RLPolicy. Locally it is borrowed from another venv with the same Python
(env SB_TORCH_SITE) by appending that site-packages to sys.path, so nothing is installed.
"""

import os
import sys
from pathlib import Path

import numpy as np

EXT = Path(__file__).resolve().parent / "ext"
TORCH_SITE = os.environ.get("SB_TORCH_SITE", "")   # site-packages of another Python 3.12 venv that has torch

CPU_B_GUARDS = {"alpha": 0.75, "correction_limit": 0.25, "disagreement_limit": 0.15}


def _validate_action(action, spec):
    """Clip into the action space, like smart_buildings.evaluate.validate_action."""
    c, d = spec["continuous_action"], spec["discrete_action"]
    return {"continuous_action": np.clip(action["continuous_action"], c.low, c.high).astype(np.float32),
            "discrete_action": np.clip(action["discrete_action"], d.low, d.high).astype(np.int32)}


def make_cpu_b(meta, spec, hotwater_boost=False, parameters=None):
    """parameters: overrides for TransferPolicy.DEFAULTS (policies/ext/cpu_b/policy.py); None = as published."""
    sys.path.insert(0, str(EXT / "cpu_b"))
    from round2.runtime import ResidualEnsemble, ResidualPolicy
    ens = ResidualEnsemble([EXT / "cpu_b" / "member_0.npz", EXT / "cpu_b" / "member_1.npz"])
    if hotwater_boost:
        from conditional_hotwater import ConditionalHotWaterPolicy
        return ConditionalHotWaterPolicy(meta, spec, ensemble=ens, **CPU_B_GUARDS)
    return ResidualPolicy(meta, spec, parameters=parameters, ensemble=ens, **CPU_B_GUARDS)


_RL_CACHE = {}


def make_rl(meta, spec):
    if "torch" not in sys.modules and TORCH_SITE and Path(TORCH_SITE).is_dir() and TORCH_SITE not in sys.path:
        sys.path.append(TORCH_SITE)
    sys.path.insert(0, str(EXT / "rl"))
    import torch
    from skynet.policy import SkynetPolicy, load
    torch.set_num_threads(1)
    if "net" not in _RL_CACHE:
        _RL_CACHE["net"] = load(EXT / "rl" / "skynet.pt")
    net, params, scale, latch = _RL_CACHE["net"]
    from smart_buildings.baselines.pid_plus import PIDWaterResetPolicy  # only used by the non-zt base
    return SkynetPolicy(meta, spec, net, params, scale, PIDWaterResetPolicy, _validate_action, latch)


class CpuBPolicy:
    def __init__(self, building_meta_data, action_spec, hotwater_boost=False, parameters=None):
        self.p = make_cpu_b(building_meta_data, action_spec, hotwater_boost, parameters)

    def get_action(self, obs):
        return self.p.get_action(obs)


class RLPolicy:
    def __init__(self, building_meta_data, action_spec):
        self.p = make_rl(building_meta_data, action_spec)

    def get_action(self, obs):
        return self.p.get_action(obs)
