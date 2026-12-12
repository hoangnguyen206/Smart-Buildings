"""NumPy-only residual dynamics and guarded integration with round one.

Features are captured BEFORE an environment transition. Training labels are
read AFTER it, from the reward computation the environment already performed.
No scenario identifiers, future weather, or hidden files are policy inputs.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
from policy import TransferPolicy as BaselinePolicy

BASE_SHA = "185eccbe60fdfc3728b03ecf834de9a2e58943d241d25ce16a1012a043bb33f6"
FEATURES = (
    "temperature", "outside", "group_delta", "slow_delta", "sensor_delta",
    "base_drift", "observer_residual", "observer_error", "log_area", "ua",
    "response", "comfort_now", "comfort_soon", "hour_sin", "hour_cos",
    "log_episode_step", "lower_gap", "upper_gap",
)

def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def features(policy, temperature, outside, mode, base_drift):
    n = policy.n_zones
    obs = policy._r2_obs
    hour = policy._hour(obs) * np.pi / 12.0
    soon = float(obs[policy.comfort_soon_index] > 0.5) if policy.comfort_soon_index is not None else float(mode)
    sensor = policy._zone_temperatures(obs)
    return np.column_stack((
        (temperature - 295.0) / 10.0, (outside - 285.0) / 20.0,
        (policy._group_temperature(temperature) - temperature) / 5.0,
        (policy.slow_temperature - temperature) / 5.0, (sensor - temperature) / 5.0,
        base_drift, policy.residual, policy.model_error,
        np.log1p(policy.zone_area) / 5.0, policy.zone_ua / 100.0, policy.theta[:, 5],
        np.full(n, float(mode)), np.full(n, soon),
        np.full(n, np.sin(hour)), np.full(n, np.cos(hour)),
        np.full(n, np.log1p(policy.step_count) / 10.0),
        (policy.comfort_band[0] - temperature) / 5.0,
        (policy.comfort_band[1] - temperature) / 5.0,
    )).astype(np.float32)


class ResidualEnsemble:
    """Safe numeric NPZ export; no pickle or torch import at inference time."""
    def __init__(self, paths):
        self.members = []
        for path in paths:
            with np.load(path, allow_pickle=False) as archive:
                member = {key: archive[key].copy() for key in archive.files}
            if member['schema'].item() != '|'.join(FEATURES) or member['base_sha'].item() != BASE_SHA:
                raise ValueError('Residual model schema or baseline hash mismatch')
            for key in ('mean', 'std', 'minimum', 'maximum'):
                if member[key].shape != (len(FEATURES),) or not np.isfinite(member[key]).all():
                    raise ValueError(f'Invalid model normalization: {key}')
            if np.any(member['std'] <= 0):
                raise ValueError('Model standard deviations must be positive')
            previous = len(FEATURES)
            for i in range(3):
                w, b = member[f'w{i}'], member[f'b{i}']
                if w.ndim != 2 or w.shape[1] != previous or b.shape != (w.shape[0],):
                    raise ValueError('Invalid layer dimensions')
                if not np.isfinite(w).all() or not np.isfinite(b).all():
                    raise ValueError('Non-finite model weights')
                previous = w.shape[0]
            if previous != 1:
                raise ValueError('Expected scalar residual output')
            self.members.append(member)
        if len(self.members) < 2:
            raise ValueError('At least two independently trained models are required')

    def predict(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != len(FEATURES):
            raise ValueError('Feature shape mismatch')
        valid = np.isfinite(x).all(axis=1)
        predictions = []
        for model in self.members:
            padding = np.maximum(0.10, 0.10 * (model['maximum'] - model['minimum']))
            valid &= ((x >= model['minimum'] - padding) & (x <= model['maximum'] + padding)).all(axis=1)
            z = (np.nan_to_num(x) - model['mean']) / model['std']
            valid &= (np.abs(z) <= 8.0).all(axis=1)
            z = np.clip(z, -8.0, 8.0)
            for i in range(3):
                z = z @ model[f'w{i}'].T + model[f'b{i}']
                if i < 2:
                    z = z / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
            predictions.append(2.0 * np.tanh(z[:, 0] / 2.0))
        stack = np.stack(predictions)
        valid &= np.isfinite(stack).all(axis=0)
        return np.mean(stack, axis=0), np.std(stack, axis=0), valid


class ResidualPolicy(BaselinePolicy):
    """Bounded model correction with an exact alpha=0 baseline fallback.

    Ensemble disagreement is a heuristic guard, NOT calibrated uncertainty or
    a proof of closed-loop safety. Promotion requires paired simulator tests.
    """
    def __init__(self, building_meta_data, action_spec=None, parameters=None,
                 ensemble=None, alpha=0.25, correction_limit=0.25,
                 disagreement_limit=0.15):
        if not 0 <= alpha <= 1 or not 0 < correction_limit <= 1 or disagreement_limit <= 0:
            raise ValueError('Invalid residual guard parameters')
        if alpha > 0 and ensemble is None:
            raise ValueError('Positive alpha requires a trained ensemble')
        self.ensemble = ensemble
        self.alpha = float(alpha)
        self.correction_limit = float(correction_limit)
        self.disagreement_limit = float(disagreement_limit)
        self.record = None
        super().__init__(building_meta_data, action_spec, parameters)

    def reset(self):
        super().reset()
        self.record = None
        self._drift_calls = 0

    def get_action(self, obs):
        self._r2_obs = np.asarray(obs, dtype=float).reshape(-1).copy()
        self._drift_calls = 0
        self.record = None
        action = super().get_action(obs)
        if self.record is None:
            raise RuntimeError('Baseline drift integration contract changed')
        self.record['applied'] = {key: np.array(self.history[-1][key], copy=True)
                                  for key in ('conductance', 'supply', 'reheat')}
        return action

    def _free_drift(self, temperature, outside, mode):
        base = super()._free_drift(temperature, outside, mode)
        self._drift_calls += 1
        # Leave the baseline's one-step delayed-observation correction alone.
        expected = 2 if self.history and int(self.parameters['observation_delay']) == 1 else 1
        if self._drift_calls != expected:
            return base
        x = features(self, temperature, outside, mode, base)
        self.record = dict(x=x.copy(), temperature=temperature.copy(),
                           base=base.copy(), gain=self.theta[:, 5].copy() / 1000.0)
        if self.alpha == 0:
            return base
        prediction, spread, valid = self.ensemble.predict(x)
        valid &= spread <= self.disagreement_limit
        correction = np.where(valid, np.clip(prediction, -self.correction_limit, self.correction_limit), 0.0)
        return np.clip(base + self.alpha * correction, -5.0, 5.0)


def transition_target(record, next_temperature):
    """Invert the same implicit heat equation used by the baseline controller.

    The residual includes state-estimation error and unmodelled heat transfer.
    This is a one-step target, NOT a measured energy objective or Kaggle score.
    """
    a, g = record['applied'], record['gain']
    y = (np.asarray(next_temperature) * (1.0 + g * a['conductance'])
         - record['temperature'] - g * (a['conductance'] * a['supply'] + a['reheat'])
         - record['base'])
    if not np.isfinite(y).all():
        raise ValueError('Non-finite transition target')
    return y.astype(np.float32)
