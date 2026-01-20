import math
from dataclasses import dataclass

import numpy as np

try:
    import casadi
except Exception:
    casadi = None


def _is_casadi(x):
    if casadi is None:
        return False
    return isinstance(x, (casadi.MX, casadi.SX, casadi.DM))


def _sin(x):
    if _is_casadi(x):
        return casadi.sin(x)
    return np.sin(x)


def _cos(x):
    if _is_casadi(x):
        return casadi.cos(x)
    return np.cos(x)


def _tanh(x):
    if _is_casadi(x):
        return casadi.tanh(x)
    return np.tanh(x)


@dataclass
class PathSpec:
    path_id: int
    name: str
    seed: int
    split: str
    params: dict

    def ref_func(self, x):
        return path_ref(self.path_id, x, self.params)


def list_path_ids():
    return [0, 1, 2, 3]


def path_ref(path_id, x, params):
    if path_id == 0:
        return 4 * _sin(2 * math.pi / 50 * x)

    if path_id == 1:
        a = params["amplitude"]
        k = params["k"]
        x1, x2, x3, x4 = params["x1"], params["x2"], params["x3"], params["x4"]
        return a * (_tanh(k * (x - x1)) - _tanh(k * (x - x2))) \
               - a * (_tanh(k * (x - x3)) - _tanh(k * (x - x4)))

    if path_id == 2:
        r = params["radius"]
        return r * (1 - _cos(x / r))

    if path_id == 3:
        amps = params["amps"]
        freqs = params["freqs"]
        phases = params["phases"]
        y = 0
        for a, f, p in zip(amps, freqs, phases):
            y = y + a * _sin(2 * math.pi * f * x + p)
        return y

    raise ValueError("Unknown path_id: %s" % path_id)


def _params_for_path(path_id, seed, split):
    seed_offset = 1000 if split == "eval" else 0
    rng = np.random.RandomState(seed + seed_offset)

    if path_id == 0:
        return {}

    if path_id == 1:
        return {
            "amplitude": 2.0,
            "k": 0.15,
            "x1": 15.0,
            "x2": 35.0,
            "x3": 55.0,
            "x4": 75.0,
        }

    if path_id == 2:
        return {
            "radius": 60.0,
        }

    if path_id == 3:
        amps = rng.uniform(0.5, 1.5, size=3)
        freqs = np.array([1 / 30, 1 / 50, 1 / 70])
        phases = rng.uniform(0, 2 * math.pi, size=3)
        return {
            "amps": amps,
            "freqs": freqs,
            "phases": phases,
        }

    raise ValueError("Unknown path_id: %s" % path_id)


def get_path_spec(path_id, seed=0, split="train"):
    if split not in ("train", "eval"):
        raise ValueError("split must be 'train' or 'eval'")
    params = _params_for_path(path_id, seed, split)
    name = "path_%d" % path_id
    return PathSpec(path_id=path_id, name=name, seed=seed, split=split, params=params)
