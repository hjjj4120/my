from dataclasses import dataclass

import numpy as np


@dataclass
class Scenario:
    scenario_id: int
    rho: float
    x0: np.ndarray


def build_scenario_sets(seed, base_x0, train_size, eval_size, rho_min=0.0,
                        rho_max=0.0, x0_noise_std=0.0):
    base_x0 = np.array(base_x0, dtype=float)
    train_rng = np.random.RandomState(seed)
    eval_rng = np.random.RandomState(seed + 1000)

    train_set = []
    for i in range(train_size):
        rho = train_rng.uniform(rho_min, rho_max)
        noise = train_rng.normal(scale=x0_noise_std, size=base_x0.shape)
        train_set.append(Scenario(i, rho, base_x0 + noise))

    eval_set = []
    for i in range(eval_size):
        rho = eval_rng.uniform(rho_min, rho_max)
        noise = eval_rng.normal(scale=x0_noise_std, size=base_x0.shape)
        eval_set.append(Scenario(i, rho, base_x0 + noise))

    return train_set, eval_set
