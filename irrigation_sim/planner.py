"""MAD baseline and counterfactual AquaCrop action-preference teacher."""
from dataclasses import dataclass

from .aquacrop_env import AquaCropEnv


@dataclass
class MADController:
    """Conventional MAD irrigation: refill root zone when MAD is reached."""
    mad_fraction: float = 0.5

    def __post_init__(self):
        if not 0 < self.mad_fraction < 1:
            raise ValueError('MAD fraction must be between zero and one')

    def act(self, observation):
        if observation['root_zone_depletion_fraction'] < self.mad_fraction:
            return 0.0
        return min(observation['max_irrigation_mm'],
                   observation['remaining_water_mm'],
                   observation['root_zone_depletion_mm'])


def rollout_counterfactual(scenario, weather, prior_actions, candidate_action,
                           mad_fraction=0.5, water_budget_mm=200.0):
    """Replay to a baseline state, try one action, then continue with MAD.

    Historical weather after the decision is used to score the counterfactual.
    This is a retrospective perfect-weather teacher, not a field-available
    forecast. The preferred action can therefore be an upper-bound label.
    """
    env = AquaCropEnv(scenario, weather, water_budget_mm=water_budget_mm)
    obs = env.reset()
    done = False
    for action in prior_actions:
        obs, _, done, info = env.step(action)
        if done:
            return float(info['final_stats'].iloc[-1]['Dry yield (tonne/ha)']), env
    obs, _, done, info = env.step(candidate_action)
    controller = MADController(mad_fraction)
    while not done:
        action = controller.act(obs)
        obs, _, done, info = env.step(action)
    return float(info['final_stats'].iloc[-1]['Dry yield (tonne/ha)']), env
