"""Run AquaCrop with the conventional MAD irrigation baseline."""
import argparse
from pathlib import Path

import pandas as pd
from aquacrop.utils import get_filepath, prepare_weather

from irrigation_sim.aquacrop_env import AquaCropEnv, Scenario, load_weather
from irrigation_sim.planner import MADController


def run_mad(scenario, weather, mad_fraction=0.5, water_budget_mm=200):
    env = AquaCropEnv(scenario, weather, water_budget_mm)
    observation = env.reset()
    controller = MADController(mad_fraction)
    done = False
    while not done:
        action = controller.act(observation)
        observation, _, done, info = env.step(action)
    result = info['final_stats'].copy()
    result['controller'] = 'MAD'
    result['mad_fraction'] = mad_fraction
    result['water_budget_mm'] = water_budget_mm
    result['actual_irrigation_mm'] = env.total_irrigation_mm
    return env, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--weather', type=Path)
    parser.add_argument('--start', default='1982-05-01')
    parser.add_argument('--end', default='1982-10-31')
    parser.add_argument('--crop', default='Maize')
    parser.add_argument('--soil', default='SandyLoam')
    parser.add_argument('--initial-water-pct', type=float, default=70)
    parser.add_argument('--max-irrigation-mm', type=float, default=25)
    parser.add_argument('--water-budget-mm', type=float, default=200)
    parser.add_argument('--mad-fraction', type=float, default=.5)
    args = parser.parse_args()
    scenario = Scenario(args.start, args.end, args.crop, args.soil,
                        args.initial_water_pct, args.max_irrigation_mm)
    if args.weather:
        weather = load_weather(args.weather, scenario)
    else:
        weather = prepare_weather(get_filepath('tunis_climate.txt'))
        weather = weather[weather.Date.between(pd.Timestamp(scenario.start), pd.Timestamp(scenario.end))].reset_index(drop=True)
    env, result = run_mad(scenario, weather, args.mad_fraction, args.water_budget_mm)
    args.output.mkdir(parents=True, exist_ok=False)
    result.to_csv(args.output / 'mad_reference.csv', index=False)
    env.growth().to_csv(args.output / 'crop_growth.csv', index=False)
    print(result.to_string(index=False))


if __name__ == '__main__':
    main()
