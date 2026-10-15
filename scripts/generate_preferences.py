"""Create MAD-baseline counterfactual action preferences with AquaCrop.

For each state on the MAD trajectory, alternative first actions are tested by
replaying the season and following MAD afterward. The teacher scores outcomes
using the realized remainder of the historical weather record (perfect
foresight). Treat resulting preferences as an offline oracle experiment, not as
weather forecasts or evidence of a deployable optimal policy.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from irrigation_sim.aquacrop_env import AquaCropEnv
from irrigation_sim.planner import MADController, rollout_counterfactual


def generate_preferences(output, scenario, weather, mad_fraction=0.5,
                         water_budget_mm=200.0, action_step_mm=5.0):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    baseline_env = AquaCropEnv(scenario, weather, water_budget_mm)
    observation = baseline_env.reset()
    controller = MADController(mad_fraction)
    prefix_actions, records = [], []
    done = False
    day = 0
    while not done:
        max_action = min(scenario.max_irrigation_mm, observation['remaining_water_mm'])
        candidates = sorted(set([0.0, *np.arange(action_step_mm, max_action + 1e-9, action_step_mm).round(3).tolist(), round(max_action, 3)]))
        scores = []
        for action in candidates:
            yield_t_ha, rollout_env = rollout_counterfactual(
                scenario, weather, prefix_actions, action, mad_fraction, water_budget_mm)
            scores.append({'irrigation_mm': action, 'yield_t_ha': yield_t_ha,
                           'seasonal_irrigation_mm': rollout_env.total_irrigation_mm})
        winner = max(scores, key=lambda item: (item['yield_t_ha'], -item['seasonal_irrigation_mm'], -item['irrigation_mm']))
        records.append({'day': day, 'observation': observation,
                        'candidate_outcomes': scores, 'preferred_action': winner['irrigation_mm']})

        # Advance the reference trajectory with MAD. The preference teacher is
        # evaluated at states reached by this conventional controller.
        baseline_action = controller.act(observation)
        prefix_actions.append(baseline_action)
        observation, _, done, info = baseline_env.step(baseline_action)
        day += 1

    final_yield = float(info['final_stats'].iloc[-1]['Dry yield (tonne/ha)'])
    preference_path = output / 'preferences.jsonl'
    trace_path = output / 'planner_traces.jsonl'
    with preference_path.open('w') as pref, trace_path.open('w') as traces:
        for record in records:
            state = record['observation']
            chosen_action = record['preferred_action']
            prompt = ('Choose the daily irrigation depth in mm that is expected to maximize final dry yield, '
                      'subject to the remaining seasonal water budget. Use the observation below. '
                      'Return only JSON with irrigation_mm.\nObservation: ' +
                      json.dumps(state, allow_nan=False, sort_keys=True))
            for outcome in record['candidate_outcomes']:
                if outcome['irrigation_mm'] == chosen_action:
                    continue
                pref.write(json.dumps({
                    'prompt': prompt,
                    'chosen': json.dumps({'irrigation_mm': chosen_action}),
                    'rejected': json.dumps({'irrigation_mm': outcome['irrigation_mm']}),
                    'metadata': {'decision_day': record['day'], 'preferred_rollout_yield_t_ha': winner_yield(record),
                                 'rejected_rollout_yield_t_ha': outcome['yield_t_ha']},
                }, allow_nan=False) + '\n')
            traces.write(json.dumps(record, allow_nan=False) + '\n')

    pd.DataFrame([info['final_stats'].iloc[-1].to_dict() | {
        'controller': 'MAD', 'mad_fraction': mad_fraction,
        'water_budget_mm': water_budget_mm,
        'actual_irrigation_mm': baseline_env.total_irrigation_mm,
    }]).to_csv(output / 'mad_reference.csv', index=False)
    manifest = {
        'simulator': 'AquaCrop-OSPy', 'baseline': 'MAD; irrigate at root-zone depletion fraction threshold and refill by depletion',
        'mad_fraction': mad_fraction, 'water_budget_mm': water_budget_mm,
        'candidate_action_step_mm': action_step_mm,
        'decision_states': len(records), 'preference_pairs': sum(max(0, len(r['candidate_outcomes']) - 1) for r in records),
        'weather_dates': [str(weather.Date.min().date()), str(weather.Date.max().date())],
        'weather_source': weather.attrs.get('source', 'provided historical weather'),
        'teacher_target': 'highest final yield among candidate first actions; MAD continuation thereafter',
        'critical_limitation': 'Teacher scores with realized future weather (perfect foresight). It is an oracle-style offline comparison, not a deployable forecast policy.',
        'generalization_limitation': 'One weather season provides a pipeline dataset only; train/evaluate across many independent seasons before drawing research conclusions.',
        'final_yield_mad_t_ha': final_yield,
        'mad_irrigation_mm': baseline_env.total_irrigation_mm,
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    weather.to_csv(output / 'weather.csv', index=False, date_format='%Y-%m-%d')
    return manifest


def winner_yield(record):
    return max(row['yield_t_ha'] for row in record['candidate_outcomes']
               if row['irrigation_mm'] == record['preferred_action'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weather', type=Path, required=True)
    parser.add_argument('--start', required=True)
    parser.add_argument('--end', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--crop', default='Maize')
    parser.add_argument('--soil', default='SandyLoam')
    parser.add_argument('--initial-water-pct', type=float, default=70)
    parser.add_argument('--max-irrigation-mm', type=float, default=25)
    parser.add_argument('--water-budget-mm', type=float, default=200)
    parser.add_argument('--mad-fraction', type=float, default=.5)
    parser.add_argument('--action-step-mm', type=float, default=5)
    args = parser.parse_args()
    from irrigation_sim.aquacrop_env import Scenario, load_weather
    scenario = Scenario(args.start, args.end, args.crop, args.soil,
                        args.initial_water_pct, args.max_irrigation_mm)
    weather = load_weather(args.weather, scenario)
    weather.attrs['source'] = str(args.weather)
    manifest = generate_preferences(args.output, scenario, weather, args.mad_fraction,
                                    args.water_budget_mm, args.action_step_mm)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
