"""Generate small synthetic irrigation datasets for pipeline prototyping.

Run from the Simulator directory with:
    python3 -m scripts.run_episode --episodes 5 --output data/test
"""

import argparse
import csv
from pathlib import Path

from irrigation_sim.agents.baseline import BaselineAgent
from irrigation_sim.config import EpisodeParams, SoilParams
from irrigation_sim.env import IrrigationEnv


DAILY_FIELDS = [
    "episode_id", "seed", "day", "days_remaining", "crop_stage", "kc",
    "obs_soil_storage_mm", "obs_soil_fraction_full", "action_irrigation_mm",
    "actual_rain_mm", "actual_et0_mm", "actual_temperature_c", "actual_et_mm",
    "potential_et_mm", "stress_coefficient", "drainage_mm", "result_soil_storage_mm",
    "simulator", "controller",
]
EPISODE_FIELDS = [
    "episode_id", "seed", "days", "yield_t_ha", "total_rain_mm",
    "total_irrigation_mm", "total_et_mm", "total_drainage_mm",
    "final_soil_storage_mm", "simulator", "controller",
]


# Simulate seeded seasons and write daily records plus one summary per season.
def generate(episodes: int, days: int, seed: int, output: Path) -> tuple[Path, Path]:
    if episodes < 1 or days < 1:
        raise ValueError("episodes and days must both be at least 1")
    output.mkdir(parents=True, exist_ok=True)
    daily_path, summary_path = output / "daily.csv", output / "episodes.csv"
    soil_params = SoilParams()

    with daily_path.open("w", newline="", encoding="utf-8") as daily_file, \
            summary_path.open("w", newline="", encoding="utf-8") as summary_file:
        daily_writer = csv.DictWriter(daily_file, fieldnames=DAILY_FIELDS)
        summary_writer = csv.DictWriter(summary_file, fieldnames=EPISODE_FIELDS)
        daily_writer.writeheader()
        summary_writer.writeheader()

        for episode_number in range(episodes):
            episode_id = f"season_{episode_number + 1:04d}"
            episode_seed = seed + episode_number
            env = IrrigationEnv(soil=soil_params, episode=EpisodeParams(days, episode_seed))
            agent = BaselineAgent(
                trigger_fraction=soil_params.irrigation_trigger_fraction,
                capacity_mm=soil_params.capacity_mm,
                max_irrigation_mm=soil_params.max_irrigation_mm,
            )
            observation = env.reset()
            while True:
                action = agent.act(observation)
                next_observation, _, done, info = env.step(action)
                weather, flows = info["weather"], info["flows"]
                daily_writer.writerow({
                    "episode_id": episode_id,
                    "seed": episode_seed,
                    "day": observation["day"],
                    "days_remaining": observation["days_remaining"],
                    "crop_stage": observation["crop_stage"],
                    "kc": observation["kc"],
                    "obs_soil_storage_mm": observation["soil_storage_mm"],
                    "obs_soil_fraction_full": observation["soil_fraction_full"],
                    "action_irrigation_mm": action,
                    "actual_rain_mm": weather["rain_mm"],
                    "actual_et0_mm": weather["et0_mm"],
                    "actual_temperature_c": weather["temperature_c"],
                    "actual_et_mm": flows["et_mm"],
                    "potential_et_mm": flows["potential_et_mm"],
                    "stress_coefficient": flows["stress_coefficient"],
                    "drainage_mm": flows["drainage_mm"],
                    "result_soil_storage_mm": flows["storage_mm"],
                    "simulator": "synthetic_bucket_v0",
                    "controller": "threshold_baseline_v0",
                })
                observation = next_observation
                if done:
                    summary_writer.writerow({
                        "episode_id": episode_id,
                        "seed": episode_seed,
                        "days": days,
                        **info["episode"],
                        "simulator": "synthetic_bucket_v0",
                        "controller": "threshold_baseline_v0",
                    })
                    break
    return daily_path, summary_path


# Parse command-line options and generate the requested CSV files.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=3, help="number of synthetic seasons")
    parser.add_argument("--days", type=int, default=120, help="days per season")
    parser.add_argument("--seed", type=int, default=42, help="first season's random seed")
    parser.add_argument("--output", type=Path, default=Path("data/test"), help="output directory")
    args = parser.parse_args()
    daily_path, summary_path = generate(args.episodes, args.days, args.seed, args.output)
    print(f"Wrote daily decisions to {daily_path}")
    print(f"Wrote episode summaries to {summary_path}")
    print("These are synthetic prototype data, not AquaCrop results or field observations.")


if __name__ == "__main__":
    main()
