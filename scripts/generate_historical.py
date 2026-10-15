"""Download historical ERA5 weather and produce MAD-relative preferences."""
import argparse
from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

from irrigation_sim.aquacrop_env import Scenario, load_weather
from scripts.generate_preferences import generate_preferences

FIELDS = {
    'temperature_2m_min': 'MinTemp', 'temperature_2m_max': 'MaxTemp',
    'precipitation_sum': 'Precipitation', 'et0_fao_evapotranspiration': 'ReferenceET',
}


def download_weather(latitude, longitude, start, end, destination):
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError('Latitude/longitude out of range')
    params = {'latitude': latitude, 'longitude': longitude, 'start_date': start,
              'end_date': end, 'daily': ','.join(FIELDS), 'models': 'era5',
              'timezone': 'auto', 'temperature_unit': 'celsius', 'precipitation_unit': 'mm'}
    url = 'https://archive-api.open-meteo.com/v1/archive?' + urlencode(params)
    with urlopen(url, timeout=90) as response:
        raw = response.read()
    payload = json.loads(raw)
    if payload.get('error'):
        raise ValueError(payload.get('reason', 'Weather provider error'))
    daily = payload['daily']
    frame = pd.DataFrame({'Date': daily['time'], **{target: daily[key] for key, target in FIELDS.items()}})
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    (destination / 'source.json').write_bytes(raw)
    frame.to_csv(destination / 'weather.csv', index=False)
    metadata = {'url': url, 'retrieved_utc': datetime.now(timezone.utc).isoformat(),
                'source': 'Open-Meteo / ECMWF ERA5 reanalysis; gridded reanalysis, not station measurements',
                'requested_coordinates': [latitude, longitude],
                'returned_coordinates': [payload['latitude'], payload['longitude']],
                'timezone': payload['timezone'], 'units': payload['daily_units'],
                'sha256': hashlib.sha256(raw).hexdigest(),
                'attribution': 'Weather data by Open-Meteo; ERA5 by ECMWF/Copernicus',
                'documentation': 'https://open-meteo.com/en/docs/historical-weather-api'}
    (destination / 'provenance.json').write_text(json.dumps(metadata, indent=2))
    return destination / 'weather.csv'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--latitude', type=float, required=True)
    parser.add_argument('--longitude', type=float, required=True)
    parser.add_argument('--years', type=int, nargs='+', required=True)
    parser.add_argument('--planting', default='05-01', help='MM-DD')
    parser.add_argument('--end', default='10-01', help='MM-DD in same year')
    parser.add_argument('--crop', default='Maize')
    parser.add_argument('--soil', default='SandyLoam')
    parser.add_argument('--initial-water-pct', type=float, default=70)
    parser.add_argument('--max-irrigation-mm', type=float, default=25)
    parser.add_argument('--water-budget-mm', type=float, default=200)
    parser.add_argument('--mad-fraction', type=float, default=.5)
    parser.add_argument('--action-step-mm', type=float, default=5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output directory')
    args.output.mkdir(parents=True)
    all_preferences = []
    season_manifest = []
    for year in args.years:
        scenario = Scenario(f'{year}-{args.planting}', f'{year}-{args.end}', args.crop,
                            args.soil, args.initial_water_pct, args.max_irrigation_mm)
        if date.fromisoformat(scenario.end) >= date.today():
            parser.error(f'{year} season is not fully historical; choose a completed date')
        season_dir = args.output / str(year)
        season_dir.mkdir()
        weather_path = download_weather(args.latitude, args.longitude, scenario.start,
                                        scenario.end, season_dir / 'inputs')
        weather = load_weather(weather_path, scenario)
        weather.attrs['source'] = str(season_dir / 'inputs' / 'provenance.json')
        result = generate_preferences(season_dir / 'teacher', scenario, weather,
                                      args.mad_fraction, args.water_budget_mm,
                                      args.action_step_mm)
        pref_path = season_dir / 'teacher' / 'preferences.jsonl'
        all_preferences.extend(json.loads(line) for line in pref_path.read_text().splitlines())
        season_manifest.append(result | {'year': year})
        print(f'{year}: {result["decision_states"]} states, {result["preference_pairs"]} preference pairs; '
              f'MAD yield {result["final_yield_mad_t_ha"]:.3f} t/ha')
    with (args.output / 'training_preferences.jsonl').open('w') as stream:
        for row in all_preferences:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
    (args.output / 'dataset_manifest.json').write_text(json.dumps({
        'years': args.years, 'split': 'training data only; evaluate on disjoint years',
        'location': {'latitude': args.latitude, 'longitude': args.longitude},
        'crop': args.crop, 'soil_preset': args.soil, 'initial_water_pct': args.initial_water_pct,
        'water_budget_mm': args.water_budget_mm, 'mad_fraction': args.mad_fraction,
        'seasons': season_manifest,
        'warning': 'Preference labels use realized future weather as an oracle teacher. They are not deployable forecast-conditioned labels.',
    }, indent=2))


if __name__ == '__main__':
    main()
