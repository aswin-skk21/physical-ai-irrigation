"""Daily AquaCrop adapter. Private model state access is isolated here."""
from dataclasses import dataclass
from datetime import date
import math

import numpy as np
import pandas as pd
from aquacrop import AquaCropModel, Soil, Crop, InitialWaterContent, IrrigationManagement


@dataclass(frozen=True)
class Scenario:
    start: str = '1982-05-01'
    end: str = '1982-10-31'
    crop: str = 'Maize'
    soil: str = 'SandyLoam'
    initial_water_pct: float = 70.0
    max_irrigation_mm: float = 25.0

    def __post_init__(self):
        if date.fromisoformat(self.end) <= date.fromisoformat(self.start):
            raise ValueError('end must be after start')
        if not 0 <= self.initial_water_pct <= 100:
            raise ValueError('initial_water_pct must be in [0, 100]')
        if not math.isfinite(self.max_irrigation_mm) or self.max_irrigation_mm <= 0:
            raise ValueError('max_irrigation_mm must be finite and positive')


def load_weather(path, scenario):
    """Read canonical AquaCrop CSV columns; require continuous daily coverage."""
    frame = pd.read_csv(path)
    fields = ['MinTemp', 'MaxTemp', 'Precipitation', 'ReferenceET']
    if not {'Date', *fields}.issubset(frame.columns):
        raise ValueError('Weather requires Date, MinTemp, MaxTemp, Precipitation, ReferenceET')
    frame['Date'] = pd.to_datetime(frame['Date'], format='%Y-%m-%d', errors='raise')
    frame = frame.sort_values('Date').reset_index(drop=True)
    expected = pd.date_range(scenario.start, scenario.end)
    frame = frame[frame.Date.between(expected[0], expected[-1])].reset_index(drop=True)
    if not pd.DatetimeIndex(frame.Date).equals(expected):
        raise ValueError('Weather must contain exactly one row per simulation day')
    values = frame[fields].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError('Weather values must be finite')
    if (values.MinTemp > values.MaxTemp).any() or (values[['Precipitation', 'ReferenceET']] < 0).any().any():
        raise ValueError('Invalid temperature bounds or negative rain/ET')
    frame[fields] = values
    return frame[[*fields, 'Date']]


class AquaCropEnv:
    """One planting-to-harvest episode, with actions in mm per day.

    Observations contain current state and yesterday's weather, never future
    realized weather. Reward is final dry yield, zero on intermediate days.
    """
    def __init__(self, scenario, weather, water_budget_mm=200.0):
        if water_budget_mm <= 0:
            raise ValueError('water_budget_mm must be positive')
        self.scenario, self.weather = scenario, weather.copy()
        self.water_budget_mm = float(water_budget_mm)

    def reset(self):
        s = self.scenario
        self.model = AquaCropModel(
            s.start.replace('-', '/'), s.end.replace('-', '/'), self.weather,
            Soil(s.soil), Crop(s.crop, planting_date=date.fromisoformat(s.start).strftime('%m/%d')),
            InitialWaterContent(wc_type='Pct', value=[s.initial_water_pct]),
            irrigation_management=IrrigationManagement(5, depth=0, MaxIrr=s.max_irrigation_mm),
        )
        self.model._initialize()
        self.done = False
        self.last_weather = None
        self.total_irrigation_mm = 0.0
        return self.observation()

    def observation(self):
        m = self.model
        state = m._init_cond
        profile = m._param_struct.Soil.profile
        # Integrate the whole modeled soil profile; roots may change depth daily.
        available = np.maximum(0, np.asarray(state.th) - np.asarray(profile.th_wp))
        capacity = np.asarray(profile.th_fc) - np.asarray(profile.th_wp)
        dz = np.asarray(profile.dz)
        storage = float(np.sum(available * dz) * 1000)
        total = float(np.sum(capacity * dz) * 1000)
        root_depth = max(0.0, float(state.z_root))
        tops = np.concatenate(([0.0], np.cumsum(dz)[:-1]))
        overlap = np.maximum(0.0, np.minimum(tops + dz, root_depth) - tops)
        root_taw = float(np.sum((np.asarray(profile.th_fc) - np.asarray(profile.th_wp)) * overlap) * 1000)
        root_depletion = float(np.sum(np.maximum(0.0, np.asarray(profile.th_fc) - np.asarray(state.th)) * overlap) * 1000)
        return {
            'date': str(m._clock_struct.step_start_time.date()),
            'days_after_planting': int(state.dap),
            'soil_available_mm': storage,
            'soil_capacity_mm': total,
            'soil_available_fraction': min(1.0, max(0.0, storage / total)),
            'root_zone_depletion_mm': min(root_taw, root_depletion),
            'root_zone_total_available_mm': root_taw,
            'root_zone_depletion_fraction': min(1.0, max(0.0, root_depletion / root_taw)) if root_taw > 0 else 0.0,
            'remaining_water_mm': max(0.0, self.water_budget_mm - self.total_irrigation_mm),
            'canopy_cover_fraction': float(state.canopy_cover),
            'biomass_t_ha': float(state.biomass) / 100,
            'previous_weather': self.last_weather,
            'max_irrigation_mm': min(self.scenario.max_irrigation_mm, max(0.0, self.water_budget_mm - self.total_irrigation_mm)),
        }

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode finished; reset before stepping')
        allowed = min(self.scenario.max_irrigation_mm,
                      max(0.0, self.water_budget_mm - self.total_irrigation_mm))
        if isinstance(action, bool) or not isinstance(action, (float, int)) or not math.isfinite(action) or not 0 <= action <= allowed:
            raise ValueError(f'Irrigation must be finite and between 0 and {allowed:.3f} mm')
        self.total_irrigation_mm += float(action)
        m = self.model
        index = m._clock_struct.time_step_counter
        m._param_struct.IrrMngt.depth = float(action)
        m.run_model(num_steps=1, initialize_model=False)
        self.last_weather = {k: float(self.weather.iloc[index][k]) for k in ['MinTemp', 'MaxTemp', 'Precipitation', 'ReferenceET']}
        self.done = m.get_additional_information()['has_model_finished']
        stats = m.get_simulation_results() if self.done else None
        if self.done and stats.empty:
            raise RuntimeError('No harvest recorded: extend the simulation end date')
        reward = float(stats.iloc[-1]['Dry yield (tonne/ha)']) if self.done else 0.0
        return self.observation(), reward, self.done, {'final_stats': stats}

    def growth(self):
        if not self.done:
            raise RuntimeError('Finish the episode before exporting growth')
        frame = self.model.get_crop_growth().copy()
        return frame[frame['dap'] > 0].copy()
