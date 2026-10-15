"""Default settings for the lightweight, synthetic simulator prototype."""

from dataclasses import dataclass, field


@dataclass
class SoilParams:
    capacity_mm: float = 180.0
    initial_fraction: float = 0.75
    stress_threshold_fraction: float = 0.50
    irrigation_trigger_fraction: float = 0.55
    max_irrigation_mm: float = 40.0


@dataclass
class CropParams:
    stage_lengths: dict[str, int] = field(default_factory=lambda: {
        "initial": 20, "development": 30, "mid": 40, "late": 30,
    })
    kc_by_stage: dict[str, float] = field(default_factory=lambda: {
        "initial": 0.40, "development": 0.80, "mid": 1.15, "late": 0.75,
    })
    yield_sensitivity_by_stage: dict[str, float] = field(default_factory=lambda: {
        "initial": 0.50, "development": 0.80, "mid": 1.50, "late": 0.70,
    })
    potential_yield_t_ha: float = 12.0


@dataclass
class WeatherParams:
    mean_et0_mm: float = 5.0
    seasonal_et0_amplitude_mm: float = 1.2
    et0_noise_sd_mm: float = 0.6
    rain_probability: float = 0.22
    mean_rain_mm: float = 12.0
    mean_temperature_c: float = 24.0
    temperature_noise_sd_c: float = 3.0


@dataclass
class EpisodeParams:
    n_days: int = 120
    seed: int = 42
