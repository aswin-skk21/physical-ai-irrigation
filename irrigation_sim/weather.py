"""Seeded synthetic daily weather for prototype and pipeline smoke data."""

import math
import random

from .config import WeatherParams


class SyntheticWeather:
    """Generate plausible-looking (not observed or calibrated) daily weather."""

    # Store the weather settings and initialize a repeatable random generator.
    def __init__(self, params: WeatherParams, seed: int, season_days: int):
        self.params = params
        self.rng = random.Random(seed)
        self.season_days = season_days

    # Produce synthetic rain, reference ET, and temperature for one day.
    def for_day(self, day: int) -> dict[str, float]:
        p = self.params
        phase = math.pi * day / max(1, self.season_days - 1)
        et0 = p.mean_et0_mm + p.seasonal_et0_amplitude_mm * math.sin(phase)
        et0 = max(0.5, et0 + self.rng.gauss(0, p.et0_noise_sd_mm))
        rain = self.rng.expovariate(1 / p.mean_rain_mm) if self.rng.random() < p.rain_probability else 0.0
        temperature = p.mean_temperature_c + 3.0 * math.sin(phase) + self.rng.gauss(0, p.temperature_noise_sd_c)
        return {"rain_mm": rain, "et0_mm": et0, "temperature_c": temperature}
