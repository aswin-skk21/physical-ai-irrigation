"""Daily irrigation environment backed by the project's toy bucket model."""

from .config import CropParams, EpisodeParams, SoilParams, WeatherParams
from .crop import CropModel
from .soil import SoilBucket
from .weather import SyntheticWeather


class IrrigationEnv:
    """A small Gym-like interface intended for pipeline prototyping only."""

    # Set simulator settings and initialize the first episode state.
    def __init__(self, soil: SoilParams | None = None, crop: CropParams | None = None,
                 weather: WeatherParams | None = None, episode: EpisodeParams | None = None):
        self.soil_params = soil or SoilParams()
        self.crop_params = crop or CropParams()
        self.weather_params = weather or WeatherParams()
        self.episode_params = episode or EpisodeParams()
        if self.episode_params.n_days < 1:
            raise ValueError("An episode must contain at least one day")
        if not 0 <= self.soil_params.initial_fraction <= 1:
            raise ValueError("initial_fraction must be between 0 and 1")
        self.reset()

    # Restart the episode and return the initial decision-time observation.
    def reset(self) -> dict:
        self.day = 0
        self.soil = SoilBucket(
            capacity_mm=self.soil_params.capacity_mm,
            storage_mm=self.soil_params.capacity_mm * self.soil_params.initial_fraction,
            stress_threshold_fraction=self.soil_params.stress_threshold_fraction,
        )
        self.crop = CropModel(self.crop_params)
        self.weather = SyntheticWeather(
            self.weather_params, self.episode_params.seed, self.episode_params.n_days,
        )
        self.total_rain_mm = 0.0
        self.total_irrigation_mm = 0.0
        self.total_et_mm = 0.0
        self.total_drainage_mm = 0.0
        return self._observation()

    # Build the information available to the controller before today's action.
    def _observation(self) -> dict:
        stage = self.crop.stage_for_day(min(self.day, self.episode_params.n_days - 1))
        return {
            "day": self.day + 1,
            "days_remaining": self.episode_params.n_days - self.day,
            "soil_storage_mm": self.soil.storage_mm,
            "soil_fraction_full": self.soil.storage_mm / self.soil.capacity_mm,
            "crop_stage": stage,
            "kc": self.crop.kc_for_day(min(self.day, self.episode_params.n_days - 1)),
        }

    # Apply irrigation, simulate one day, and report its outcome and reward.
    def step(self, irrigation_mm: float) -> tuple[dict, float, bool, dict]:
        if self.day >= self.episode_params.n_days:
            raise RuntimeError("Episode is finished; call reset() before stepping again")
        if irrigation_mm < 0 or irrigation_mm > self.soil_params.max_irrigation_mm:
            raise ValueError(f"irrigation_mm must be between 0 and {self.soil_params.max_irrigation_mm}")

        day = self.day
        weather = self.weather.for_day(day)
        flows = self.soil.step(weather["rain_mm"], irrigation_mm, weather["et0_mm"], self.crop.kc_for_day(day))
        self.crop.record_stress(day, flows["stress_coefficient"])
        self.total_rain_mm += weather["rain_mm"]
        self.total_irrigation_mm += irrigation_mm
        self.total_et_mm += flows["et_mm"]
        self.total_drainage_mm += flows["drainage_mm"]
        self.day += 1

        done = self.day >= self.episode_params.n_days
        yield_t_ha = self.crop.final_yield_t_ha() if done else None
        info = {
            "weather": weather,
            "flows": flows,
            "irrigation_mm": irrigation_mm,
            "yield_t_ha": yield_t_ha,
        }
        if done:
            info["episode"] = {
                "yield_t_ha": yield_t_ha,
                "total_rain_mm": self.total_rain_mm,
                "total_irrigation_mm": self.total_irrigation_mm,
                "total_et_mm": self.total_et_mm,
                "total_drainage_mm": self.total_drainage_mm,
                "final_soil_storage_mm": self.soil.storage_mm,
            }
        return self._observation(), (yield_t_ha or 0.0), done, info
