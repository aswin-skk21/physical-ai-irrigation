"""Crop stage lookup and a deliberately simple seasonal yield proxy."""

from .config import CropParams


class CropModel:
    # Store crop settings and clear the season's accumulated stress.
    def __init__(self, params: CropParams):
        self.params = params
        self.weighted_stress = 0.0
        self.total_weight = 0.0

    # Find the crop growth stage active on the requested day.
    def stage_for_day(self, day: int) -> str:
        elapsed = 0
        for stage, length in self.params.stage_lengths.items():
            if day < elapsed + length:
                return stage
            elapsed += length
        return next(reversed(self.params.stage_lengths))

    # Look up the crop coefficient for the current growth stage.
    def kc_for_day(self, day: int) -> float:
        return self.params.kc_by_stage[self.stage_for_day(day)]

    # Add today's weighted water stress to the seasonal total.
    def record_stress(self, day: int, stress_coefficient: float) -> None:
        stage = self.stage_for_day(day)
        weight = self.params.yield_sensitivity_by_stage[stage]
        self.weighted_stress += (1.0 - stress_coefficient) * weight
        self.total_weight += weight

    # Estimate final yield from accumulated stress using the toy crop model.
    def final_yield_t_ha(self) -> float:
        """Return a bounded toy yield estimate; this is not AquaCrop yield."""
        mean_stress = self.weighted_stress / max(self.total_weight, 1e-9)
        sensitivity = 1.0
        return self.params.potential_yield_t_ha * max(0.0, 1.0 - sensitivity * mean_stress)
