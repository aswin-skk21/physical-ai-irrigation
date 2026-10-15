"""Simple threshold rule used to exercise the end-to-end data pipeline."""


class BaselineAgent:
    # Configure the soil-moisture trigger and irrigation limits for the rule.
    def __init__(self, trigger_fraction: float = 0.55, target_fraction: float = 0.90,
                 capacity_mm: float = 180.0, max_irrigation_mm: float = 40.0):
        self.trigger_fraction = trigger_fraction
        self.target_fraction = target_fraction
        self.capacity_mm = capacity_mm
        self.max_irrigation_mm = max_irrigation_mm

    # Choose an irrigation amount from the observed soil-water level.
    def act(self, observation: dict) -> float:
        """Irrigate toward a target when observed storage is below the trigger."""
        storage = observation["soil_storage_mm"]
        if observation["soil_fraction_full"] >= self.trigger_fraction:
            return 0.0
        target_storage = self.capacity_mm * self.target_fraction
        return min(self.max_irrigation_mm, max(0.0, target_storage - storage))
