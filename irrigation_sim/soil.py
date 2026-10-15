"""Single-reservoir root-zone soil-water balance, in millimeters."""

from dataclasses import dataclass


@dataclass
class SoilBucket:
    capacity_mm: float
    storage_mm: float
    stress_threshold_fraction: float = 0.5

    # Convert current soil storage into a water-stress multiplier from 0 to 1.
    def stress_coefficient(self) -> float:
        """Return a simple 0..1 water-stress multiplier for crop ET."""
        threshold = self.capacity_mm * self.stress_threshold_fraction
        if threshold <= 0:
            return 1.0
        return min(1.0, max(0.0, self.storage_mm / threshold))

    # Update soil storage for a day and return ET, drainage, and stress flows.
    def step(self, rain_mm: float, irrigation_mm: float, et0_mm: float, kc: float) -> dict:
        """Apply today's inflows, overflow drainage, then actual ET."""
        if min(rain_mm, irrigation_mm, et0_mm) < 0:
            raise ValueError("Rain, irrigation, and ET0 must be non-negative")
        before_et = self.storage_mm + rain_mm + irrigation_mm
        drainage = max(0.0, before_et - self.capacity_mm)
        self.storage_mm = min(self.capacity_mm, before_et)

        ks = self.stress_coefficient()
        potential_et = et0_mm * kc
        actual_et = min(self.storage_mm, potential_et * ks)
        self.storage_mm -= actual_et
        return {
            "et_mm": actual_et,
            "potential_et_mm": potential_et,
            "stress_coefficient": ks,
            "drainage_mm": drainage,
            "storage_mm": self.storage_mm,
        }
