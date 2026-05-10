"""
drone2_energy.py
Rotary-wing UAV propulsion power model (Zeng 2019 / Zhou 2025).
Used by both ACO and GA modules.
"""

import numpy as np
from config import P0, P1, U_TIP, V0, C0, P_ISAC, COLLECT_RADIUS, H_DRONE2


def flight_power(v: float) -> float:
    """
    Instantaneous propulsion power (W) at horizontal speed v (m/s).
    Equation (10) from Zhou et al. 2025.
    """
    blade   = P0 * (1.0 + 3.0 * v**2 / U_TIP**2)
    drag    = C0 * v**3
    induced = P1 * np.sqrt(np.sqrt(1.0 + v**4 / (4.0 * v0_sq)) - v**2 / (2.0 * v0_sq))
    return blade + drag + induced

v0_sq = V0**2   # cached


def leg_energy(start_xy: np.ndarray, end_xy: np.ndarray, speed: float) -> float:
    """
    Energy (J) to fly a straight leg at constant speed.
    start/end are 2-D horizontal positions (m).
    """
    dist = np.linalg.norm(end_xy - start_xy)
    if dist < 1e-6:
        return 0.0
    t    = dist / speed
    return flight_power(speed) * t


def collect_energy(chord: float, speed: float) -> float:
    """
    Energy (J) while Drone2 flies through a Drone1 collection zone
    (straight-line chord of length `chord` at `speed` m/s).
    Includes propulsion + ISAC power.
    """
    t = chord / (speed + 1e-9)
    return (flight_power(speed) + P_ISAC) * t


def transit_energy_ga(distances: np.ndarray, speeds: np.ndarray) -> float:
    """
    Total transit energy given per-slot distances and speeds.
    Used by the GA fitness function.
    """
    dt = distances / (speeds + 1e-9)
    powers = np.array([flight_power(v) for v in speeds])
    return float(np.sum(powers * dt))


def optimal_mr_speed() -> float:
    """
    Maximum-range (MR) speed: minimises E/distance = P(v)/v.
    Found by 1-D golden-section search.
    """
    from scipy.optimize import minimize_scalar
    result = minimize_scalar(
        lambda v: flight_power(v) / (v + 1e-9),
        bounds=(5.0, 50.0), method='bounded'
    )
    return float(result.x)
