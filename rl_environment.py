"""
rl_environment.py
Gymnasium-compatible environment for Drone2 dynamic speed control.

The RL agent operates ON TOP of ACO + GA:
  - ACO provides the visit sequence (fixed route)
  - GA provides a baseline speed profile (reference)
  - RL dynamically adjusts speed at each decision step,
    observing real-time energy, distance, and payload state.

State space  (8-D continuous):
  [progress, remaining_energy_frac, current_speed_norm,
   dist_to_next_wp_norm, dist_to_dc_norm, data_payload_frac,
   ga_suggested_speed_norm, is_collecting]

Action space (1-D continuous, [-1, 1]):
  Mapped to speed adjustment factor around the GA baseline.
"""

import numpy as np
from drone2_energy import flight_power, leg_energy
from config import (
    V_MIN, V_MAX, COLLECT_RADIUS, P_ISAC,
    RL_STEPS_PER_EP, RL_ENERGY_BUDGET, RL_DATA_CAPACITY,
    RL_W_ENERGY, RL_W_PROGRESS, RL_W_COLLECT,
    RL_W_STABILITY, RL_BONUS_COMPLETE, RL_PENALTY_FAIL,
    AREA_SIZE, SEED,
)


class Drone2RLEnv:
    """
    Custom RL environment for a single Drone2 mission.

    A mission = flying the ACO-determined route:
        DC → wp[0] → wp[1] → … → wp[N-1] → DC

    At each step the agent chooses a speed-adjustment action.
    The environment advances the drone along the route, tracking
    energy consumption, data collection, and flight progress.

    Parameters
    ----------
    waypoints      : (N, 2) array — ordered Drone1 XY positions (ACO sequence)
    dc_pos         : (2,) array   — data-centre position
    ga_speed_plans : list of (T,) arrays — GA speed profile per leg
    """

    # ── public constants ──────────────────────────────────────
    OBS_DIM    = 8
    ACT_DIM    = 1
    ACT_LOW    = -1.0
    ACT_HIGH   = 1.0

    def __init__(self, waypoints: np.ndarray, dc_pos: np.ndarray,
                 ga_speed_plans: list, seed: int = SEED):
        self.waypoints = np.array(waypoints, dtype=np.float64)
        self.dc_pos    = np.array(dc_pos, dtype=np.float64)
        self.n_wp      = len(waypoints)
        self.rng       = np.random.default_rng(seed)

        # Build full ordered path: DC → wp[0] → … → wp[-1] → DC
        self.path = np.vstack([
            self.dc_pos[None, :],
            self.waypoints,
            self.dc_pos[None, :],
        ])                                          # (n_wp + 2, 2)
        self.n_legs = len(self.path) - 1

        # Pre-compute leg distances
        self.leg_dists = np.array([
            np.linalg.norm(self.path[i + 1] - self.path[i])
            for i in range(self.n_legs)
        ])
        self.total_route_dist = self.leg_dists.sum()

        # GA reference speeds — flatten into per-step lookup
        self.ga_speed_plans = ga_speed_plans        # list of arrays
        self._build_ga_reference()

        # Maximum possible values for normalisation
        self._max_dist = np.sqrt(2) * AREA_SIZE     # diagonal of the area
        self.max_steps = RL_STEPS_PER_EP

        # State variables (set during reset)
        self._reset_state()

    # ── GA reference builder ──────────────────────────────────

    def _build_ga_reference(self):
        """
        Build a flat lookup: for each (leg, fractional_progress) → GA speed.
        We store per-leg speed arrays and interpolate during the episode.
        """
        self.ga_speeds_per_leg = []
        for i in range(self.n_legs):
            if i < len(self.ga_speed_plans) and self.ga_speed_plans[i] is not None:
                self.ga_speeds_per_leg.append(
                    np.array(self.ga_speed_plans[i], dtype=np.float64))
            else:
                # fallback: constant optimal speed
                from drone2_energy import optimal_mr_speed
                v_mr = optimal_mr_speed()
                self.ga_speeds_per_leg.append(np.full(20, v_mr))

    def _ga_speed_at(self, leg_idx: int, progress: float) -> float:
        """Interpolate GA speed for current position within a leg."""
        speeds = self.ga_speeds_per_leg[leg_idx]
        slot   = int(progress * (len(speeds) - 1))
        slot   = min(slot, len(speeds) - 1)
        return float(speeds[slot])

    # ── reset ─────────────────────────────────────────────────

    def _reset_state(self):
        self.current_leg     = 0
        self.leg_progress    = 0.0          # fraction of current leg completed
        self.position        = self.path[0].copy()
        self.energy_remaining = RL_ENERGY_BUDGET
        self.data_collected  = 0.0
        self.current_speed   = 0.0
        self.step_count      = 0
        self.done            = False
        self.mission_success = False

        # Per-step logging
        self.speed_log       = []
        self.energy_log      = []
        self.position_log    = [self.position.copy()]

    def reset(self) -> np.ndarray:
        """Reset environment and return initial observation."""
        self._reset_state()
        return self._get_obs()

    # ── observation ───────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        ga_speed = self._ga_speed_at(
            min(self.current_leg, self.n_legs - 1), self.leg_progress)

        # Distance to next waypoint (end of current leg)
        if self.current_leg < self.n_legs:
            target   = self.path[self.current_leg + 1]
            dist_wp  = np.linalg.norm(target - self.position)
        else:
            dist_wp = 0.0

        # Distance back to DC
        dist_dc = np.linalg.norm(self.dc_pos - self.position)

        # Is collecting? (legs 1..n_wp are collection legs)
        is_coll = 1.0 if (0 < self.current_leg < self.n_legs - 1) else 0.0

        obs = np.array([
            self.leg_progress,                              # [0] progress 0→1
            self.energy_remaining / RL_ENERGY_BUDGET,       # [1] energy fraction
            self.current_speed / V_MAX,                     # [2] speed norm
            dist_wp / self._max_dist,                       # [3] dist to next WP
            dist_dc / self._max_dist,                       # [4] dist to DC
            self.data_collected / RL_DATA_CAPACITY,          # [5] data fraction
            ga_speed / V_MAX,                               # [6] GA speed norm
            is_coll,                                        # [7] collecting flag
        ], dtype=np.float32)

        return obs

    # ── step ──────────────────────────────────────────────────

    def step(self, action: float):
        """
        Execute one decision step.

        Parameters
        ----------
        action : float in [-1, 1]
            Speed adjustment factor.
            actual_speed = ga_speed × (1 + 0.3 × action)

        Returns
        -------
        obs, reward, done, info
        """
        if self.done:
            return self._get_obs(), 0.0, True, {}

        self.step_count += 1

        # ── 1. Compute actual speed ───────────────────────────
        ga_speed = self._ga_speed_at(
            min(self.current_leg, self.n_legs - 1), self.leg_progress)
        action   = float(np.clip(action, self.ACT_LOW, self.ACT_HIGH))

        actual_speed = ga_speed * (1.0 + 0.3 * action)
        actual_speed = float(np.clip(actual_speed, V_MIN, V_MAX))
        self.current_speed = actual_speed

        # ── 2. Compute distance travelled in this step ────────
        # Each step covers a fraction of the current leg
        leg_dist   = self.leg_dists[min(self.current_leg, self.n_legs - 1)]
        # Adaptive time-step: dt = leg_dist / (n_remaining_steps * speed)
        remaining_steps = max(1, self.max_steps - self.step_count)
        dt = max(0.5, leg_dist / (actual_speed * 20))   # ~20 sub-steps per leg
        dist_step  = actual_speed * dt

        # ── 3. Energy consumed ────────────────────────────────
        power = flight_power(actual_speed)
        is_coll = (0 < self.current_leg < self.n_legs - 1)
        if is_coll:
            power += P_ISAC

        energy_used = power * dt
        self.energy_remaining -= energy_used
        self.energy_log.append(energy_used)

        # ── 4. Advance position along current leg ─────────────
        if self.current_leg < self.n_legs:
            target    = self.path[self.current_leg + 1]
            direction = target - self.position
            leg_remaining = np.linalg.norm(direction)

            if leg_remaining < 1e-6:
                # Already at target — advance to next leg
                progress_made = 0.0
                self._advance_leg()
            elif dist_step >= leg_remaining:
                # Finish this leg
                progress_made = leg_remaining / leg_dist
                self.position = target.copy()
                self.leg_progress = 1.0

                # Data collection at waypoint
                if is_coll:
                    data_gain = min(RL_DATA_CAPACITY / self.n_wp,
                                   RL_DATA_CAPACITY - self.data_collected)
                    self.data_collected += data_gain

                self._advance_leg()
            else:
                # Partial progress
                direction_norm = direction / (leg_remaining + 1e-9)
                self.position += direction_norm * dist_step
                progress_made  = dist_step / leg_dist
                self.leg_progress += progress_made
                self.leg_progress  = min(self.leg_progress, 1.0)
        else:
            progress_made = 0.0

        self.speed_log.append(actual_speed)
        self.position_log.append(self.position.copy())

        # ── 5. Check termination ──────────────────────────────
        reward = 0.0

        if self.energy_remaining <= 0:
            self.energy_remaining = 0.0
            self.done = True
            reward -= RL_PENALTY_FAIL
            return self._get_obs(), reward, True, self._info()

        if self.current_leg >= self.n_legs:
            self.done = True
            self.mission_success = True
            reward += RL_BONUS_COMPLETE
            return self._get_obs(), reward, True, self._info()

        if self.step_count >= self.max_steps:
            self.done = True
            # Partial credit based on progress
            total_progress = (self.current_leg + self.leg_progress) / self.n_legs
            reward += RL_BONUS_COMPLETE * total_progress * 0.3
            return self._get_obs(), reward, True, self._info()

        # ── 6. Per-step reward ────────────────────────────────
        # Energy penalty (normalised)
        reward -= RL_W_ENERGY * (energy_used / RL_ENERGY_BUDGET)

        # Progress reward
        reward += RL_W_PROGRESS * progress_made

        # Collection bonus
        if is_coll and self.leg_progress > 0.8:
            reward += RL_W_COLLECT * 0.1   # small bonus for being close

        # Stability penalty (deviation from GA speed)
        speed_dev = (actual_speed - ga_speed) / V_MAX
        reward -= RL_W_STABILITY * speed_dev ** 2

        return self._get_obs(), float(reward), False, self._info()

    # ── helpers ───────────────────────────────────────────────

    def _advance_leg(self):
        """Move to the next leg of the route."""
        self.current_leg  += 1
        self.leg_progress  = 0.0

    def _info(self) -> dict:
        return {
            'step'             : self.step_count,
            'current_leg'      : self.current_leg,
            'energy_remaining' : self.energy_remaining,
            'energy_used_total': RL_ENERGY_BUDGET - self.energy_remaining,
            'data_collected'   : self.data_collected,
            'mission_success'  : self.mission_success,
            'speed_log'        : self.speed_log.copy(),
            'energy_log'       : self.energy_log.copy(),
            'position_log'     : [p.copy() for p in self.position_log],
        }

    # ── convenience: run GA-only baseline for comparison ──────

    def run_ga_baseline(self) -> dict:
        """
        Execute the mission using only GA speeds (no RL adjustment).
        Returns the same info dict as a full RL episode.
        """
        self.reset()
        total_energy = 0.0
        speeds_used  = []

        for leg_i in range(self.n_legs):
            dist = self.leg_dists[leg_i]
            ga_sp = self.ga_speeds_per_leg[leg_i]
            is_coll = (0 < leg_i < self.n_legs - 1)

            for v in ga_sp:
                v     = float(v)
                dt    = dist / (ga_sp.sum() + 1e-9) / len(ga_sp) * len(ga_sp)
                dt    = dist / (v * len(ga_sp) + 1e-9)
                power = flight_power(v) + (P_ISAC if is_coll else 0.0)
                total_energy += power * dt
                speeds_used.append(v)

        return {
            'energy_used_total' : total_energy,
            'speed_log'         : speeds_used,
            'mission_success'   : True,
        }
