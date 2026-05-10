"""
rl_env_sequence.py
New unified RL environment for Drone2 mission planning.

The RL agent now directly controls:
  1. Visit sequence (which Drone1s to visit in what order)
  2. Speed profile (flight speed on each leg)

This replaces the ACO + GA pipeline with a single learned policy.

Observation: [waypoint_positions_flat, energy_remaining_frac, dc_position]
Action:     [sequence_logits (N dims), speed_vector (N-1 dims)]
"""

import numpy as np
from drone2_energy import flight_power, leg_energy, collect_energy
from config import (
    V_MIN, V_MAX, COLLECT_RADIUS, P_ISAC, H_DRONE1, H_DRONE2,
    RL_ENERGY_BUDGET, RL_DATA_CAPACITY, RL_W_ENERGY, RL_W_PROGRESS,
    RL_W_COLLECT, RL_BONUS_COMPLETE, RL_PENALTY_FAIL, SEED,
)


class Drone2SequencePlanningEnv:
    """
    RL environment where agent plans full Drone2 mission:
      - Chooses the order to visit all N waypoints (Drone1 hover positions)
      - Chooses speed for each leg
      - Starts and ends at DC

    State observation:
      [waypoint_positions (N*2), energy_budget_fraction, dc_position (2)]
      Total: 2N + 3 dimensions

    Action space:
      - sequence_logits: (N,) - unnormalized log-probabilities for visiting order
      - speed_vector: (N-1,) - normalized speed for each leg [0, 1] → [V_MIN, V_MAX]
      
    Episode:
      - Agent outputs sequence + speeds
      - Env simulates drone following the planned route
      - Reward based on energy efficiency + mission completion
    """

    def __init__(self, waypoints: np.ndarray, dc_pos: np.ndarray,
                 energy_budget: float = RL_ENERGY_BUDGET):
        """
        Parameters
        ----------
        waypoints : (N, 2) array
            XY positions of all Drone1s in this region to visit
        dc_pos : (2,) array
            Data center position (start/end)
        energy_budget : float
            Available battery energy (Joules)
        """
        self.waypoints = waypoints.astype(np.float32)  # (N, 2)
        self.N = len(waypoints)
        self.dc_pos = dc_pos.astype(np.float32)  # (2,)
        self.energy_budget = energy_budget
        
        # Observation/Action dimensions
        self.obs_dim = self.N * 2 + 1 + 2  # waypoints + energy_frac + dc_pos
        self.seq_dim = self.N               # sequence logits
        self.speed_dim = self.N - 1         # speeds for N-1 legs
        self.action_dim = self.seq_dim + self.speed_dim
        
        self.rng = np.random.default_rng(SEED)

    def observation(self) -> np.ndarray:
        """Return current observation (always the same in this formulation)."""
        energy_frac = 1.0  # Start with full battery
        obs = np.concatenate([
            self.waypoints.flatten(),           # (2N,)
            np.array([energy_frac]),             # (1,)
            self.dc_pos                          # (2,)
        ]).astype(np.float32)
        return obs

    def step_sequence(self, seq_logits: np.ndarray, speed_vector: np.ndarray):
        """
        Simulate the planned mission.
        
        Parameters
        ----------
        seq_logits : (N,) array
            Raw logits for visiting order (unnormalized)
        speed_vector : (N-1,) array
            Normalized speeds in [0, 1], mapped to [V_MIN, V_MAX]
        
        Returns
        -------
        reward : float
            Total reward for this mission
        done : bool
            Always True (one-shot episode)
        info : dict
            Energy consumed, distance traveled, success flag, etc.
        """
        # Parse sequence: convert logits to permutation
        sequence_probs = self._softmax(seq_logits)
        sequence = np.argsort(-seq_logits)  # Greedy: highest logits first
        
        # Parse speeds: normalize to [V_MIN, V_MAX]
        speeds = V_MIN + (V_MAX - V_MIN) * np.clip(speed_vector, 0, 1)
        
        # Build full route: DC → waypoints (in sequence) → DC
        route = [self.dc_pos] + [self.waypoints[i] for i in sequence] + [self.dc_pos]
        
        # Simulate energy consumption
        total_energy = 0.0
        total_distance = 0.0
        success = True
        
        for leg_idx in range(len(route) - 1):
            start_pos = route[leg_idx]
            end_pos = route[leg_idx + 1]
            
            if leg_idx == 0:  # DC → first waypoint
                speed = speeds[0] if len(speeds) > 0 else V_MIN
                leg_energy_j = leg_energy(start_pos, end_pos, speed)
            elif leg_idx == len(route) - 2:  # Last waypoint → DC
                speed = speeds[-1] if len(speeds) > 0 else V_MIN
                leg_energy_j = leg_energy(start_pos, end_pos, speed)
            else:  # Waypoint → Waypoint
                speed = speeds[leg_idx - 1]
                # Assume drone collects while transiting through COLLECT_RADIUS
                dist = np.linalg.norm(end_pos - start_pos)
                if dist < COLLECT_RADIUS:
                    leg_energy_j = collect_energy(dist, speed)
                else:
                    chord = min(COLLECT_RADIUS, dist)
                    leg_energy_j = collect_energy(chord, speed) + leg_energy(
                        start_pos, end_pos, speed)
            
            total_energy += leg_energy_j
            total_distance += np.linalg.norm(end_pos - start_pos)
        
        # Check mission success
        if total_energy > self.energy_budget:
            success = False
        
        # Compute reward
        reward = self._compute_reward(total_energy, total_distance, success)
        
        return reward, True, {
            'total_energy_J': total_energy,
            'total_distance_m': total_distance,
            'success': success,
            'sequence': sequence,
            'speeds': speeds,
        }

    def _softmax(self, logits: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        logits = logits - np.max(logits)
        exp = np.exp(logits)
        return exp / np.sum(exp)

    def _compute_reward(self, energy_j: float, distance_m: float, success: bool) -> float:
        """
        Reward function combining energy efficiency and mission completion.
        
        Energy reward (negative): minimize consumption
        Progress reward: bonus for completing sequence
        Penalty: if energy budget exceeded
        """
        # Base reward: penalize energy consumption
        energy_reward = -RL_W_ENERGY * energy_j / 1000.0  # in kJ
        
        # Progress reward: distance traveled (encourages completing mission)
        progress_reward = RL_W_PROGRESS * (distance_m / (self.N * 200.0))
        
        # Mission completion bonus
        if success:
            reward = energy_reward + progress_reward + RL_BONUS_COMPLETE
        else:
            reward = energy_reward + progress_reward - RL_PENALTY_FAIL
        
        return float(reward)

    def reset(self):
        """Reset for next episode (stateless)."""
        return self.observation()
