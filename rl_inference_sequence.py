"""
rl_inference_sequence.py
Inference helper for trained sequence planning agent.

Loads the trained model and runs it on regions.
"""

import os
import numpy as np
import sys

sys.path.insert(0, os.path.dirname(__file__))

from rl_agent_sequence import SequencePlanningPPOAgent
from rl_env_sequence import Drone2SequencePlanningEnv
from config import SEED

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH_SEQ = os.path.join(SCRIPT_DIR, "rl_model_sequence.pth")


def run_rl_sequence_inference(waypoints: np.ndarray, dc_pos: np.ndarray,
                               energy_budget: float = 50000.0) -> dict:
    """
    Run trained RL agent on a single region.
    
    Returns dict with mission results.
    """
    # Load agent
    obs_dim = len(waypoints) * 2 + 1 + 2
    seq_dim = len(waypoints)
    speed_dim = len(waypoints) - 1
    
    agent = SequencePlanningPPOAgent(obs_dim, seq_dim, speed_dim)
    
    if not agent.load(MODEL_PATH_SEQ):
        return None
    
    # Create environment
    env = Drone2SequencePlanningEnv(waypoints, dc_pos, energy_budget)
    
    # Get observation and run inference
    obs = env.reset()
    seq_logits, speed_logits, _, _ = agent.get_action(obs)
    
    reward, done, info = env.step_sequence(seq_logits, speed_logits)
    
    return {
        'reward': reward,
        'energy_J': info['total_energy_J'],
        'distance_m': info['total_distance_m'],
        'success': info['success'],
        'sequence': info['sequence'],
        'speeds': info['speeds'],
    }
