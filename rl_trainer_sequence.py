"""
rl_trainer_sequence.py
New training routine for unified Drone2 RL agent.

Replaces ACO + GA with pure RL for sequence + speed planning.

Training workflow:
  1. Generate world + waypoints for each region
  2. For each episode:
     - Agent plans sequence + speeds
     - Env simulates mission energy
     - Compute reward
     - PPO update
  3. Track convergence metrics
  4. Save trained model
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from environment import World
from rl_env_sequence import Drone2SequencePlanningEnv
from rl_agent_sequence import SequencePlanningPPOAgent
from config import (
    RL_EPISODES, DC_POS, SEED, NUM_REGIONS,
    RL_ENERGY_BUDGET,
)

np.random.seed(SEED)

# ── Paths ─────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH_SEQ = os.path.join(SCRIPT_DIR, "rl_model_sequence.pth")
PLOT_PATH_SEQ = os.path.join(SCRIPT_DIR, "rl_training_sequence_convergence.png")


def train_rl_sequence(verbose: bool = True):
    """
    Train the unified RL agent for sequence + speed planning.
    
    Parameters
    ----------
    verbose : bool
        Print training progress
    """
    print("\n" + "="*70)
    print("  RL SEQUENCE + SPEED PLANNING TRAINING")
    print("="*70)
    
    # ── Create world ──────────────────────────────────────────────────
    print("\n[1/3] Generating simulation world …")
    world = World()
    
    # ── Prepare training data ─────────────────────────────────────────
    print("[2/3] Preparing environments for all regions …")
    envs = []
    for region_idx in range(NUM_REGIONS):
        region = world.regions[region_idx]
        d1_pos = region['drone1_pos']
        wp_xy = d1_pos[:, :2]
        
        env = Drone2SequencePlanningEnv(
            waypoints=wp_xy,
            dc_pos=DC_POS,
            energy_budget=RL_ENERGY_BUDGET,
        )
        envs.append(env)
    
    # Determine agent dimensions
    obs_dim = envs[0].obs_dim
    seq_dim = envs[0].seq_dim
    speed_dim = envs[0].speed_dim
    
    if verbose:
        print(f"  • {NUM_REGIONS} regions with {seq_dim} waypoints each")
        print(f"  • Observation dimension: {obs_dim}")
        print(f"  • Sequence action dimension: {seq_dim}")
        print(f"  • Speed action dimension: {speed_dim}")
    
    # ── Initialize agent ──────────────────────────────────────────────
    print("\n[3/3] Initializing PPO agent …")
    agent = SequencePlanningPPOAgent(obs_dim, seq_dim, speed_dim)
    
    # ── Training loop ─────────────────────────────────────────────────
    print("\nStarting training loop …\n")
    
    episode_rewards = []
    episode_energies = []
    episode_success_rates = []
    
    for episode in range(RL_EPISODES):
        region_rewards = []
        region_energies = []
        region_successes = []
        
        trajectories = []
        
        # Train on all regions in this episode
        for region_idx, env in enumerate(envs):
            obs = env.reset()
            
            # Agent plans sequence + speeds
            seq_logits, speed_logits, log_prob, value = agent.get_action(obs)
            
            # Simulate mission
            reward, done, info = env.step_sequence(seq_logits, speed_logits)
            
            trajectories.append({
                'obs': obs,
                'action': (seq_logits, speed_logits),
                'reward': reward,
                'done': done,
                'value': value,
                'log_prob': log_prob,
            })
            
            region_rewards.append(reward)
            region_energies.append(info['total_energy_J'])
            region_successes.append(1.0 if info['success'] else 0.0)
        
        # PPO update
        agent.update(trajectories)
        
        # Aggregate metrics
        avg_reward = np.mean(region_rewards)
        avg_energy = np.mean(region_energies)
        success_rate = np.mean(region_successes)
        
        episode_rewards.append(avg_reward)
        episode_energies.append(avg_energy)
        episode_success_rates.append(success_rate)
        
        # Progress output
        if verbose and (episode + 1) % 50 == 0:
            print(f"  Episode {episode+1:3d}/{RL_EPISODES} | "
                  f"Reward: {avg_reward:7.2f} | "
                  f"Energy: {avg_energy:9.1f} J | "
                  f"Success: {success_rate:.2%}")
    
    print("\n✓ Training complete.")
    
    # ── Save model ────────────────────────────────────────────────────
    print(f"\nSaving model to {MODEL_PATH_SEQ} …")
    agent.save(MODEL_PATH_SEQ)
    
    # ── Plot convergence ──────────────────────────────────────────────
    print(f"Saving convergence plot to {PLOT_PATH_SEQ} …")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Plot 1: Reward
    axes[0].plot(episode_rewards, 'b-', alpha=0.7, linewidth=1.5)
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Average Reward')
    axes[0].set_title('Training Reward Convergence')
    axes[0].grid(True, alpha=0.3)
    
    # Plot 2: Energy consumption
    axes[1].plot(episode_energies, 'r-', alpha=0.7, linewidth=1.5)
    axes[1].axhline(y=RL_ENERGY_BUDGET, color='k', linestyle='--', label='Energy Budget')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Avg Energy (J)')
    axes[1].set_title('Energy Consumption Convergence')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # Plot 3: Success rate
    axes[2].plot(episode_success_rates, 'g-', alpha=0.7, linewidth=1.5)
    axes[2].set_ylim([0, 1.05])
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Success Rate')
    axes[2].set_title('Mission Success Rate')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOT_PATH_SEQ, dpi=150, bbox_inches='tight')
    plt.close()
    
    print("✓ Plot saved.\n")
    
    # ── Final statistics ──────────────────────────────────────────────
    print("="*70)
    print("  TRAINING SUMMARY")
    print("="*70)
    print(f"  Final avg reward:    {episode_rewards[-1]:7.2f}")
    print(f"  Final avg energy:    {episode_energies[-1]:9.1f} J")
    print(f"  Final success rate:  {episode_success_rates[-1]:.2%}")
    print(f"  Best reward:         {max(episode_rewards):7.2f}")
    print(f"  Lowest energy:       {min(episode_energies):9.1f} J")
    print(f"  Max success rate:    {max(episode_success_rates):.2%}")
    print("="*70 + "\n")


if __name__ == "__main__":
    train_rl_sequence(verbose=True)
