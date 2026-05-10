"""
rl_trainer.py
Training loop for the PPO agent on Drone2 speed control.

Workflow
────────
  1. Create the simulation world + run ACO/GA to get baselines
  2. For each region, create an RL environment
  3. Train the PPO agent across all regions simultaneously
  4. Save the trained model and produce convergence plots
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))

from environment import World
from aco import ACO_TSP
from ga import GA_SpeedPlanner
from drone2_energy import optimal_mr_speed
from rl_environment import Drone2RLEnv
from rl_agent import PPOAgent
from config import (
    RL_EPISODES, RL_STEPS_PER_EP, DC_POS, SEED,
    NUM_REGIONS, V_MIN, V_MAX,
)

# ── paths ─────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(SCRIPT_DIR, "rl_model.pth")
PLOT_PATH   = os.path.join(SCRIPT_DIR, "rl_training_convergence.png")


def _prepare_region_data(world, region_idx):
    """
    Run ACO + GA for a single region and return
    (waypoints_xy, ga_speed_plans, aco_result, ga_energy).
    """
    region = world.regions[region_idx]
    d1_pos = region['drone1_pos']
    wp_xy  = d1_pos[:, :2]
    v_mr   = optimal_mr_speed()

    # ACO
    aco = ACO_TSP(waypoints=wp_xy,
                  start_pos=world.dc_pos,
                  end_pos=world.dc_pos,
                  speed=v_mr)
    aco_res = aco.optimise()
    seq     = aco_res['sequence']

    # Build ordered waypoints according to ACO sequence
    ordered_wp = wp_xy[seq]

    # Build full path for GA: DC → wp[0] → wp[1] → … → DC
    path_points = [world.dc_pos] + [wp_xy[s] for s in seq] + [world.dc_pos]

    ga_speed_plans = []
    ga_total_energy = 0.0

    for leg_i in range(len(path_points) - 1):
        p_a  = np.array(path_points[leg_i])
        p_b  = np.array(path_points[leg_i + 1])
        dist = np.linalg.norm(p_b - p_a)
        is_collect = (leg_i > 0 and leg_i < len(path_points) - 1)

        ga = GA_SpeedPlanner(leg_length=dist, collect=is_collect)
        res = ga.optimise()
        ga_speed_plans.append(res['speeds'])
        ga_total_energy += res['energy_J']

    return ordered_wp, ga_speed_plans, aco_res, ga_total_energy


def train_rl(verbose: bool = True):
    """
    Train the PPO agent across all regions.

    Returns
    -------
    agent          : PPOAgent       (trained)
    reward_history : list of float  (mean episode reward per training episode)
    energy_history : list of float  (RL energy per episode)
    ga_energies    : list of float  (GA baseline energy per region)
    """
    if verbose:
        print(f"\n{'='*65}")
        print(f"  RL Training - PPO for Drone2 Dynamic Speed Control")
        print(f"{'='*65}")

    world = World()

    # ── Prepare all region environments ───────────────────────
    envs            = []
    ga_energies     = []
    region_names    = []

    for r_idx in range(NUM_REGIONS):
        wp, ga_plans, aco_res, ga_e = _prepare_region_data(world, r_idx)
        env = Drone2RLEnv(
            waypoints=wp,
            dc_pos=world.dc_pos,
            ga_speed_plans=ga_plans,
            seed=SEED + r_idx,
        )
        envs.append(env)
        ga_energies.append(ga_e)
        region_names.append(f"Region {r_idx + 1}")

        if verbose:
            print(f"  Region {r_idx+1}: {len(wp)} waypoints, "
                  f"GA energy = {ga_e:.1f} J")

    # ── Create agent ──────────────────────────────────────────
    agent = PPOAgent(obs_dim=Drone2RLEnv.OBS_DIM,
                     act_dim=Drone2RLEnv.ACT_DIM)

    # ── Training loop ─────────────────────────────────────────
    reward_history = []
    energy_history = []

    if verbose:
        print(f"\n  Training for {RL_EPISODES} episodes ...\n")

    for ep in range(RL_EPISODES):
        # Collect trajectories from ALL regions
        buffer = {
            'obs': [], 'actions': [], 'log_probs': [],
            'rewards': [], 'dones': [], 'next_obs': [],
        }
        ep_rewards = []
        ep_energies = []

        for env in envs:
            obs  = env.reset()
            done = False

            while not done:
                action, log_prob = agent.select_action(obs, deterministic=False)
                next_obs, reward, done, info = env.step(action[0])

                buffer['obs'].append(obs)
                buffer['actions'].append(action)
                buffer['log_probs'].append(log_prob)
                buffer['rewards'].append(reward)
                buffer['dones'].append(done)
                buffer['next_obs'].append(next_obs)

                obs = next_obs

            ep_rewards.append(sum(buffer['rewards'][-env.step_count:]))
            ep_energies.append(info.get('energy_used_total', 0))

        # ── PPO update ────────────────────────────────────────
        if len(buffer['obs']) > 0:
            losses = agent.update(buffer)

        mean_reward = np.mean(ep_rewards)
        mean_energy = np.mean(ep_energies)
        reward_history.append(mean_reward)
        energy_history.append(mean_energy)

        if verbose and (ep + 1) % 50 == 0:
            print(f"  Episode {ep+1:4d}/{RL_EPISODES}  |  "
                  f"Reward: {mean_reward:+8.2f}  |  "
                  f"Energy: {mean_energy:8.1f} J  |  "
                  f"Actor L: {losses['actor_loss']:.4f}  "
                  f"Critic L: {losses['critic_loss']:.4f}")

    # ── Save model ────────────────────────────────────────────
    agent.save(MODEL_PATH)

    # ── Final evaluation (deterministic) ──────────────────────
    if verbose:
        print(f"\n{'-'*65}")
        print(f"  Final Evaluation (deterministic policy)")
        print(f"{'-'*65}")

    rl_final_energies = []
    for r_idx, env in enumerate(envs):
        info = agent.run_episode(env, deterministic=True)
        rl_e = info['energy_used_total']
        ga_e = ga_energies[r_idx]
        improvement = (ga_e - rl_e) / (ga_e + 1e-9) * 100
        rl_final_energies.append(rl_e)

        if verbose:
            print(f"  Region {r_idx+1}: GA = {ga_e:8.1f} J  |  "
                  f"RL = {rl_e:8.1f} J  |  "
                  f"Change = {improvement:+.1f}%")

    if verbose:
        total_ga = sum(ga_energies)
        total_rl = sum(rl_final_energies)
        print(f"  {'-'*50}")
        print(f"  TOTAL:   GA = {total_ga:8.1f} J  |  "
              f"RL = {total_rl:8.1f} J  |  "
              f"Change = {(total_ga - total_rl) / (total_ga + 1e-9) * 100:+.1f}%")

    # ── Training convergence plot ─────────────────────────────
    _plot_training(reward_history, energy_history, ga_energies)

    return agent, reward_history, energy_history, ga_energies


def _plot_training(reward_hist, energy_hist, ga_energies):
    """Save a 2-panel convergence plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 5))
    fig.patch.set_facecolor('#0D1117')

    # ── Panel 1: Episode reward ───────────────────────────────
    ax1.set_facecolor('#161B22')
    episodes = np.arange(1, len(reward_hist) + 1)

    # Smoothed curve
    window = min(25, len(reward_hist) // 4)
    if window > 1:
        smoothed = np.convolve(reward_hist, np.ones(window)/window, mode='valid')
        ax1.plot(episodes[:len(smoothed)], smoothed,
                 color='#4ECDC4', lw=2.5, label='Smoothed (25-ep)')
    ax1.plot(episodes, reward_hist, color='#4ECDC4', alpha=0.2, lw=0.8,
             label='Raw')

    ax1.set_xlabel('Episode', color='#CCCCCC')
    ax1.set_ylabel('Mean Reward', color='#CCCCCC')
    ax1.set_title('PPO Training — Episode Reward', color='white',
                  fontweight='bold')
    ax1.tick_params(colors='#AAAAAA')
    ax1.legend(fontsize=9, facecolor='#1C1C1C', labelcolor='white',
               edgecolor='#444')
    ax1.grid(color='#2A2A2A')
    for sp in ax1.spines.values():
        sp.set_edgecolor('#333')

    # ── Panel 2: Energy comparison ────────────────────────────
    ax2.set_facecolor('#161B22')

    if window > 1:
        smoothed_e = np.convolve(energy_hist,
                                  np.ones(window)/window, mode='valid')
        ax2.plot(episodes[:len(smoothed_e)], smoothed_e,
                 color='#FF6B6B', lw=2.5, label='RL Energy (smoothed)')
    ax2.plot(episodes, energy_hist, color='#FF6B6B', alpha=0.2, lw=0.8)

    # GA baseline
    ga_mean = np.mean(ga_energies)
    ax2.axhline(ga_mean, color='#FFD700', lw=2, linestyle='--',
                label=f'GA Baseline ({ga_mean:.0f} J)')

    ax2.set_xlabel('Episode', color='#CCCCCC')
    ax2.set_ylabel('Mean Drone2 Energy (J)', color='#CCCCCC')
    ax2.set_title('PPO Training — Energy vs GA Baseline', color='white',
                  fontweight='bold')
    ax2.tick_params(colors='#AAAAAA')
    ax2.legend(fontsize=9, facecolor='#1C1C1C', labelcolor='white',
               edgecolor='#444')
    ax2.grid(color='#2A2A2A')
    for sp in ax2.spines.values():
        sp.set_edgecolor('#333')

    plt.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    print(f"\n  Training plot saved -> {PLOT_PATH}")
    plt.close(fig)


# ─────────────────────────────────────────────────────────────
# Standalone training entry point
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train_rl(verbose=True)
