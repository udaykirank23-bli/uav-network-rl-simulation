"""
rl_agent.py
PPO (Proximal Policy Optimisation) agent for Drone2 speed control.

Architecture
────────────
  Actor  : MLP(8 → 64 → 64 → 1) → Gaussian policy  (mean + learned log_std)
  Critic : MLP(8 → 64 → 64 → 1) → state value V(s)

The agent outputs a continuous speed-adjustment action in [-1, 1].
Training uses the clipped PPO objective with GAE advantage estimation.
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from config import (
    RL_GAMMA, RL_LAMBDA, RL_CLIP_EPS,
    RL_LR_ACTOR, RL_LR_CRITIC, RL_BATCH_SIZE,
    RL_EPOCHS, RL_HIDDEN_DIM, SEED,
)


# ─────────────────────────────────────────────────────────────
# Neural network modules
# ─────────────────────────────────────────────────────────────

class Actor(nn.Module):
    """Gaussian policy network: obs → (mean, std) of action distribution."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = RL_HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.mean_head    = nn.Linear(hidden, act_dim)
        self.log_std_head = nn.Parameter(torch.zeros(act_dim))   # learned

    def forward(self, obs):
        h    = self.net(obs)
        mean = torch.tanh(self.mean_head(h))   # bounded to [-1, 1]
        std  = self.log_std_head.exp().expand_as(mean)
        return mean, std

    def get_distribution(self, obs):
        mean, std = self.forward(obs)
        return Normal(mean, std)

    def act(self, obs, deterministic=False):
        dist = self.get_distribution(obs)
        if deterministic:
            action = dist.mean
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob


class Critic(nn.Module):
    """State-value network: obs → V(s)."""

    def __init__(self, obs_dim: int, hidden: int = RL_HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


# ─────────────────────────────────────────────────────────────
# PPO Agent
# ─────────────────────────────────────────────────────────────

class PPOAgent:
    """
    Proximal Policy Optimisation agent.

    Usage
    -----
    >>> agent = PPOAgent(obs_dim=8, act_dim=1)
    >>> obs = env.reset()
    >>> action, log_prob = agent.select_action(obs)
    >>> ...
    >>> agent.update(trajectory_buffer)
    """

    def __init__(self, obs_dim: int, act_dim: int, device: str = 'cpu'):
        torch.manual_seed(SEED)
        self.device = torch.device(device)

        self.actor  = Actor(obs_dim, act_dim).to(self.device)
        self.critic = Critic(obs_dim).to(self.device)

        self.optim_actor  = optim.Adam(self.actor.parameters(),  lr=RL_LR_ACTOR)
        self.optim_critic = optim.Adam(self.critic.parameters(), lr=RL_LR_CRITIC)

        self.obs_dim = obs_dim
        self.act_dim = act_dim

    # ── action selection ──────────────────────────────────────

    def select_action(self, obs: np.ndarray, deterministic: bool = False):
        """
        Select an action given a single observation.
        Returns (action_np, log_prob_np).
        """
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
        with torch.no_grad():
            action, log_prob = self.actor.act(obs_t, deterministic=deterministic)
        return action.cpu().numpy().flatten(), log_prob.cpu().numpy().item()

    # ── GAE computation ───────────────────────────────────────

    def _compute_gae(self, rewards, values, dones):
        """
        Generalised Advantage Estimation.

        Parameters
        ----------
        rewards : (T,) array
        values  : (T+1,) array   — includes bootstrap value at end
        dones   : (T,) array of booleans

        Returns
        -------
        advantages : (T,) tensor
        returns    : (T,) tensor
        """
        T          = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae        = 0.0

        for t in reversed(range(T)):
            if dones[t]:
                delta = rewards[t] - values[t]
                gae   = delta
            else:
                delta = rewards[t] + RL_GAMMA * values[t + 1] - values[t]
                gae   = delta + RL_GAMMA * RL_LAMBDA * gae
            advantages[t] = gae

        returns = advantages + values[:T]
        return (torch.FloatTensor(advantages).to(self.device),
                torch.FloatTensor(returns).to(self.device))

    # ── PPO update ────────────────────────────────────────────

    def update(self, buffer: dict) -> dict:
        """
        Perform PPO update from a trajectory buffer.

        buffer keys:
            'obs'       : (T, obs_dim)
            'actions'   : (T, act_dim)
            'log_probs' : (T,)
            'rewards'   : (T,)
            'dones'     : (T,)
            'next_obs'  : (T, obs_dim)   — only last entry needed for bootstrap
        """
        obs       = torch.FloatTensor(np.array(buffer['obs'])).to(self.device)
        actions   = torch.FloatTensor(np.array(buffer['actions'])).to(self.device)
        old_lp    = torch.FloatTensor(np.array(buffer['log_probs'])).to(self.device)
        rewards   = np.array(buffer['rewards'], dtype=np.float32)
        dones     = np.array(buffer['dones'], dtype=np.float32)

        # Compute values for all observations + bootstrap
        with torch.no_grad():
            all_obs = torch.FloatTensor(
                np.array(buffer['obs'] + [buffer['next_obs'][-1]])
            ).to(self.device)
            values = self.critic(all_obs).cpu().numpy()

        advantages, returns = self._compute_gae(rewards, values, dones)

        # Normalise advantages
        adv_mean = advantages.mean()
        adv_std  = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        T = len(rewards)
        indices = np.arange(T)

        # ── Mini-batch PPO epochs ─────────────────────────────
        total_actor_loss  = 0.0
        total_critic_loss = 0.0
        n_updates = 0

        for _ in range(RL_EPOCHS):
            np.random.shuffle(indices)
            for start in range(0, T, RL_BATCH_SIZE):
                end = min(start + RL_BATCH_SIZE, T)
                idx = indices[start:end]

                b_obs  = obs[idx]
                b_act  = actions[idx]
                b_olp  = old_lp[idx]
                b_adv  = advantages[idx]
                b_ret  = returns[idx]

                # ── Actor loss (clipped surrogate) ────────────
                dist    = self.actor.get_distribution(b_obs)
                new_lp  = dist.log_prob(b_act).sum(dim=-1)
                ratio   = torch.exp(new_lp - b_olp)

                surr1   = ratio * b_adv
                surr2   = torch.clamp(ratio, 1 - RL_CLIP_EPS,
                                       1 + RL_CLIP_EPS) * b_adv
                actor_loss = -torch.min(surr1, surr2).mean()

                # Entropy bonus for exploration
                entropy = dist.entropy().mean()
                actor_loss -= 0.01 * entropy

                self.optim_actor.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.optim_actor.step()

                # ── Critic loss (MSE) ─────────────────────────
                v_pred      = self.critic(b_obs)
                critic_loss = nn.functional.mse_loss(v_pred, b_ret)

                self.optim_critic.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.optim_critic.step()

                total_actor_loss  += actor_loss.item()
                total_critic_loss += critic_loss.item()
                n_updates += 1

        return {
            'actor_loss'  : total_actor_loss  / max(n_updates, 1),
            'critic_loss' : total_critic_loss / max(n_updates, 1),
        }

    # ── save / load ───────────────────────────────────────────

    def save(self, path: str):
        """Save actor and critic state dicts."""
        torch.save({
            'actor'  : self.actor.state_dict(),
            'critic' : self.critic.state_dict(),
        }, path)
        print(f"  RL model saved -> {path}")

    def load(self, path: str):
        """Load actor and critic state dicts."""
        if not os.path.exists(path):
            print(f"  [WARN] RL model not found at {path}")
            return False
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        print(f"  RL model loaded <- {path}")
        return True

    # ── inference: run full episode deterministically ─────────

    def run_episode(self, env, deterministic: bool = True) -> dict:
        """
        Run one full episode and return the final info dict with
        total energy, speed log, etc.
        """
        obs  = env.reset()
        done = False
        total_reward = 0.0

        while not done:
            action, _ = self.select_action(obs, deterministic=deterministic)
            obs, reward, done, info = env.step(action[0])
            total_reward += reward

        info['total_reward'] = total_reward
        return info
