"""
rl_agent_sequence.py
New PPO agent for unified Drone2 sequence + speed planning.

Architecture:
  Shared backbone: obs → hidden layer
  Actor head 1:    hidden → sequence_logits (N dimensions)
  Actor head 2:    hidden → speed_logits (N-1 dimensions)
  Critic head:     hidden → state_value (scalar)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal

from config import (
    RL_GAMMA, RL_LAMBDA, RL_CLIP_EPS, RL_LR_ACTOR,
    RL_LR_CRITIC, RL_BATCH_SIZE, RL_EPOCHS, RL_HIDDEN_DIM, SEED,
)

np.random.seed(SEED)
torch.manual_seed(SEED)


class SequencePlanningActor(nn.Module):
    """
    Actor network for sequence + speed planning.
    
    Takes observation and outputs:
      - sequence_logits: (N,) for visiting order
      - speed_logits: (N-1,) for per-leg speeds (mapped to [0,1] then [V_MIN, V_MAX])
    """

    def __init__(self, obs_dim: int, seq_dim: int, speed_dim: int,
                 hidden: int = RL_HIDDEN_DIM):
        super().__init__()
        
        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        
        # Sequence head: output logits for N waypoints
        self.seq_head = nn.Linear(hidden, seq_dim)
        
        # Speed head: output normalized speeds for each leg
        self.speed_head = nn.Linear(hidden, speed_dim)
        
    def forward(self, obs):
        h = self.backbone(obs)
        seq_logits = self.seq_head(h)              # (N,)
        speed_logits = torch.sigmoid(self.speed_head(h))  # (N-1,) ∈ [0,1]
        return seq_logits, speed_logits


class SequencePlanningCritic(nn.Module):
    """Critic network for state value estimation."""
    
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
        return self.net(obs)


class SequencePlanningPPOAgent:
    """
    PPO agent for Drone2 sequence + speed planning.
    
    Attributes
    ----------
    obs_dim : int
        Observation space dimension (waypoints + energy + dc_pos)
    seq_dim : int
        Number of waypoints (sequence action dimension)
    speed_dim : int
        Number of legs = seq_dim - 1
    """

    def __init__(self, obs_dim: int, seq_dim: int, speed_dim: int):
        self.obs_dim = obs_dim
        self.seq_dim = seq_dim
        self.speed_dim = speed_dim
        
        self.actor = SequencePlanningActor(obs_dim, seq_dim, speed_dim)
        self.critic = SequencePlanningCritic(obs_dim)
        
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=RL_LR_ACTOR)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=RL_LR_CRITIC)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.actor.to(self.device)
        self.critic.to(self.device)

    def get_action(self, obs: np.ndarray) -> tuple:
        """
        Sample action (sequence + speeds) from policy.
        
        Returns
        -------
        seq_logits : np.ndarray (N,)
        speed_logits : np.ndarray (N-1,)
        log_prob : torch.Tensor (scalar)
        value : torch.Tensor (scalar)
        """
        obs_t = torch.FloatTensor(obs).to(self.device)
        
        with torch.no_grad():
            seq_logits, speed_logits = self.actor(obs_t)
            value = self.critic(obs_t)
        
        # Log probability of sequence (categorical over permutations, simplified)
        seq_dist = Categorical(logits=seq_logits)
        seq_action = seq_dist.sample()
        seq_log_prob = seq_dist.log_prob(seq_action)
        
        # Log probability of speeds
        speed_mean = speed_logits
        speed_std = torch.ones_like(speed_mean) * 0.1  # Fixed std for now
        speed_dist = Normal(speed_mean, speed_std)
        speed_action = speed_dist.sample()
        speed_log_prob = speed_dist.log_prob(speed_action).sum()
        
        total_log_prob = seq_log_prob + speed_log_prob
        
        return (seq_logits.cpu().numpy(), speed_logits.cpu().numpy(),
                total_log_prob, value)

    def get_value(self, obs: np.ndarray) -> torch.Tensor:
        """Estimate state value."""
        obs_t = torch.FloatTensor(obs).to(self.device)
        with torch.no_grad():
            value = self.critic(obs_t)
        return value

    def update(self, trajectories: list):
        """
        PPO update step.
        
        Parameters
        ----------
        trajectories : list of dicts
            Each dict: {'obs': np.array, 'action': tuple, 'reward': float, 'done': bool, 'value': tensor}
        """
        # Compute returns and advantages
        returns = []
        advantages = []
        running_return = 0.0
        
        for traj in reversed(trajectories):
            running_return = traj['reward'] + RL_GAMMA * running_return
            returns.insert(0, running_return)
            advantages.insert(0, running_return - traj['value'].item())
        
        returns = np.array(returns)
        advantages = np.array(advantages)
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Mini-batch updates
        n_traj = len(trajectories)
        for epoch in range(RL_EPOCHS):
            indices = np.random.permutation(n_traj)
            for start_idx in range(0, n_traj, RL_BATCH_SIZE):
                batch_indices = indices[start_idx:start_idx + RL_BATCH_SIZE]
                
                batch_obs = np.array([trajectories[i]['obs'] for i in batch_indices])
                batch_actions = [trajectories[i]['action'] for i in batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_old_log_probs = np.array([trajectories[i]['log_prob'].item()
                                                for i in batch_indices])
                
                self._update_batch(batch_obs, batch_actions, batch_returns,
                                   batch_advantages, batch_old_log_probs)

    def _update_batch(self, obs_batch, actions_batch, returns_batch,
                      advantages_batch, old_log_probs_batch):
        """Single mini-batch update."""
        obs_t = torch.FloatTensor(obs_batch).to(self.device)
        returns_t = torch.FloatTensor(returns_batch).to(self.device)
        advantages_t = torch.FloatTensor(advantages_batch).to(self.device)
        old_log_probs_t = torch.FloatTensor(old_log_probs_batch).to(self.device)
        
        # Actor update
        seq_logits, speed_logits = self.actor(obs_t)
        
        # Recompute log probs for batch (simplified)
        seq_dists = Categorical(logits=seq_logits)
        speed_dists = Normal(speed_logits, torch.ones_like(speed_logits) * 0.1)
        
        # Approximate log prob (should match how get_action computes it)
        new_log_probs = seq_dists.logits.mean(dim=-1, keepdim=True) + \
                       speed_dists.log_prob(speed_logits).sum(dim=-1, keepdim=True)
        new_log_probs = new_log_probs.squeeze(-1)
        
        ratio = torch.exp(new_log_probs - old_log_probs_t)
        surr1 = ratio * advantages_t
        surr2 = torch.clamp(ratio, 1 - RL_CLIP_EPS, 1 + RL_CLIP_EPS) * advantages_t
        actor_loss = -torch.min(surr1, surr2).mean()
        
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        
        # Critic update
        values = self.critic(obs_t).squeeze(-1)
        critic_loss = ((values - returns_t) ** 2).mean()
        
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

    def save(self, path: str):
        """Save actor and critic weights."""
        torch.save({
            'actor_state': self.actor.state_dict(),
            'critic_state': self.critic.state_dict(),
        }, path)
        print(f"  [INFO] Agent saved to {path}")

    def load(self, path: str) -> bool:
        """Load actor and critic weights."""
        if not os.path.exists(path):
            return False
        checkpoint = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor_state'])
        self.critic.load_state_dict(checkpoint['critic_state'])
        print(f"  [INFO] Agent loaded from {path}")
        return True
