"""
=============================================================
Hierarchical UAV Network Simulation - Phase 1 (ACO + GA)
=============================================================
Architecture:
  - 5 Regions, each with ~180 IoT ground nodes
  - 2 x Drone1 per region  => collect data from IoT nodes
  - 1 x Drone2 per region  => collect from Drone1s, relay to DC
  - Drone2 trajectory: ACO (visit sequence) + GA (speed plan)
=============================================================
"""

import numpy as np

# ── Simulation area ──────────────────────────────────────────
AREA_SIZE       = 1000          # metres  (1 km × 1 km total)
NUM_REGIONS     = 5
NODES_PER_REGION= 180           # IoT nodes  (~900 total)             
DRONE1_PER_REG  = 2
NUM_DRONE1      = NUM_REGIONS * DRONE1_PER_REG   # 10
NUM_DRONE2      = NUM_REGIONS                     # 5 (one per region)

# ── Altitudes ─────────────────────────────────────────────────
H_DRONE1        = 100.0         # metres  (Drone1 hovers above IoT nodes)
H_DRONE2        = 200.0         # metres  (Drone2 flies above Drone1s)

# ── Channel / path-loss (ground-to-air, Mozaffari 2017) ──────
FC              = 2e9           # carrier frequency  2 GHz
C_LIGHT         = 3e8
ALPHA           = 2.0           # path-loss exponent
ETA1            = 1.0           # excessive loss LoS  (dB scale not applied here)
ETA2            = 10.0          # excessive loss NLoS
PSI             = 11.95         # urban environment constants
BETA_ENV        = 0.14
SIGMA2_DBM      = -130          # noise power dBm
SIGMA2          = 10**((SIGMA2_DBM - 30) / 10)   # watts
GAMMA_DB        = 5             # SINR threshold dB
GAMMA           = 10**(GAMMA_DB / 10)
P_MAX           = 0.2           # IoT max Tx power  (W)

# ── Drone1 energy / hovering ──────────────────────────────────
D1_HOVER_POWER  = 100.0         # W  (rotary-wing hover)
D1_SLOT_DUR     = 2.0           # seconds per time-slot
D1_COLLECT_SLOTS= 30            # slots Drone1 spends collecting in a position

# ── Drone2 flight model (Zhou et al. 2025 / Zeng 2019) ───────
P0              = 3.4           # blade profile power (W)
P1              = 118.0         # induced power hover (W)
U_TIP           = 60.0          # rotor tip speed (m/s)
V0              = 5.4           # mean rotor induced speed hover (m/s)
C0              = 0.5 * 0.016 * 1.225 * 0.503 / 2   # fuselage drag term
V_MIN           = 5.0           # m/s
V_MAX           = 50.0          # m/s
P_ISAC          = 5.0           # W  communication/sensing power when collecting
COLLECT_RADIUS  = 50.0          # m  Drone2 "detection area" radius around Drone1

# ── ACO hyperparameters ───────────────────────────────────────
ACO_ANTS        = 40
ACO_ITERS       = 120
ACO_ALPHA       = 1.2           # pheromone weight
ACO_BETA        = 2.5           # heuristic weight
ACO_RHO         = 0.15          # evaporation rate
ACO_Q           = 1.0           # pheromone deposit constant

# ── GA hyperparameters (speed planning) ──────────────────────
GA_POP          = 80
GA_GENS         = 150
GA_CR           = 0.8           # crossover rate
GA_MR           = 0.15          # mutation rate
GA_TIME_SLOTS   = 20            # speed slots per inter-Drone1 leg

# ── Data-center ───────────────────────────────────────────────
DC_POS          = np.array([500.0, 500.0])   # centre of area

# ── Random seed ───────────────────────────────────────────────
SEED            = 42

# ── RL hyperparameters (PPO for Drone2 dynamic control) ──────
RL_EPISODES       = 500           # training episodes
RL_STEPS_PER_EP   = 200           # max decision steps per episode
RL_GAMMA          = 0.99          # discount factor
RL_LAMBDA         = 0.95          # GAE lambda
RL_CLIP_EPS       = 0.2           # PPO clipping epsilon
RL_LR_ACTOR       = 3e-4          # actor learning rate
RL_LR_CRITIC      = 1e-3          # critic learning rate
RL_BATCH_SIZE     = 64            # mini-batch size for PPO updates
RL_EPOCHS         = 10            # SGD epochs per PPO update
RL_HIDDEN_DIM     = 64            # hidden layer size (Actor & Critic)
RL_ENERGY_BUDGET  = 50000.0       # Joules — Drone2 battery capacity
RL_DATA_CAPACITY  = 100.0         # data-units — Drone2 max storage

# ── RL reward weights ─────────────────────────────────────────
RL_W_ENERGY       = 0.5           # α — energy-consumption penalty weight
RL_W_PROGRESS     = 1.0           # β — progress reward weight
RL_W_COLLECT      = 2.0           # γ — data-collection bonus
RL_W_STABILITY    = 0.1           # δ — GA-deviation penalty weight
RL_BONUS_COMPLETE = 50.0          # λ — mission-complete bonus
RL_PENALTY_FAIL   = 30.0          # μ — energy-exhaustion penalty
