# Hierarchical UAV Network Simulation with PPO Reinforcement Learning

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-RL-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview
This project simulates a hierarchical UAV (Unmanned Aerial Vehicle) network 
for IoT data collection. Drone2 uses PPO (Proximal Policy Optimisation) 
reinforcement learning to dynamically adjust its speed for energy-efficient 
path planning, replacing traditional ACO + GA pipelines.

## System Architecture
900 IoT Ground Nodes  (5 regions × 180 nodes)
↓  uplink
10 × Drone1  (2 per region, 100m altitude)
↓  relay
5 × Drone2  (1 per region, 200m altitude)
↓  backhaul
Data Center  (500m, 500m)

## How It Works
1. **World Generation** — 5 regions tile a 1km × 1km area with 180 IoT nodes each
2. **Drone1 Placement** — Optimal hover positions using iterative centroid update (Mozaffari 2017)
3. **ACO** — Ant Colony Optimisation finds the best Drone2 visit sequence
4. **GA** — Genetic Algorithm plans baseline speed for each flight leg
5. **PPO RL** — Agent dynamically adjusts Drone2 speed to minimise energy consumption
6. **Dashboard** — 3D interactive HTML visualization of the full simulation

## Features
- ACO (Ant Colony Optimisation) for Drone2 visit sequence planning
- GA (Genetic Algorithm) for baseline speed planning
- PPO RL agent for dynamic energy-efficient speed control
- Unified RL agent for joint sequence + speed planning
- Rotary-wing UAV propulsion energy model (Zeng 2019)
- 3D interactive dashboard visualization
- Ground-to-air channel model (Mozaffari 2017)

## File Structure
| File | Description |
|------|-------------|
| `config.py` | All simulation hyperparameters |
| `environment.py` | World generation, IoT nodes, Drone1 placement |
| `drone2_energy.py` | Rotary-wing UAV propulsion energy model |
| `simulator.py` | Full simulation pipeline (ACO + GA + RL) |
| `rl_agent.py` | PPO Actor-Critic agent for speed control |
| `rl_environment.py` | RL environment on top of ACO + GA |
| `rl_trainer.py` | PPO training loop |
| `rl_agent_sequence.py` | Unified sequence + speed PPO agent |
| `rl_env_sequence.py` | Unified RL environment |
| `rl_trainer_sequence.py` | Sequence planning training loop |
| `rl_inference_sequence.py` | Inference helper for trained agent |
| `generate_3d_dashboard.py` | 3D dashboard generator |
| `test_rl_dashboard.py` | Dashboard test script |

## System Parameters
| Parameter | Value |
|-----------|-------|
| Area | 1 km × 1 km |
| Regions | 5 strips of 200m |
| IoT Nodes | 900 total |
| Drone1 Altitude | 100m |
| Drone2 Altitude | 200m |
| Carrier Frequency | 2 GHz |
| Drone2 Speed Range | 5 – 50 m/s |
| RL Algorithm | PPO (Proximal Policy Optimisation) |
| Training Episodes | 500 |

## Requirements
```bash
pip install numpy torch matplotlib scipy
```

## Usage
```bash
# Train RL agent (speed control)
python rl_trainer.py

# Train unified RL agent (sequence + speed)
python rl_trainer_sequence.py

# Run full simulation
python simulator.py

# Generate 3D dashboard
python generate_3d_dashboard.py

# Test dashboard
python test_rl_dashboard.py
```

## References
- Zeng, Y. et al. (2019) — Rotary-wing UAV energy model
- Mozaffari, M. et al. (2017) — UAV deployment and channel model
- Schulman, J. et al. (2017) — PPO algorithm

## Author
**Uday Kiran** — Indian Institute of Information Technology, Sri City (IIITS)

## License
MIT License — All original work
