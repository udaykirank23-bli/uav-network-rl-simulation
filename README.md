# Hierarchical UAV Network Simulation with PPO RL

## Overview
A simulation of a hierarchical UAV network where Drone2 uses PPO reinforcement learning for energy-efficient path planning over IoT ground nodes.

## Features
- ACO for Drone2 visit sequence
- GA for baseline speed planning
- PPO RL agent for dynamic speed adjustment
- 3D interactive dashboard visualization

## Requirements
```bash
pip install numpy torch matplotlib scipy
```

## Usage
```bash
# Train RL agent
python rl_trainer.py

# Run full simulation
python simulator.py

# Generate 3D dashboard
python generate_3d_dashboard.py
```

## Institution
Indian Institute of Information Technology, Sri City (IIITS)

## License
MIT License
