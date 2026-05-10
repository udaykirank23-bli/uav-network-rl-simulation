"""
simulator.py
Runs the full Phase-1 simulation for all regions.

For each region:
  1. Deploy Drone1s optimally over IoT nodes
  2. Compute IoT uplink power
  3. Run ACO to find Drone2 visit sequence
  4. Run GA to plan Drone2 speed on each leg
  5. Run RL (PPO) to dynamically adjust Drone2 speed (if model available)
  6. Aggregate energy metrics and compare GA vs RL
"""

import os
import numpy as np
from environment import World
from aco import ACO_TSP
from ga import GA_SpeedPlanner
from drone2_energy import leg_energy, collect_energy, optimal_mr_speed, flight_power
from config import (COLLECT_RADIUS, P_ISAC, H_DRONE1, H_DRONE2,
                    D1_HOVER_POWER, D1_SLOT_DUR, D1_COLLECT_SLOTS,
                    NUM_REGIONS, DC_POS, SEED)

# ── RL imports (lazy — only used if RL mode is enabled) ──────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RL_MODEL_PATH = os.path.join(SCRIPT_DIR, "rl_model.pth")


def _load_rl_agent():
    """Load the trained RL agent (returns None if model not found)."""
    try:
        from rl_agent import PPOAgent
        from rl_environment import Drone2RLEnv
        agent = PPOAgent(obs_dim=Drone2RLEnv.OBS_DIM,
                         act_dim=Drone2RLEnv.ACT_DIM)
        if agent.load(RL_MODEL_PATH):
            return agent
    except Exception as e:
        print(f"  [WARN] Could not load RL agent: {e}")
    return None


def _run_rl_inference(agent, wp_xy_ordered, dc_pos, ga_speed_plans, region_idx):
    """
    Run the trained RL agent on one region's Drone2 route.

    Returns dict with:
      'rl_energy_J'      : total energy consumed by RL policy
      'rl_speed_log'     : list of speeds at each step
      'rl_position_log'  : list of (x,y) positions
      'rl_leg_results'   : per-leg summaries for comparison
      'mission_success'  : bool
    """
    from rl_environment import Drone2RLEnv

    env = Drone2RLEnv(
        waypoints=wp_xy_ordered,
        dc_pos=dc_pos,
        ga_speed_plans=ga_speed_plans,
        seed=SEED + region_idx,
    )
    info = agent.run_episode(env, deterministic=True)

    # Build per-leg results from the RL run
    rl_leg_results = []
    speed_log   = info.get('speed_log', [])
    energy_log  = info.get('energy_log', [])

    # Map steps to legs using the environment's path
    path = env.path
    n_legs = env.n_legs
    steps_per_leg = max(1, len(speed_log) // n_legs) if n_legs > 0 else 1

    for leg_i in range(n_legs):
        s_start = leg_i * steps_per_leg
        s_end   = min((leg_i + 1) * steps_per_leg, len(speed_log))

        leg_speeds  = speed_log[s_start:s_end] if s_end > s_start else [0]
        leg_energy  = sum(energy_log[s_start:s_end]) if s_end > s_start else 0

        rl_leg_results.append({
            'from'      : path[leg_i].tolist(),
            'to'        : path[leg_i + 1].tolist(),
            'dist_m'    : float(env.leg_dists[leg_i]),
            'energy_J'  : float(leg_energy),
            'avg_speed' : float(np.mean(leg_speeds)) if leg_speeds else 0,
            'collect'   : (0 < leg_i < n_legs - 1),
        })

    return {
        'rl_energy_J'     : info.get('energy_used_total', 0),
        'rl_speed_log'    : speed_log,
        'rl_position_log' : info.get('position_log', []),
        'rl_leg_results'  : rl_leg_results,
        'mission_success' : info.get('mission_success', False),
        'total_reward'    : info.get('total_reward', 0),
    }


def run_simulation(use_rl: bool = True):
    world   = World()
    v_mr    = optimal_mr_speed()
    results = []

    # ── Load RL agent if requested ────────────────────────────
    rl_agent = None
    if use_rl:
        rl_agent = _load_rl_agent()
        if rl_agent is None:
            print("  [INFO] No trained RL model found. Running GA-only mode.")
            print("         Train first with: python rl_trainer.py")

    print(f"\n{'='*65}")
    print(f"  Hierarchical UAV Simulation  —  Phase 1 (ACO + GA"
          f"{' + RL' if rl_agent else ''})")
    print(f"{'='*65}")
    print(f"  Max-range speed (Drone2): {v_mr:.2f} m/s")

    for r_idx, region in enumerate(world.regions):
        print(f"\n── Region {r_idx+1} ──────────────────────────────────────────")

        # ── Drone1 stats ──────────────────────────────────────
        stats   = world.region_stats(r_idx)
        d1_pos  = region['drone1_pos']   # (2, 3)

        # Drone1 total energy (hovering + collecting)
        d1_energy_per = D1_HOVER_POWER * D1_SLOT_DUR * D1_COLLECT_SLOTS
        d1_total_e    = d1_energy_per * len(d1_pos)

        print(f"  Nodes served : {stats['nodes_served']}/{stats['total_nodes']}  "
              f"(reliability {stats['reliability']*100:.1f}%)")
        print(f"  Total IoT Tx : {stats['total_tx_power_W']*1e3:.2f} mW")
        print(f"  Drone1 energy: {d1_total_e/1e3:.2f} kJ "
              f"(2 drones × {d1_energy_per/1e3:.2f} kJ)")

        # ── ACO: Drone2 visit sequence ─────────────────────────
        wp_xy  = d1_pos[:, :2]          # only x,y for 2-D ACO
        aco    = ACO_TSP(waypoints=wp_xy,
                         start_pos=world.dc_pos,
                         end_pos=world.dc_pos,
                         speed=v_mr)
        aco_res = aco.optimise()
        seq     = aco_res['sequence']   # e.g. [0, 1] or [1, 0]

        print(f"  ACO sequence : DC -> "
              + " -> ".join([f"D1-{s+1}" for s in seq])
              + " -> DC")
        print(f"  ACO leg energy (transit only): {aco_res['energy_J']:.1f} J")

        # ── GA: speed planning on each inter-node leg ─────────
        # Build full ordered path: DC → wp[seq[0]] → wp[seq[1]] → DC
        path_points = [world.dc_pos] + [wp_xy[s] for s in seq] + [world.dc_pos]
        ga_energy_total = 0.0
        ga_histories    = []
        leg_results     = []
        ga_speed_plans  = []

        for leg_i in range(len(path_points) - 1):
            p_a = np.array(path_points[leg_i])
            p_b = np.array(path_points[leg_i + 1])
            dist = np.linalg.norm(p_b - p_a)

            # is this leg a "collection" leg? (arriving at a Drone1 zone)
            is_collect = (leg_i > 0 and leg_i < len(path_points) - 1)

            ga  = GA_SpeedPlanner(leg_length=dist, collect=is_collect)
            res = ga.optimise()
            ga_energy_total += res['energy_J']
            ga_histories.append(res['history'])
            ga_speed_plans.append(res['speeds'])
            leg_results.append({
                'from'        : p_a,
                'to'          : p_b,
                'dist_m'      : dist,
                'energy_J'    : res['energy_J'],
                'avg_speed'   : float(res['speeds'].mean()),
                'collect'     : is_collect,
            })

        print(f"  GA total energy (Drone2): {ga_energy_total:.1f} J")

        # ── RL: dynamic speed adjustment ──────────────────────
        rl_data = None
        if rl_agent is not None:
            wp_ordered = wp_xy[seq]
            rl_data = _run_rl_inference(
                rl_agent, wp_ordered, world.dc_pos,
                ga_speed_plans, r_idx
            )
            rl_e = rl_data['rl_energy_J']
            improvement = (ga_energy_total - rl_e) / (ga_energy_total + 1e-9) * 100
            status = "OK" if rl_data['mission_success'] else "FAIL"
            print(f"  RL total energy (Drone2): {rl_e:.1f} J  "
                  f"({improvement:+.1f}% vs GA)  [{status}]")

        total_region_e = d1_total_e + ga_energy_total
        print(f"  * Region total energy   : {total_region_e/1e3:.3f} kJ")

        result_entry = {
            'region'        : r_idx,
            'stats'         : stats,
            'd1_energy_J'   : d1_total_e,
            'd2_energy_J'   : ga_energy_total,
            'total_energy_J': total_region_e,
            'aco_result'    : aco_res,
            'leg_results'   : leg_results,
            'ga_histories'  : ga_histories,
            'ga_speed_plans': ga_speed_plans,
            'd1_pos'        : d1_pos,
            'nodes'         : region['nodes'],
            'tx_powers'     : region['tx_powers'],
            'association'   : region['association'],
            'region_bounds' : region['bounds'],
        }

        # Attach RL results if available
        if rl_data is not None:
            result_entry['rl_d2_energy_J']  = rl_data['rl_energy_J']
            result_entry['rl_leg_results']  = rl_data['rl_leg_results']
            result_entry['rl_speed_log']    = rl_data['rl_speed_log']
            result_entry['rl_position_log'] = rl_data['rl_position_log']
            result_entry['rl_mission_ok']   = rl_data['mission_success']
            result_entry['rl_reward']       = rl_data['total_reward']

        results.append(result_entry)

    # ── System summary ────────────────────────────────────────
    sys_total = sum(r['total_energy_J'] for r in results)
    sys_d1    = sum(r['d1_energy_J']    for r in results)
    sys_d2    = sum(r['d2_energy_J']    for r in results)
    served    = sum(r['stats']['nodes_served'] for r in results)

    print(f"\n{'='*65}")
    print(f"  SYSTEM SUMMARY")
    print(f"{'='*65}")
    print(f"  Total nodes served  : {served} / 900")
    print(f"  Drone1 total energy : {sys_d1/1e3:.2f} kJ")
    print(f"  Drone2 total energy (GA) : {sys_d2/1e3:.2f} kJ")

    if any('rl_d2_energy_J' in r for r in results):
        sys_rl = sum(r.get('rl_d2_energy_J', r['d2_energy_J']) for r in results)
        improvement = (sys_d2 - sys_rl) / (sys_d2 + 1e-9) * 100
        print(f"  Drone2 total energy (RL) : {sys_rl/1e3:.2f} kJ  "
              f"({improvement:+.1f}% vs GA)")

    print(f"  System total energy : {sys_total/1e3:.2f} kJ")
    print(f"  Avg reliability     : "
          f"{np.mean([r['stats']['reliability'] for r in results])*100:.1f}%")
    print(f"{'='*65}\n")

    return results, world


if __name__ == "__main__":
    results, world = run_simulation()
