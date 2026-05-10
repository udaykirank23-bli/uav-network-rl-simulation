"""
environment.py
Generates the simulation world:
  - 5 non-overlapping regions tiling the 1 km² area
  - IoT nodes uniformly distributed per region
  - Drone1 optimal 3-D hover positions (adapted from Mozaffari 2017)
  - Drone2 start/end at DC
"""

import numpy as np
from config import *


# ─────────────────────────────────────────────────────────────
# 1.  Utility: ground-to-air channel (Mozaffari 2017)
# ─────────────────────────────────────────────────────────────

def los_probability(h, d_horiz):
    """Prob of LoS given UAV altitude h and horizontal distance d_horiz."""
    d3d = np.sqrt(d_horiz**2 + h**2)
    if d3d < 1e-6:
        return 1.0
    theta = np.degrees(np.arcsin(h / d3d))
    return 1.0 / (1.0 + PSI * np.exp(-BETA_ENV * (theta - PSI)))


def avg_path_loss(h, d_horiz):
    """Average path loss (linear) between a ground node and a UAV."""
    d3d = np.sqrt(d_horiz**2 + h**2) + 1e-6
    Ko  = (4 * np.pi * FC / C_LIGHT)
    p_los = los_probability(h, d_horiz)
    L = (p_los * ETA1 + (1 - p_los) * ETA2) * (Ko * d3d) ** ALPHA
    return L


def channel_gain(h, d_horiz):
    return 1.0 / avg_path_loss(h, d_horiz)


# ─────────────────────────────────────────────────────────────
# 2.  Drone-1 placement inside a region (simple k-means style)
# ─────────────────────────────────────────────────────────────

def deploy_drone1(node_xy, n_drones=2, altitude=H_DRONE1, iters=60):
    """
    Place `n_drones` Drone1s optimally over node_xy (Nx2) using
    iterative centroid update (mirrors Mozaffari subproblem II).
    Returns (n_drones, 3) array of 3-D positions.
    """
    rng = np.random.default_rng(SEED)
    centres = node_xy[rng.choice(len(node_xy), n_drones, replace=False)]

    for _ in range(iters):
        # assignment
        dists = np.linalg.norm(node_xy[:, None, :] - centres[None, :, :], axis=2)
        assign = np.argmin(dists, axis=1)
        # update
        new_c = np.array([node_xy[assign == j].mean(axis=0)
                          if (assign == j).any() else centres[j]
                          for j in range(n_drones)])
        if np.allclose(new_c, centres, atol=0.5):
            break
        centres = new_c

    positions = np.column_stack([centres, np.full(n_drones, altitude)])
    return positions


# ─────────────────────────────────────────────────────────────
# 3.  Uplink power control (interference-free, Mozaffari §III-A-2)
# ─────────────────────────────────────────────────────────────

def compute_uplink_power(node_xy, drone1_pos):
    """
    Minimum uplink Tx power for each node to reach its nearest Drone1
    (interference-free scenario: each node on a unique channel).
    Returns power vector (W) and association vector.
    """
    n_nodes  = len(node_xy)
    n_drones = len(drone1_pos)
    powers   = np.zeros(n_nodes)
    assoc    = np.zeros(n_nodes, dtype=int)

    for i, (nx, ny) in enumerate(node_xy):
        best_p   = np.inf
        best_d   = 0
        for j, (dx, dy, dh) in enumerate(drone1_pos):
            d_h = np.sqrt((nx - dx)**2 + (ny - dy)**2)
            L   = avg_path_loss(dh, d_h)
            p   = GAMMA * SIGMA2 * L
            if p < best_p:
                best_p = p
                best_d = j
        powers[i] = min(best_p, P_MAX)
        assoc[i]  = best_d

    return powers, assoc


# ─────────────────────────────────────────────────────────────
# 4.  Build the full world
# ─────────────────────────────────────────────────────────────

class World:
    """
    Holds all simulation entities.

    Attributes
    ----------
    regions      : list of dicts, each with keys:
                   'nodes'       (Nx2 float)
                   'drone1_pos'  (2x3 float)
                   'tx_powers'   (N float)
                   'association' (N int)
                   'bounds'      (x0,y0,x1,y1)
    drone2_start : np.ndarray (2,)  = DC position
    dc_pos       : np.ndarray (2,)
    """

    def __init__(self):
        rng = np.random.default_rng(SEED)

        # tile 1000×1000 into 5 regions (1 row of 5 equal strips)
        # Layout:  [0..199] | [200..399] | [400..599] | [600..799] | [800..999]
        strip_w = AREA_SIZE / NUM_REGIONS   # 200 m each

        self.regions  = []
        self.dc_pos   = DC_POS.copy()

        all_drone1_pos = []

        for r in range(NUM_REGIONS):
            x0, x1 = r * strip_w, (r + 1) * strip_w
            y0, y1 = 0.0, float(AREA_SIZE)

            # IoT nodes
            nx = rng.uniform(x0 + 5, x1 - 5, NODES_PER_REGION)
            ny = rng.uniform(y0 + 5, y1 - 5, NODES_PER_REGION)
            node_xy = np.column_stack([nx, ny])

            # Drone1 placement
            d1_pos = deploy_drone1(node_xy, n_drones=DRONE1_PER_REG)

            # Power control
            powers, assoc = compute_uplink_power(node_xy, d1_pos)

            self.regions.append({
                'id'         : r,
                'bounds'     : (x0, y0, x1, y1),
                'nodes'      : node_xy,
                'drone1_pos' : d1_pos,
                'tx_powers'  : powers,
                'association': assoc,
            })
            all_drone1_pos.extend(d1_pos.tolist())

        self.all_drone1_pos = np.array(all_drone1_pos)   # (10, 3)
        self.drone2_start   = self.dc_pos.copy()

    # ── quick statistics ──────────────────────────────────────

    def region_stats(self, r_idx):
        reg = self.regions[r_idx]
        total_p = reg['tx_powers'].sum()
        served  = (reg['tx_powers'] < P_MAX).sum()
        return {
            'total_tx_power_W' : total_p,
            'nodes_served'     : int(served),
            'total_nodes'      : NODES_PER_REGION,
            'reliability'      : served / NODES_PER_REGION,
        }
