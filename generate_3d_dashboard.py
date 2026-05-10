import sys, os, json, math
sys.path.insert(0, os.path.dirname(__file__))

from environment import World
from config import (AREA_SIZE, NUM_REGIONS, NODES_PER_REGION, DC_POS,
                    H_DRONE1, H_DRONE2, RL_ENERGY_BUDGET,
                    D1_COLLECT_SLOTS, D1_SLOT_DUR, V_MIN, V_MAX)

# ────────────────────────────────────────────────────────────────
# 1.  Run RL-based simulation & serialise
# ────────────────────────────────────────────────────────────────

def _heuristic_fallback(wp_xy, dc_pos, energy_budget):
    """
    Nearest-neighbour heuristic when no trained RL model is available.
    Produces a plausible sequence and speed plan so the dashboard works.
    """
    import numpy as np
    from drone2_energy import leg_energy, optimal_mr_speed

    n = len(wp_xy)
    visited = [False] * n
    sequence = []
    current = dc_pos[:2]

    for _ in range(n):
        best_d, best_j = float('inf'), 0
        for j in range(n):
            if visited[j]:
                continue
            d = np.linalg.norm(wp_xy[j] - current)
            if d < best_d:
                best_d, best_j = d, j
        visited[best_j] = True
        sequence.append(best_j)
        current = wp_xy[best_j]

    v_mr = optimal_mr_speed()
    speeds = np.full(n + 1, v_mr)            # N+1 legs (DC→w0…wN→DC)

    # Compute total energy along the planned route
    route = [dc_pos[:2]] + [wp_xy[i] for i in sequence] + [dc_pos[:2]]
    total_energy = sum(
        leg_energy(np.asarray(route[i]), np.asarray(route[i+1]), float(speeds[i]))
        for i in range(len(route) - 1)
    )

    return {
        'sequence': np.array(sequence),
        'speeds':   speeds,
        'energy_J': total_energy,
        'success':  total_energy <= energy_budget,
    }


def build_sim_json():
    """Generate the JSON payload consumed by the 3-D dashboard."""
    print("[RL-based Dashboard] Generating world …")
    world = World()

    # Try loading the trained RL agent
    rl_available = False
    try:
        from rl_inference_sequence import run_rl_sequence_inference
        rl_available = True
    except ImportError:
        pass

    regions = []
    for region_idx in range(NUM_REGIONS):
        region = world.regions[region_idx]
        d1_pos = region['drone1_pos']
        nodes  = region['nodes']
        stats  = world.region_stats(region_idx)

        # Waypoints for sequence planning (Drone1 x-y positions)
        import numpy as np
        wp_xy = d1_pos[:, :2]

        # ── RL inference (or fallback) ────────────────────────
        rl_result = None
        if rl_available:
            print(f"  Running RL inference for region {region_idx + 1}/{NUM_REGIONS} …")
            rl_result = run_rl_sequence_inference(
                waypoints=wp_xy,
                dc_pos=DC_POS,
                energy_budget=RL_ENERGY_BUDGET,
            )

        if rl_result is None:
            print(f"  [FALLBACK] Using nearest-neighbour heuristic for region {region_idx + 1}")
            rl_result = _heuristic_fallback(wp_xy, DC_POS, RL_ENERGY_BUDGET)

        # ── Format JSON fields ────────────────────────────────
        nodes_list = [[round(float(x), 2), round(float(y), 2)]
                      for x, y in nodes]
        d1_pos_3d  = [[round(float(x), 2), round(float(y), 2), round(H_DRONE1, 2)]
                      for x, y in wp_xy]

        rl_sequence = [int(x) for x in rl_result['sequence'].tolist()]
        rl_speeds   = [round(float(x), 2) for x in rl_result['speeds'].tolist()]

        # Drone1 hovering energy
        from config import D1_HOVER_POWER
        d1_hover_time = NUM_REGIONS * 2 * D1_COLLECT_SLOTS * D1_SLOT_DUR
        d1_energy_j = D1_HOVER_POWER * d1_hover_time

        reliability  = round(float(stats['reliability']), 4)
        nodes_served = int(stats['nodes_served'])
        rl_energy_kj = round(float(rl_result['energy_J']) / 1e3, 2)

        regions.append({
            'region':        int(region_idx + 1),
            'bounds':        [float(x) for x in region.get('bounds', (0, 0, 200, 200))],
            'nodes':         nodes_list,
            'drone1_pos':    d1_pos_3d,
            'rl_sequence':   rl_sequence,
            'rl_speeds':     rl_speeds,
            'rl_energy_kJ':  rl_energy_kj,
            'd2_energy_kJ':  rl_energy_kj,       # alias used by the UI
            'd1_energy_kJ':  round(float(d1_energy_j) / 1e3, 2),
            'rl_success':    bool(rl_result['success']),
            'reliability':   reliability,
            'nodes_served':  int(nodes_served),
        })

    print("\n[OK] RL simulation data prepared.\n")
    return json.dumps({
        'regions':  regions,
        'dc':       [float(DC_POS[0]), float(DC_POS[1])],
        'rl_model': rl_available,
    })


# ────────────────────────────────────────────────────────────────
# 2.  HTML template
# ────────────────────────────────────────────────────────────────

def html_template(sim_json: str) -> str:
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Hierarchical UAV Network – RL-Driven 3D Dashboard</title>
<meta name="description" content="Interactive 3D visualisation of a hierarchical UAV network with RL (PPO) dynamic flight planning, IoT data collection and real-time event logs.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#060a12;--bg2:#0c1222;--bg3:#141e33;
  --glass:rgba(12,18,34,.82);--glass-border:rgba(255,255,255,.07);
  --text:#e2e8f0;--text2:#94a3b8;--text3:#64748b;
  --accent:#3b82f6;--green:#22c55e;--amber:#f59e0b;
  --red:#ef4444;--purple:#8b5cf6;--cyan:#06b6d4;
  --r1:#3b82f6;--r2:#f59e0b;--r3:#10b981;--r4:#ef4444;--r5:#8b5cf6;
  --radius:12px;--radius-sm:8px;
}
html,body{height:100%;overflow:hidden;background:var(--bg);color:var(--text);font-family:'Inter',system-ui,sans-serif;font-size:13px}
button{font-family:inherit;cursor:pointer;border:none;outline:none}

/* Layout */
#app{display:grid;grid-template-columns:1fr 370px;grid-template-rows:auto 1fr;height:100vh;gap:0}
#topbar{grid-column:1/-1;display:flex;align-items:center;padding:8px 20px;background:var(--bg2);border-bottom:1px solid var(--glass-border);gap:14px;z-index:10}
#topbar h1{font-size:14px;font-weight:700;letter-spacing:-.3px;white-space:nowrap}
#topbar h1 span{background:linear-gradient(135deg,var(--accent),var(--cyan));-webkit-background-clip:text;-webkit-text-fill-color:transparent}
.controls{display:flex;align-items:center;gap:10px;margin-left:auto;flex-wrap:wrap}
.controls label{display:flex;align-items:center;gap:4px;color:var(--text2);font-size:11px;cursor:pointer}
.controls input[type=range]{width:70px;accent-color:var(--accent);cursor:pointer}
.controls input[type=checkbox]{accent-color:var(--accent);cursor:pointer;width:13px;height:13px}
.badge{padding:2px 9px;border-radius:20px;font-size:10px;font-weight:600;letter-spacing:.3px}
.badge-live{background:rgba(34,197,94,.15);color:var(--green);border:1px solid rgba(34,197,94,.3)}
.badge-rl{background:rgba(139,92,246,.18);color:var(--purple);border:1px solid rgba(139,92,246,.35);margin-left:4px}
.btn{padding:5px 14px;border-radius:var(--radius-sm);font-size:11px;font-weight:600;transition:all .2s}
.btn-primary{background:var(--accent);color:#fff}.btn-primary:hover{background:#2563eb}

/* Canvas */
#canvas-wrap{position:relative;overflow:hidden;background:var(--bg)}
canvas{display:block;width:100%;height:100%}
#phase-badge{position:absolute;top:12px;left:12px;padding:5px 12px;border-radius:20px;background:var(--glass);backdrop-filter:blur(12px);border:1px solid var(--glass-border);font-size:11px;font-weight:500;color:var(--text);pointer-events:none}
#time-badge{position:absolute;top:12px;right:12px;padding:5px 12px;border-radius:20px;background:var(--glass);backdrop-filter:blur(12px);border:1px solid var(--glass-border);font-size:11px;font-weight:500;color:var(--cyan);font-family:'JetBrains Mono',monospace;pointer-events:none}
#rl-badge{position:absolute;top:40px;left:12px;padding:5px 12px;border-radius:20px;background:rgba(139,92,246,.12);backdrop-filter:blur(12px);border:1px solid rgba(139,92,246,.3);font-size:10px;font-weight:600;color:var(--purple);font-family:'JetBrains Mono',monospace;pointer-events:none}
#legend{position:absolute;bottom:12px;left:12px;padding:10px 14px;border-radius:var(--radius);background:var(--glass);backdrop-filter:blur(12px);border:1px solid var(--glass-border);font-size:10px;color:var(--text2);pointer-events:none;display:flex;flex-direction:column;gap:5px}
.legend-row{display:flex;align-items:center;gap:7px}
.legend-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0}
.legend-sq{width:10px;height:10px;border-radius:2px;flex-shrink:0}

/* Sidebar */
#sidebar{display:flex;flex-direction:column;background:var(--bg2);border-left:1px solid var(--glass-border);overflow:hidden}
.sidebar-section{padding:10px 14px;border-bottom:1px solid var(--glass-border)}
.sidebar-section h3{font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.8px;color:var(--text3);margin-bottom:8px;display:flex;align-items:center;gap:6px}
.sidebar-section h3 .dot{width:5px;height:5px;border-radius:50%;display:inline-block}

/* Stats */
.stats-grid{display:grid;grid-template-columns:1fr 1fr 1fr;gap:5px}
.stat-card{background:var(--bg3);border-radius:var(--radius-sm);padding:6px 8px;border:1px solid var(--glass-border)}
.stat-card .label{font-size:9px;color:var(--text3);text-transform:uppercase;letter-spacing:.5px;margin-bottom:1px}
.stat-card .value{font-size:14px;font-weight:700;font-family:'JetBrains Mono',monospace}

/* Drone2 status */
.drone2-cards{display:flex;gap:5px}
.drone2-card{flex:1;padding:8px 10px;background:var(--bg3);border-radius:var(--radius-sm);border:1px solid var(--glass-border)}
.drone2-card .d2-label{font-size:11px;font-weight:600;margin-bottom:4px}
.drone2-card .d2-info{font-size:10px;color:var(--text2);line-height:1.5}
.drone2-card .d2-status{display:inline-block;font-size:9px;font-weight:600;padding:1px 7px;border-radius:8px;margin-top:3px}

/* Region cards */
.region-cards{display:grid;grid-template-columns:1fr 1fr;gap:4px}
.region-card{padding:6px 8px;background:var(--bg3);border-radius:var(--radius-sm);border:1px solid var(--glass-border)}
.region-card .rc-head{display:flex;align-items:center;gap:5px;margin-bottom:3px}
.region-card .rc-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0}
.region-card .rc-name{font-size:11px;font-weight:600}
.region-card .rc-meta{font-size:9px;color:var(--text3);line-height:1.4}
.region-card.wide{grid-column:1/-1}

/* RL Decision Panel */
.rl-decision{padding:6px 8px;background:rgba(139,92,246,.06);border-radius:var(--radius-sm);border:1px solid rgba(139,92,246,.2);margin-top:6px}
.rl-decision .rl-title{font-size:9px;font-weight:700;color:var(--purple);text-transform:uppercase;letter-spacing:.5px;margin-bottom:4px}
.rl-decision .rl-row{font-size:10px;color:var(--text2);line-height:1.5;font-family:'JetBrains Mono',monospace}
.rl-decision .rl-speed-bar{display:inline-block;height:4px;border-radius:2px;margin-left:4px;vertical-align:middle;transition:width .3s}

/* Event logs */
.log-wrap{flex:1;display:flex;flex-direction:column;min-height:0;overflow:hidden}
.log-tabs{display:flex;border-bottom:1px solid var(--glass-border);padding:0 14px;background:var(--bg2)}
.log-tab{padding:7px 12px;font-size:11px;font-weight:500;color:var(--text3);cursor:pointer;border-bottom:2px solid transparent;transition:all .2s}
.log-tab.active{color:var(--text);border-bottom-color:var(--accent)}
.log-tab .count{margin-left:4px;padding:1px 5px;border-radius:8px;font-size:9px;background:var(--bg3)}
.log-panels{flex:1;overflow:hidden;position:relative}
.log-panel{position:absolute;inset:0;overflow-y:auto;padding:6px 10px;display:none;flex-direction:column;gap:2px}
.log-panel.active{display:flex}
.log-panel::-webkit-scrollbar{width:3px}
.log-panel::-webkit-scrollbar-thumb{background:var(--bg3);border-radius:2px}
.log-entry{display:flex;gap:6px;padding:4px 7px;border-radius:5px;font-size:10px;line-height:1.5;animation:logSlide .3s ease-out;font-family:'JetBrains Mono',monospace}
.log-entry:hover{background:var(--bg3)}
.log-entry .ts{color:var(--text3);white-space:nowrap;min-width:48px}
.log-entry .tag{font-weight:600;white-space:nowrap;min-width:44px}
.log-entry .msg{color:var(--text2)}
.log-entry.highlight{background:rgba(59,130,246,.06);border-left:2px solid var(--accent)}
.log-entry.rl-highlight{background:rgba(139,92,246,.06);border-left:2px solid var(--purple)}

@keyframes logSlide{from{opacity:0;transform:translateY(-5px)}to{opacity:1;transform:translateY(0)}}
@keyframes pulse{0%,100%{opacity:.6}50%{opacity:1}}
.pulse{animation:pulse 2s ease-in-out infinite}

.status-collect{background:rgba(34,197,94,.15);color:var(--green)}
.status-transit{background:rgba(59,130,246,.15);color:var(--accent)}
.status-relay{background:rgba(245,158,11,.15);color:var(--amber)}
.status-beam{background:rgba(6,182,212,.15);color:var(--cyan);border:1px solid rgba(6,182,212,.3)}
.status-rl{background:rgba(139,92,246,.15);color:var(--purple);border:1px solid rgba(139,92,246,.3)}

/* Drone2 payload bar */
.d2-payload{margin-top:5px}
.d2-payload-label{font-size:9px;color:var(--text3);margin-bottom:2px;display:flex;justify-content:space-between}
.d2-payload-bar{width:100%;height:5px;background:var(--bg);border-radius:3px;overflow:hidden}
.d2-payload-fill{height:100%;border-radius:3px;transition:width .3s ease}
</style>
</head>
<body>
<div id="app">
  <header id="topbar">
    <h1><span>Hierarchical UAV Network</span> &mdash; Phase 1 (RL)</h1>
    <span class="badge badge-live pulse">&#9679; LIVE</span>
    <span class="badge badge-rl">&#9881; RL-PPO</span>
    <div class="controls">
      <button class="btn btn-primary" id="btnPlay" onclick="togglePlay()">&#9646;&#9646; Pause</button>
      <label>Speed
        <input type="range" id="speedSlider" min="0.2" max="5" step="0.1" value="1"
               oninput="simSpeed=+this.value;document.getElementById('speedVal').textContent=this.value+'x'">
        <span id="speedVal" style="min-width:24px;font-family:'JetBrains Mono',monospace">1x</span>
      </label>
      <label><input type="checkbox" id="chkNodes" checked onchange="showNodes=this.checked"> Nodes</label>
      <label><input type="checkbox" id="chkBeams" checked onchange="showBeams=this.checked"> Beams</label>
      <label><input type="checkbox" id="chkTrails" checked onchange="showTrails=this.checked"> Trails</label>
    </div>
  </header>

  <div id="canvas-wrap">
    <canvas id="c"></canvas>
    <div id="phase-badge">Initialising...</div>
    <div id="time-badge">T 00:00.0</div>
    <div id="rl-badge">RL Agent: Dynamic Routing</div>
    <div id="legend">
      <div class="legend-row"><div class="legend-dot" style="background:#22c55e"></div> Data Centre</div>
      <div class="legend-row"><div class="legend-dot" style="background:#FFD700"></div> Drone1 (small, per region)</div>
      <div class="legend-row"><div class="legend-sq" style="background:#ff6b35"></div> Drone2-A (RL-planned path)</div>
      <div class="legend-row"><div class="legend-sq" style="background:#e040fb"></div> Drone2-B (RL-planned path)</div>
      <div class="legend-row"><div class="legend-dot" style="background:#3b82f6;opacity:.5"></div> IoT nodes (active glow)</div>
      <div class="legend-row"><div class="legend-sq" style="background:#06b6d4"></div> Beamforming link (D2&#8594;DC)</div>
      <div class="legend-row"><div class="legend-sq" style="background:#8b5cf6"></div> RL decision indicator</div>
    </div>
  </div>

  <aside id="sidebar">
    <section class="sidebar-section">
      <h3><span class="dot" style="background:var(--green)"></span> System Overview</h3>
      <div class="stats-grid">
        <div class="stat-card"><div class="label">Active</div><div class="value" id="statActive" style="color:var(--green)">0</div></div>
        <div class="stat-card"><div class="label">Total</div><div class="value" id="statTotal" style="color:var(--text2)">900</div></div>
        <div class="stat-card"><div class="label">Reliability</div><div class="value" id="statRel" style="color:var(--cyan)">--</div></div>
      </div>
    </section>

    <section class="sidebar-section">
      <h3><span class="dot" style="background:#ff6b35"></span> Drone 2 Status</h3>
      <div class="drone2-cards">
        <div class="drone2-card" id="d2cardA">
          <div class="d2-label" style="color:#ff6b35">Drone2-A</div>
          <div class="d2-info" id="d2infoA">Path: RL-planned</div>
          <div class="d2-status status-transit" id="d2statusA">Transit</div>
          <div class="d2-payload"><div class="d2-payload-label"><span>Payload</span><span id="d2payloadA">0 MB</span></div><div class="d2-payload-bar"><div class="d2-payload-fill" id="d2fillA" style="width:0%;background:#ff6b35"></div></div></div>
        </div>
        <div class="drone2-card" id="d2cardB">
          <div class="d2-label" style="color:#e040fb">Drone2-B</div>
          <div class="d2-info" id="d2infoB">Path: RL-planned</div>
          <div class="d2-status status-transit" id="d2statusB">Transit</div>
          <div class="d2-payload"><div class="d2-payload-label"><span>Payload</span><span id="d2payloadB">0 MB</span></div><div class="d2-payload-bar"><div class="d2-payload-fill" id="d2fillB" style="width:0%;background:#e040fb"></div></div></div>
        </div>
      </div>
    </section>

    <section class="sidebar-section">
      <h3><span class="dot" style="background:var(--purple)"></span> RL Decision Engine</h3>
      <div class="rl-decision" id="rlDecisionPanel">
        <div class="rl-title">PPO Agent Status</div>
        <div class="rl-row" id="rlDecisionText">Awaiting first decision cycle …</div>
      </div>
    </section>

    <section class="sidebar-section">
      <h3><span class="dot" style="background:var(--accent)"></span> Regions</h3>
      <div class="region-cards" id="regionCards"></div>
    </section>

    <div class="log-wrap">
      <div class="log-tabs">
        <div class="log-tab active" data-tab="d1" onclick="switchLogTab('d1')">Drone 1 Log <span class="count" id="d1Count">0</span></div>
        <div class="log-tab" data-tab="d2" onclick="switchLogTab('d2')">Drone 2 Log <span class="count" id="d2Count">0</span></div>
        <div class="log-tab" data-tab="rl" onclick="switchLogTab('rl')">RL Log <span class="count" id="rlCount">0</span></div>
        <div class="log-tab" data-tab="dc" onclick="switchLogTab('dc')">DC Log <span class="count" id="dcCount">0</span></div>
      </div>
      <div class="log-panels">
        <div class="log-panel active" id="logD1"></div>
        <div class="log-panel" id="logD2"></div>
        <div class="log-panel" id="logRL"></div>
        <div class="log-panel" id="logDC"></div>
      </div>
    </div>
  </aside>
</div>

<script>
// ═══════════════════════════════════════════════════════════════
//  DATA (injected by Python)
// ═══════════════════════════════════════════════════════════════
const SIM = """ + sim_json + r""";

const canvas = document.getElementById('c');
const ctx    = canvas.getContext('2d');

let W, H, playing = true, simSpeed = 1;
let showNodes = true, showBeams = true, showTrails = true;
let t = 0, lastTs = 0, simTime = 0;

const REG_COLS = ['#3b82f6','#f59e0b','#10b981','#ef4444','#8b5cf6'];

// ═══════════════════════════════════════════════════════════════
//  CIRCULAR REGION LAYOUT — well-spaced pentagon + DC far away
// ═══════════════════════════════════════════════════════════════
// World coordinates: 0..1600 x 0..1400
// Regions arranged in a loose pattern, DC at bottom-right far away.
const WORLD_W = 1600, WORLD_H = 1400;
const REGION_RADIUS = 120;  // world units — the circle radius

// 5 region centres — spread out in upper portion
const REGION_CENTRES = [
  { x: 280,  y: 350 },   // R1 — top-left
  { x: 700,  y: 200 },   // R2 — top-centre
  { x: 1120, y: 350 },   // R3 — top-right
  { x: 420,  y: 750 },   // R4 — mid-left
  { x: 900,  y: 750 },   // R5 — mid-right
];

// DC far bottom-centre
const DC_POS = { x: 660, y: 1180 };

// ═══════════════════════════════════════════════════════════════
//  RL DATA: extract per-region sequence + speeds from SIM data
// ═══════════════════════════════════════════════════════════════
const rlRegionData = SIM.regions.map(reg => ({
  sequence: reg.rl_sequence || [],
  speeds:   reg.rl_speeds || [],
  energyKJ: reg.rl_energy_kJ || 0,
  success:  reg.rl_success !== false,
}));

// RL decision log
const rlLogs = [];
let rlDecisionCount = 0;

function addRLLog(tag, msg, hl) {
  rlLogs.unshift({ ts: fmtTime(simTime), tag, msg, highlight: !!hl });
  if (rlLogs.length > 200) rlLogs.pop();
}

// ═══════════════════════════════════════════════════════════════
//  RESIZE
// ═══════════════════════════════════════════════════════════════
function resize() {
  const wrap = document.getElementById('canvas-wrap');
  W = canvas.width  = wrap.clientWidth;
  H = canvas.height = wrap.clientHeight;
}
resize();
window.addEventListener('resize', resize);

// ═══════════════════════════════════════════════════════════════
//  3D ISOMETRIC PROJECTION
// ═══════════════════════════════════════════════════════════════
function project(wx, wy, wz) {
  const scale = Math.min(W / WORLD_W, H / WORLD_H) * 0.85;
  const cx = wx - WORLD_W / 2;
  const cy = wy - WORLD_H / 2;
  // isometric-ish: slight tilt for 3D feel
  const ix = (cx - cy * 0.15) * scale;
  const iy = (cy * 0.55 + cx * 0.12) * scale - wz * scale * 0.45;
  return { x: W / 2 + ix, y: H / 2 + iy };
}

// ═══════════════════════════════════════════════════════════════
//  REMAP SIMULATION NODES INTO CIRCULAR REGIONS
// ═══════════════════════════════════════════════════════════════
// The original sim uses rectangular strips. We remap nodes into circles.
const mappedNodes = [];   // [regionIdx][nodeIdx] = {x, y}
const mappedD1 = [];      // [regionIdx][droneIdx] = {x, y, z}

SIM.regions.forEach((reg, ri) => {
  const centre = REGION_CENTRES[ri];
  const R = REGION_RADIUS * 0.85;
  // distribute nodes in a disc around the centre
  const nodes = [];
  const total = reg.nodes.length;
  // use a sunflower / fibonacci disc distribution
  const golden = (1 + Math.sqrt(5)) / 2;
  for (let i = 0; i < total; i++) {
    const r = R * Math.sqrt((i + 0.5) / total);
    const theta = 2 * Math.PI * i / (golden * golden);
    nodes.push({
      x: centre.x + r * Math.cos(theta),
      y: centre.y + r * Math.sin(theta),
    });
  }
  mappedNodes.push(nodes);

  // place 2 Drone1s at strategic positions within the circle
  const d1s = [];
  const offset = R * 0.45;
  d1s.push({ x: centre.x - offset * 0.8, y: centre.y - offset * 0.3, z: 80 });
  d1s.push({ x: centre.x + offset * 0.8, y: centre.y + offset * 0.3, z: 80 });
  mappedD1.push(d1s);
});

// ═══════════════════════════════════════════════════════════════
//  NODE ACTIVE STATE  (random activation)
// ═══════════════════════════════════════════════════════════════
const nodeStates = [];
let totalActiveNodes = 0;
const NODE_ACTIVE_PROB = 0.35;
const TOGGLE_MIN = 6.0, TOGGLE_MAX = 15.0;  // slow toggling: 6-15 seconds

SIM.regions.forEach((reg, ri) => {
  const states = [];
  reg.nodes.forEach(() => {
    const active = Math.random() < NODE_ACTIVE_PROB;
    states.push({ active, nextToggle: Math.random() * TOGGLE_MAX + 2.0, brightness: active ? 1.0 : 0.0 });
  });
  nodeStates.push(states);
});

function updateNodeStates(dt) {
  totalActiveNodes = 0;
  nodeStates.forEach((regStates) => {
    regStates.forEach((ns) => {
      ns.nextToggle -= dt * simSpeed;
      if (ns.nextToggle <= 0) {
        ns.active = !ns.active;
        ns.nextToggle = TOGGLE_MIN + Math.random() * (TOGGLE_MAX - TOGGLE_MIN);
      }
      // gentle, slow fade transition
      const target = ns.active ? 1.0 : 0.06;
      ns.brightness += (target - ns.brightness) * Math.min(1, dt * 1.2);
      if (ns.active) totalActiveNodes++;
    });
  });
}

// ═══════════════════════════════════════════════════════════════
//  DRONE 1 LIST
// ═══════════════════════════════════════════════════════════════
const d1List = [];
SIM.regions.forEach((reg, ri) => {
  mappedD1[ri].forEach((pos, di) => {
    d1List.push({
      x: pos.x, y: pos.y, z: pos.z,
      baseX: pos.x, baseY: pos.y,
      region: ri, idx: di,
      col: REG_COLS[ri],
      dataFill: 0,
      bufferKB: 0,
      bufferMax: 512,
      rotorAngle: Math.random() * Math.PI * 2,
      receivedCount: 0,
      driftPhase: Math.random() * Math.PI * 2,
      driftSpeed: 0.3 + Math.random() * 0.4,
    });
  });
});

// ═══════════════════════════════════════════════════════════════
//  ONLY 2 DRONE 2s  —  RL-planned paths covering all 5 regions
// ═══════════════════════════════════════════════════════════════
// Drone2-A: DC -> R4 -> R1 -> DC         (left side)
// Drone2-B: DC -> R5 -> R3 -> R2 -> DC   (right side + centre)
// No region overlap — each drone covers unique regions.
const D2_COLORS = ['#ff6b35', '#e040fb'];
const D2_NAMES  = ['Drone2-A', 'Drone2-B'];
const D2_REGION_SETS = [[3, 0], [4, 2, 1]]; // no overlap

function buildD2Waypoints(regionIndices) {
  const wps = [{ x: DC_POS.x, y: DC_POS.y, z: 160 }];
  regionIndices.forEach(ri => {
    const c = REGION_CENTRES[ri];
    // approach point — just outside the region circle
    // entry from previous point direction
    wps.push({ x: c.x, y: c.y, z: 160 });
    // visit each D1 inside the region
    mappedD1[ri].forEach(d1 => {
      wps.push({ x: d1.x, y: d1.y, z: 140 });
    });
    // exit back to region centre altitude
    wps.push({ x: c.x, y: c.y, z: 160 });
  });
  wps.push({ x: DC_POS.x, y: DC_POS.y, z: 160 });
  return wps;
}

// RL adaptive speed: picks speed from RL data for each leg
function getAdaptiveSpeed(dIdx, legIdx) {
  const regSet = D2_REGION_SETS[dIdx];
  // Flatten RL speeds across all regions this drone covers
  const allSpeeds = [];
  regSet.forEach(ri => {
    const rd = rlRegionData[ri];
    if (rd && rd.speeds) allSpeeds.push(...rd.speeds);
  });
  if (allSpeeds.length === 0) return 0.0015;
  // Map RL speed (m/s) to animation speed scale
  const rlSpeed = allSpeeds[legIdx % allSpeeds.length] || 20;
  // Normalise: faster RL speed → faster animation
  return 0.0008 + (rlSpeed / 50) * 0.0015;
}

const d2List = D2_REGION_SETS.map((regSet, i) => {
  const waypoints = buildD2Waypoints(regSet);
  return {
    x: DC_POS.x, y: DC_POS.y, z: 160,
    name: D2_NAMES[i],
    col: D2_COLORS[i],
    regionSet: regSet,
    waypoints,
    wpIdx: 0,
    progress: 0,
    speed: getAdaptiveSpeed(i, 0),
    trail: [],
    collecting: false,
    collectTimer: 0,
    dataPackets: [],
    relayPackets: [],
    collectedTotal: 0,
    relayedTotal: 0,
    payloadMB: 0,
    payloadMax: 50,
    beamforming: false,
    beamPackets: [],
    status: 'transit',
    currentRegion: -1,
    heading: 0,  // angle for smooth entry
    currentRlSpeed: 0, // real-time RL speed display (m/s)
    rlEnergy: 0,        // running energy counter
  };
});

// Log initial RL decisions
D2_REGION_SETS.forEach((regSet, i) => {
  const regLabels = regSet.map(ri => 'R' + (ri + 1)).join(' → ');
  addRLLog('PPO', D2_NAMES[i] + ' assigned RL-planned route: DC → ' + regLabels + ' → DC', true);
  regSet.forEach(ri => {
    const rd = rlRegionData[ri];
    addRLLog('SEQ', 'R' + (ri+1) + ' visit order: [' + rd.sequence.join(',') + '] | Energy: ' + rd.energyKJ + ' kJ');
  });
});

// ═══════════════════════════════════════════════════════════════
//  EVENT LOG SYSTEM
// ═══════════════════════════════════════════════════════════════
const d1Logs = [], d2Logs = [], dcLogs = [];
const MAX_LOG = 200;
let d1LogTimer = 0;
let dcTotalReceived = 0;
let d1DCReportTimer = 0;  // periodic D1 status reports to DC

function fmtTime(s) {
  const m = Math.floor(s / 60);
  const sec = (s % 60).toFixed(1);
  return String(m).padStart(2, '0') + ':' + sec.padStart(4, '0');
}

function addD1Log(tag, region, msg, hl) {
  d1Logs.unshift({ ts: fmtTime(simTime), tag, region, msg, highlight: !!hl });
  if (d1Logs.length > MAX_LOG) d1Logs.pop();
}
function addD2Log(tag, dIdx, msg, hl) {
  d2Logs.unshift({ ts: fmtTime(simTime), tag, dIdx, msg, highlight: !!hl });
  if (d2Logs.length > MAX_LOG) d2Logs.pop();
}
function addDCLog(msg, hl) {
  dcLogs.unshift({ ts: fmtTime(simTime), tag: 'DC', msg, highlight: !!hl });
  if (dcLogs.length > MAX_LOG) dcLogs.pop();
}

function generateD1Events(dt) {
  d1LogTimer -= dt * simSpeed;
  if (d1LogTimer > 0) return;
  d1LogTimer = 0.5 + Math.random() * 1.0;

  const ri = Math.floor(Math.random() * 5);
  const regStates = nodeStates[ri];
  const activeIdx = [];
  regStates.forEach((ns, ni) => { if (ns.active) activeIdx.push(ni); });
  if (activeIdx.length === 0) return;

  const ni = activeIdx[Math.floor(Math.random() * activeIdx.length)];
  // Assign to Drone1 by simple round-robin (no external association needed)
  const assocDrone = ni % 2;
  const d1 = d1List.find(d => d.region === ri && d.idx === assocDrone);
  if (!d1) return;

  d1.receivedCount++;
  const kb = parseFloat((Math.random() * 3 + 0.3).toFixed(1));
  d1.bufferKB = Math.min(d1.bufferMax, d1.bufferKB + kb);
  d1.dataFill = d1.bufferKB / d1.bufferMax;
  const label = 'D1-' + (ri + 1) + String.fromCharCode(65 + assocDrone);
  addD1Log(label, ri, 'Recv ' + kb.toFixed(1) + ' KB from Node #' + (ni + 1) + ' [Buffer: ' + d1.bufferKB.toFixed(0) + '/' + d1.bufferMax + ' KB]');

  // DC receives D1 position + buffer status (throttled)
  d1DCReportTimer -= 1;
  if (d1DCReportTimer <= 0) {
    d1DCReportTimer = 8 + Math.random() * 5;
    const d1b = d1List.find(d => d.region === ri && d.idx === assocDrone);
    if (d1b) {
      addDCLog('D1 Status: ' + label + ' Pos(' + d1b.x.toFixed(0) + ',' + d1b.y.toFixed(0) + ') Buffer: ' + d1b.bufferKB.toFixed(0) + '/' + d1b.bufferMax + ' KB [' + (d1b.dataFill * 100).toFixed(0) + '%]');
    }
  }
}

// ═══════════════════════════════════════════════════════════════
//  DRAWING FUNCTIONS
// ═══════════════════════════════════════════════════════════════

function drawBackground() {
  const bgG = ctx.createLinearGradient(0, 0, 0, H);
  bgG.addColorStop(0, '#050810');
  bgG.addColorStop(0.5, '#070c15');
  bgG.addColorStop(1, '#0a1020');
  ctx.fillStyle = bgG;
  ctx.fillRect(0, 0, W, H);

  // subtle ambient glow
  const glow = ctx.createRadialGradient(W * 0.4, H * 0.35, 0, W * 0.4, H * 0.35, W * 0.6);
  glow.addColorStop(0, 'rgba(59,130,246,0.015)');
  glow.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, W, H);
}

function drawGroundGrid() {
  ctx.strokeStyle = 'rgba(255,255,255,0.018)';
  ctx.lineWidth = 0.5;
  for (let gx = 0; gx <= WORLD_W; gx += 100) {
    const a = project(gx, 0, 0), b = project(gx, WORLD_H, 0);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  }
  for (let gy = 0; gy <= WORLD_H; gy += 100) {
    const a = project(0, gy, 0), b = project(WORLD_W, gy, 0);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
  }
}

// ─── CIRCULAR REGIONS ──────────────────────────────────────────
function drawRegionCircles() {
  REGION_CENTRES.forEach((c, ri) => {
    const col = REG_COLS[ri];
    const centre = project(c.x, c.y, 0);
    // approximate circle radius in screen space
    const edgeP = project(c.x + REGION_RADIUS, c.y, 0);
    const sr = Math.sqrt((edgeP.x - centre.x) ** 2 + (edgeP.y - centre.y) ** 2);

    // filled circle background
    ctx.beginPath();
    ctx.arc(centre.x, centre.y, sr, 0, Math.PI * 2);
    ctx.fillStyle = col + '0a';
    ctx.fill();

    // border ring
    ctx.beginPath();
    ctx.arc(centre.x, centre.y, sr, 0, Math.PI * 2);
    ctx.strokeStyle = col + '35';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // second subtle outer ring
    ctx.beginPath();
    ctx.arc(centre.x, centre.y, sr + 8, 0, Math.PI * 2);
    ctx.strokeStyle = col + '12';
    ctx.lineWidth = 0.8;
    ctx.stroke();

    // label
    const labelP = project(c.x, c.y - REGION_RADIUS - 20, 0);
    ctx.fillStyle = col + 'cc';
    ctx.font = 'bold 12px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Region ' + (ri + 1), labelP.x, labelP.y);

    // active node count inside circle
    const activeCount = nodeStates[ri].filter(ns => ns.active).length;
    const countP = project(c.x, c.y + REGION_RADIUS + 18, 0);
    ctx.fillStyle = col + '88';
    ctx.font = '10px JetBrains Mono, monospace';
    ctx.fillText(activeCount + '/' + SIM.regions[ri].nodes.length + ' active', countP.x, countP.y);
  });
}

// ─── IoT NODES (inside circles) ───────────────────────────────
function drawNodes() {
  if (!showNodes) return;
  mappedNodes.forEach((regNodes, ri) => {
    const col = REG_COLS[ri];
    const regStates = nodeStates[ri];
    regNodes.forEach((n, ni) => {
      const ns = regStates[ni];
      const p = project(n.x, n.y, 0);
      const br = ns.brightness;

      if (br < 0.08) {
        ctx.beginPath();
        ctx.arc(p.x, p.y, 1.2, 0, Math.PI * 2);
        ctx.fillStyle = col + '10';
        ctx.fill();
        return;
      }

      const a = Math.round(br * 200).toString(16).padStart(2, '0');
      ctx.beginPath();
      ctx.arc(p.x, p.y, 1.8 + br * 0.8, 0, Math.PI * 2);
      ctx.fillStyle = col + a;
      ctx.fill();

      // glow
      if (br > 0.3) {
        const pulse = 0.5 + 0.5 * Math.sin(t * 3 + ni * 0.5);
        ctx.beginPath();
        ctx.arc(p.x, p.y, 3 + pulse * 2.5 * br, 0, Math.PI * 2);
        ctx.fillStyle = col + Math.round(br * 25).toString(16).padStart(2, '0');
        ctx.fill();
      }
    });
  });
}

// ─── BEAMS (active nodes -> Drone1) ───────────────────────────
function drawBeams() {
  if (!showBeams) return;
  mappedNodes.forEach((regNodes, ri) => {
    const regStates = nodeStates[ri];
    const d1s = mappedD1[ri];
    regNodes.forEach((n, ni) => {
      const ns = regStates[ni];
      if (!ns.active || ns.brightness < 0.3) return;
      const di = ni % 2; // associate with nearest D1
      const d1 = d1s[di];
      const np = project(n.x, n.y, 0);
      const dp = project(d1.x, d1.y, d1.z);
      const alpha = 0.04 + 0.03 * ns.brightness;

      ctx.beginPath();
      ctx.moveTo(np.x, np.y);
      ctx.lineTo(dp.x, dp.y);
      ctx.strokeStyle = REG_COLS[ri] + Math.round(alpha * 255).toString(16).padStart(2, '0');
      ctx.lineWidth = 0.4;
      ctx.stroke();

      // data dot travelling up
      const frac = ((t * 2 + ni * 0.12) % 1);
      const bx = np.x + (dp.x - np.x) * frac;
      const by = np.y + (dp.y - np.y) * frac;
      ctx.beginPath();
      ctx.arc(bx, by, 1.2, 0, Math.PI * 2);
      ctx.fillStyle = REG_COLS[ri] + '99';
      ctx.fill();
    });
  });
}

// ─── DATA CENTRE ──────────────────────────────────────────────
function drawDC() {
  const p = project(DC_POS.x, DC_POS.y, 0);
  const r = 14;

  // large glow
  const grad = ctx.createRadialGradient(p.x, p.y, 0, p.x, p.y, r * 4);
  grad.addColorStop(0, 'rgba(34,197,94,0.2)');
  grad.addColorStop(0.5, 'rgba(34,197,94,0.05)');
  grad.addColorStop(1, 'rgba(34,197,94,0)');
  ctx.fillStyle = grad;
  ctx.fillRect(p.x - r * 4, p.y - r * 4, r * 8, r * 8);

  // tower base
  ctx.beginPath();
  ctx.arc(p.x, p.y, r + 2, 0, Math.PI * 2);
  ctx.fillStyle = '#0d1a0d';
  ctx.fill();

  ctx.beginPath();
  ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
  ctx.fillStyle = '#22c55e';
  ctx.fill();
  ctx.strokeStyle = '#ffffffcc';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // inner icon
  ctx.fillStyle = '#fff';
  ctx.font = 'bold 10px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('DC', p.x, p.y + 3.5);

  // label below
  ctx.fillStyle = '#22c55ecc';
  ctx.font = 'bold 11px Inter, sans-serif';
  ctx.fillText('Data Centre', p.x, p.y + r + 16);

  // pulse
  const pr = r + 5 + 4 * Math.sin(t * 2);
  ctx.beginPath();
  ctx.arc(p.x, p.y, pr, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(34,197,94,' + (0.12 + 0.08 * Math.sin(t * 2)) + ')';
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // second pulse ring (delayed)
  const pr2 = r + 12 + 5 * Math.sin(t * 2 - 1.5);
  ctx.beginPath();
  ctx.arc(p.x, p.y, pr2, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(34,197,94,' + (0.05 + 0.04 * Math.sin(t * 2 - 1.5)) + ')';
  ctx.lineWidth = 1;
  ctx.stroke();
}

// ─── DRONE 1 ──────────────────────────────────────────────────
function drawDrone1(d) {
  const p = project(d.x, d.y, d.z);
  const gs = project(d.x, d.y, 0);
  const col = d.col;
  const sz = 6;

  // shadow
  ctx.beginPath();
  ctx.ellipse(gs.x, gs.y, sz * 1.5, sz * 0.5, 0, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(0,0,0,0.2)';
  ctx.fill();

  // altitude wire
  ctx.strokeStyle = col + '20';
  ctx.lineWidth = 0.4;
  ctx.setLineDash([2, 3]);
  ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(gs.x, gs.y); ctx.stroke();
  ctx.setLineDash([]);

  // body
  ctx.save();
  ctx.translate(p.x, p.y);
  d.rotorAngle += 0.18;
  ctx.rotate(d.rotorAngle);

  // main body
  ctx.fillStyle = '#FFD700';
  ctx.strokeStyle = '#ffffff88';
  ctx.lineWidth = 0.5;
  ctx.fillRect(-sz / 2, -sz / 2, sz, sz);
  ctx.strokeRect(-sz / 2, -sz / 2, sz, sz);

  // rotors
  const rr = sz * 0.7;
  [[-rr, -rr], [rr, -rr], [-rr, rr], [rr, rr]].forEach(([ox, oy]) => {
    ctx.beginPath();
    ctx.arc(ox, oy, 2, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff55';
    ctx.fill();
  });
  ctx.restore();

  // data fill arc
  if (d.dataFill > 0.01) {
    ctx.beginPath();
    ctx.arc(p.x, p.y, sz + 3, -Math.PI / 2, -Math.PI / 2 + d.dataFill * Math.PI * 2);
    ctx.strokeStyle = '#FFD700aa';
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }

  // label
  ctx.fillStyle = '#FFD700cc';
  ctx.font = 'bold 8px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText('D1-' + (d.region + 1) + String.fromCharCode(65 + d.idx), p.x, p.y - sz - 5);

  // ── BUFFER BAR ──
  const barW = 36, barH = 6;
  const barX = p.x - barW / 2;
  const barY = p.y + sz + 8;
  const fillPct = d.bufferKB / d.bufferMax;
  // background
  ctx.fillStyle = 'rgba(255,255,255,0.12)';
  ctx.beginPath();
  ctx.roundRect(barX, barY, barW, barH, 2);
  ctx.fill();
  // fill with color: green -> amber -> red
  let bufCol;
  if (fillPct < 0.5) bufCol = '#22c55e';
  else if (fillPct < 0.8) bufCol = '#f59e0b';
  else bufCol = '#ef4444';
  if (fillPct > 0.01) {
    ctx.fillStyle = bufCol;
    ctx.beginPath();
    ctx.roundRect(barX, barY, barW * fillPct, barH, 2);
    ctx.fill();
    // bright glow edge
    ctx.shadowColor = bufCol;
    ctx.shadowBlur = 4;
    ctx.fill();
    ctx.shadowBlur = 0;
  }
  // border
  ctx.strokeStyle = 'rgba(255,255,255,0.25)';
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  ctx.roundRect(barX, barY, barW, barH, 2);
  ctx.stroke();
  // KB label
  ctx.fillStyle = '#ffffffaa';
  ctx.font = 'bold 7px JetBrains Mono, monospace';
  ctx.textAlign = 'center';
  ctx.fillText(d.bufferKB.toFixed(0) + '/' + d.bufferMax + ' KB', p.x, barY + barH + 10);
  // FULL warning
  if (fillPct >= 0.95) {
    const flashAlpha = 0.5 + 0.5 * Math.sin(t * 8);
    ctx.fillStyle = 'rgba(239,68,68,' + flashAlpha.toFixed(2) + ')';
    ctx.font = 'bold 8px Inter, sans-serif';
    ctx.fillText('\u26A0 BUFFER FULL', p.x, barY + barH + 20);
  }
}

// ─── DRONE 2 (large) ─────────────────────────────────────────
function drawDrone2(d, idx) {
  const p = project(d.x, d.y, d.z);
  const gs = project(d.x, d.y, 0);
  const col = d.col;
  const sz = 16;

  // shadow
  ctx.beginPath();
  ctx.ellipse(gs.x, gs.y, sz * 1.3, sz * 0.4, 0, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(0,0,0,0.18)';
  ctx.fill();

  // altitude wire
  ctx.strokeStyle = col + '18';
  ctx.lineWidth = 0.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(gs.x, gs.y); ctx.stroke();
  ctx.setLineDash([]);

  // trail
  if (showTrails && d.trail.length > 1) {
    ctx.beginPath();
    const tp = project(d.trail[0][0], d.trail[0][1], d.trail[0][2]);
    ctx.moveTo(tp.x, tp.y);
    for (let i = 1; i < d.trail.length; i++) {
      const pp = project(d.trail[i][0], d.trail[i][1], d.trail[i][2]);
      ctx.lineTo(pp.x, pp.y);
    }
    ctx.strokeStyle = col + '30';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // direction indicator (heading line)
  if (d.status === 'transit') {
    const dx2 = Math.cos(d.heading) * 30;
    const dy2 = Math.sin(d.heading) * 30;
    const ahead = project(d.x + dx2, d.y + dy2, d.z);
    ctx.beginPath();
    ctx.moveTo(p.x, p.y);
    ctx.lineTo(ahead.x, ahead.y);
    ctx.strokeStyle = col + '44';
    ctx.lineWidth = 1;
    ctx.stroke();
  }

  // hexagon body
  ctx.save();
  ctx.translate(p.x, p.y);
  ctx.rotate(t * 0.5 + idx * 1.5);
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const a = i / 6 * Math.PI * 2 - Math.PI / 6;
    i === 0 ? ctx.moveTo(Math.cos(a) * sz, Math.sin(a) * sz)
            : ctx.lineTo(Math.cos(a) * sz, Math.sin(a) * sz);
  }
  ctx.closePath();
  ctx.fillStyle = col + 'cc';
  ctx.fill();
  ctx.strokeStyle = '#ffffffcc';
  ctx.lineWidth = 1.2;
  ctx.stroke();

  // inner highlight
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const a = i / 6 * Math.PI * 2 - Math.PI / 6;
    const r2 = sz * 0.55;
    i === 0 ? ctx.moveTo(Math.cos(a) * r2, Math.sin(a) * r2)
            : ctx.lineTo(Math.cos(a) * r2, Math.sin(a) * r2);
  }
  ctx.closePath();
  ctx.fillStyle = col + '44';
  ctx.fill();

  // centre dot
  ctx.beginPath();
  ctx.arc(0, 0, 3, 0, Math.PI * 2);
  ctx.fillStyle = '#fff';
  ctx.fill();

  // 6 rotors
  for (let i = 0; i < 6; i++) {
    const a = i / 6 * Math.PI * 2;
    ctx.beginPath();
    ctx.arc(Math.cos(a) * (sz + 5), Math.sin(a) * (sz + 5), 3, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff44';
    ctx.fill();
  }
  ctx.restore();

  // RL decision glow — purple ring pulsing to show active RL control
  const rlPulse = sz + 12 + 4 * Math.sin(t * 3 + idx * 2);
  ctx.beginPath();
  ctx.arc(p.x, p.y, rlPulse, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(139,92,246,' + (0.08 + 0.06 * Math.sin(t * 3 + idx * 2)) + ')';
  ctx.lineWidth = 1.2;
  ctx.stroke();

  // collecting pulse
  if (d.collecting) {
    const rr = sz + 8 + 6 * Math.sin(t * 5);
    ctx.beginPath();
    ctx.arc(p.x, p.y, rr, 0, Math.PI * 2);
    ctx.strokeStyle = col + '66';
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // label
  ctx.fillStyle = '#ffffffdd';
  ctx.font = 'bold 10px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(d.name, p.x, p.y - sz - 10);

  // RL speed indicator below label
  if (d.currentRlSpeed > 0) {
    ctx.fillStyle = '#8b5cf6bb';
    ctx.font = 'bold 7px JetBrains Mono, monospace';
    ctx.fillText('RL: ' + d.currentRlSpeed.toFixed(1) + ' m/s', p.x, p.y - sz - 2);
  }

  // ── PAYLOAD BADGE ──
  if (d.payloadMB > 0.01) {
    const badgeText = d.payloadMB.toFixed(1) + ' MB';
    ctx.font = 'bold 8px JetBrains Mono, monospace';
    const tw = ctx.measureText(badgeText).width;
    const bx = p.x - tw / 2 - 5, by = p.y + sz + 8;
    ctx.fillStyle = d.col + '88';
    ctx.beginPath();
    ctx.roundRect(bx, by, tw + 10, 14, 4);
    ctx.fill();
    ctx.strokeStyle = d.col + 'cc';
    ctx.lineWidth = 0.8;
    ctx.stroke();
    ctx.fillStyle = '#ffffffdd';
    ctx.textAlign = 'center';
    ctx.fillText(badgeText, p.x, by + 10);
  }

  // ── BEAMFORMING INDICATOR ──
  if (d.beamforming) {
    ctx.fillStyle = '#06b6d4aa';
    ctx.font = 'bold 8px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('\u26A1 BEAMFORMING', p.x, p.y - sz - 22);
  }

  // data packets to DC
  d.dataPackets.forEach(pk => {
    const dcp = project(DC_POS.x, DC_POS.y, 80);
    const bx = p.x + (dcp.x - p.x) * pk.frac;
    const by = p.y + (dcp.y - p.y) * pk.frac;
    ctx.beginPath();
    ctx.arc(bx, by, 3, 0, Math.PI * 2);
    ctx.fillStyle = '#22c55ecc';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(bx, by, 6, 0, Math.PI * 2);
    ctx.fillStyle = '#22c55e18';
    ctx.fill();
  });

  // relay packets from D1s
  d.relayPackets.forEach(pk => {
    const fromP = project(pk.fromX, pk.fromY, 80);
    const bx = fromP.x + (p.x - fromP.x) * pk.frac;
    const by = fromP.y + (p.y - fromP.y) * pk.frac;
    ctx.beginPath();
    ctx.arc(bx, by, 2, 0, Math.PI * 2);
    ctx.fillStyle = col + 'cc';
    ctx.fill();
  });
}

// ─── CONNECTION LINES DC ↔ regions ────────────────────────────
function drawDCConnections() {
  // faint lines from DC to each region to show the network structure
  REGION_CENTRES.forEach((c, ri) => {
    const dcp = project(DC_POS.x, DC_POS.y, 0);
    const rp = project(c.x, c.y, 0);
    ctx.beginPath();
    ctx.moveTo(dcp.x, dcp.y);
    ctx.lineTo(rp.x, rp.y);
    ctx.strokeStyle = 'rgba(255,255,255,0.02)';
    ctx.lineWidth = 0.8;
    ctx.setLineDash([8, 8]);
    ctx.stroke();
    ctx.setLineDash([]);
  });
}

// ─── D2 → D1 links when collecting ───────────────────────────
function drawD2Links() {
  d2List.forEach(d2 => {
    if (!d2.collecting || d2.currentRegion < 0) return;
    const p2 = project(d2.x, d2.y, d2.z);
    const ri = d2.currentRegion;
    mappedD1[ri].forEach(d1 => {
      const d1p = project(d1.x, d1.y, d1.z);
      ctx.beginPath();
      ctx.moveTo(p2.x, p2.y);
      ctx.lineTo(d1p.x, d1p.y);
      ctx.strokeStyle = d2.col + '88';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.stroke();
      ctx.setLineDash([]);
    });
  });
}

// ─── BEAMFORMING BEAM (Drone2 -> DC) ──────────────────────────
function drawBeamforming() {
  d2List.forEach(d2 => {
    if (!d2.beamforming) return;
    const d2p = project(d2.x, d2.y, d2.z);
    const dcp = project(DC_POS.x, DC_POS.y, 0);

    // focused beam cone
    const angle = Math.atan2(dcp.y - d2p.y, dcp.x - d2p.x);
    const spread = 0.06;  // narrow beam = beamforming
    const beamLen = Math.sqrt((dcp.x - d2p.x) ** 2 + (dcp.y - d2p.y) ** 2);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(d2p.x, d2p.y);
    ctx.lineTo(d2p.x + Math.cos(angle - spread) * beamLen, d2p.y + Math.sin(angle - spread) * beamLen);
    ctx.lineTo(d2p.x + Math.cos(angle + spread) * beamLen, d2p.y + Math.sin(angle + spread) * beamLen);
    ctx.closePath();
    const beamGrad = ctx.createLinearGradient(d2p.x, d2p.y, dcp.x, dcp.y);
    beamGrad.addColorStop(0, 'rgba(6,182,212,0.18)');
    beamGrad.addColorStop(0.5, 'rgba(34,197,94,0.10)');
    beamGrad.addColorStop(1, 'rgba(34,197,94,0.04)');
    ctx.fillStyle = beamGrad;
    ctx.fill();
    ctx.restore();

    // centre beam line
    ctx.beginPath();
    ctx.moveTo(d2p.x, d2p.y);
    ctx.lineTo(dcp.x, dcp.y);
    ctx.strokeStyle = 'rgba(6,182,212,' + (0.3 + 0.15 * Math.sin(t * 4)) + ')';
    ctx.lineWidth = 1.5;
    ctx.setLineDash([6, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    // animated data particles along beam
    d2.beamPackets.forEach(pk => {
      const bx = d2p.x + (dcp.x - d2p.x) * pk.frac;
      const by = d2p.y + (dcp.y - d2p.y) * pk.frac;
      const pulseR = 2 + Math.sin(t * 8 + pk.frac * 10) * 0.5;
      ctx.beginPath();
      ctx.arc(bx, by, pulseR, 0, Math.PI * 2);
      ctx.fillStyle = '#06b6d4cc';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(bx, by, pulseR + 3, 0, Math.PI * 2);
      ctx.fillStyle = '#06b6d414';
      ctx.fill();
    });

    // antenna glow at D2
    ctx.beginPath();
    ctx.arc(d2p.x, d2p.y, 4 + 2 * Math.sin(t * 6), 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(6,182,212,' + (0.2 + 0.1 * Math.sin(t * 6)) + ')';
    ctx.fill();

    // receiver glow at DC
    ctx.beginPath();
    ctx.arc(dcp.x, dcp.y, 6 + 3 * Math.sin(t * 6 + 1), 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(34,197,94,' + (0.15 + 0.1 * Math.sin(t * 6 + 1)) + ')';
    ctx.fill();
  });
}

// ═══════════════════════════════════════════════════════════════
//  UPDATE
// ═══════════════════════════════════════════════════════════════
let rlDecisionTimer = 0;  // throttle RL decision logs

function update(dt) {
  t += dt * simSpeed;
  simTime += dt * simSpeed;

  updateNodeStates(dt);
  generateD1Events(dt);

  // Drone1 mobility — gentle hovering drift
  d1List.forEach(d => {
    d.driftPhase += dt * d.driftSpeed * simSpeed;
    d.x = d.baseX + Math.sin(d.driftPhase) * 8;
    d.y = d.baseY + Math.cos(d.driftPhase * 0.7 + 1) * 5;
  });

  // RL decision logging (periodic)
  rlDecisionTimer -= dt * simSpeed;

  // Drone2 movement
  d2List.forEach((d2, dIdx) => {
    const wp = d2.waypoints;
    if (d2.wpIdx >= wp.length - 1) {
      d2.wpIdx = 0;
      d2.progress = 0;
      d2.trail = [];
      // relay event — physical delivery of any remaining payload
      if (d2.collectedTotal > 0 || d2.payloadMB > 0.01) {
        if (d2.payloadMB > 0.01) {
          dcTotalReceived += d2.payloadMB;
          addDCLog('Physical delivery from ' + d2.name + ': ' + d2.payloadMB.toFixed(1) + ' MB | Total DC: ' + dcTotalReceived.toFixed(1) + ' MB', true);
          const d1Positions = d2.regionSet.map(ri => {
            const ds = d1List.filter(d => d.region === ri);
            return ds.map(d => 'D1-' + (ri+1) + String.fromCharCode(65+d.idx) + '(' + d.x.toFixed(0) + ',' + d.y.toFixed(0) + ')').join(' ');
          }).join(' | ');
          addDCLog('D1 positions received: ' + d1Positions);
        }
        addD2Log(d2.name, dIdx, 'Relayed ' + d2.collectedTotal + ' packets to Data Centre', true);
        addRLLog('PPO', d2.name + ' mission complete — energy used: ' + d2.rlEnergy.toFixed(1) + ' kJ', true);
        d2.relayedTotal += d2.collectedTotal;
        d2.collectedTotal = 0;
        d2.payloadMB = 0;
        d2.beamforming = false;
        d2.rlEnergy = 0;
        for (let p = 0; p < 5; p++) d2.dataPackets.push({ frac: 0, speed: 0.2 + Math.random() * 0.2 });
      }
      d2.status = 'transit';
      d2.currentRegion = -1;
      addD2Log(d2.name, dIdx, 'Starting new RL-planned tour from Data Centre');
      addRLLog('PPO', d2.name + ' re-planning route with RL policy', true);
      return;
    }

    const cur = wp[d2.wpIdx];
    const nxt = wp[d2.wpIdx + 1];
    const legDist = Math.sqrt((nxt.x - cur.x) ** 2 + (nxt.y - cur.y) ** 2 + (nxt.z - cur.z) ** 2);
    const speedFactor = legDist > 0 ? 200 / legDist : 1;

    // RL adaptive speed per leg
    d2.speed = getAdaptiveSpeed(dIdx, d2.wpIdx);
    d2.progress += dt * d2.speed * simSpeed * 50 * speedFactor;

    // Track simulated RL speed in m/s for display
    const regSet = D2_REGION_SETS[dIdx];
    const allSpeeds = [];
    regSet.forEach(ri => { const rd = rlRegionData[ri]; if (rd && rd.speeds) allSpeeds.push(...rd.speeds); });
    d2.currentRlSpeed = allSpeeds[d2.wpIdx % allSpeeds.length] || 20;

    // Accumulate energy display
    d2.rlEnergy += d2.currentRlSpeed * 0.01 * dt * simSpeed;

    // compute heading
    d2.heading = Math.atan2(nxt.y - cur.y, nxt.x - cur.x);

    if (d2.progress >= 1) {
      d2.progress = 0;
      d2.wpIdx++;
      if (d2.wpIdx >= wp.length - 1) return; // will reset next frame

      // RL decision log for each waypoint transition
      if (rlDecisionTimer <= 0) {
        rlDecisionTimer = 2.0 + Math.random() * 1.5;
        rlDecisionCount++;
        addRLLog('ACT', d2.name + ' leg ' + d2.wpIdx + ' → speed: ' + d2.currentRlSpeed.toFixed(1) + ' m/s (RL adaptive)');
      }

      // determine if arriving at a D1 (collection point) or region centre
      const dest = wp[d2.wpIdx];
      let arrivedAtD1 = false;
      let arrivedRegion = -1;
      // check if this point matches a D1 position
      for (let ri = 0; ri < 5; ri++) {
        mappedD1[ri].forEach((d1, di) => {
          if (Math.abs(dest.x - d1.x) < 1 && Math.abs(dest.y - d1.y) < 1 && dest.z < 155) {
            arrivedAtD1 = true;
            arrivedRegion = ri;
            d2.currentRegion = ri;
          }
        });
      }
      // check if at region centre (entry/exit)
      REGION_CENTRES.forEach((c, ri) => {
        if (Math.abs(dest.x - c.x) < 1 && Math.abs(dest.y - c.y) < 1) {
          arrivedRegion = ri;
          d2.currentRegion = ri;
        }
      });

      if (arrivedAtD1) {
        d2.collecting = true;
        d2.collectTimer = 1.5 + Math.random() * 0.8;
        d2.status = 'collect';

        // find matching D1s in this region and transfer their buffer
        const regionD1s = d1List.filter(d => d.region === arrivedRegion);
        let transferredKB = 0;
        regionD1s.forEach(d1 => {
          transferredKB += d1.bufferKB;
          const d1Label = 'D1-' + (d1.region + 1) + String.fromCharCode(65 + d1.idx);
          if (d1.bufferKB > 0) {
            addD2Log(d2.name, dIdx, 'Collected ' + d1.bufferKB.toFixed(0) + ' KB from ' + d1Label + ' [Pos: (' + d1.x.toFixed(0) + ',' + d1.y.toFixed(0) + ')]', true);
          }
          d1.bufferKB = 0;   // reset buffer to zero after collection
          d1.dataFill = 0;
        });
        const transferMB = transferredKB / 1024;
        d2.payloadMB = Math.min(d2.payloadMax, d2.payloadMB + transferMB + (Math.random() * 2 + 1));

        addRLLog('COL', d2.name + ' RL-decided collection at R' + (arrivedRegion + 1) + ' | ' + transferredKB.toFixed(0) + ' KB', true);

        // relay particles
        const d1Pos = mappedD1[arrivedRegion][0];
        for (let p = 0; p < 4; p++) {
          d2.relayPackets.push({ frac: 0, speed: 0.4 + Math.random() * 0.3, fromX: d1Pos.x, fromY: d1Pos.y });
        }
        const packets = Math.floor(Math.random() * 25 + 15);
        d2.collectedTotal += packets;

        // auto-finish collect after timer
        setTimeout(() => {
          d2.collecting = false;
          d2.status = 'transit';
        }, (d2.collectTimer / simSpeed) * 1000);

      } else if (arrivedRegion >= 0) {
        addD2Log(d2.name, dIdx, 'Entering Region ' + (arrivedRegion + 1) + ' (RL-routed)');
        d2.status = 'transit';
      }
    }

    // interpolate position
    const prog = d2.progress;
    const cx = cur.x + (nxt.x - cur.x) * prog;
    const cy = cur.y + (nxt.y - cur.y) * prog;
    const cz = cur.z + (nxt.z - cur.z) * prog + Math.sin(prog * Math.PI) * 15;
    d2.x = cx; d2.y = cy; d2.z = cz;

    d2.trail.push([cx, cy, cz]);
    if (d2.trail.length > 80) d2.trail.shift();

    // animate packets
    d2.dataPackets.forEach(pk => { pk.frac += dt * pk.speed * simSpeed; });
    d2.dataPackets = d2.dataPackets.filter(pk => pk.frac < 1);
    d2.relayPackets.forEach(pk => { pk.frac += dt * pk.speed * simSpeed; });
    d2.relayPackets = d2.relayPackets.filter(pk => pk.frac < 1);

    // ── BEAMFORMING: stream data to DC (distance-independent) ──
    const distToDC = Math.sqrt((d2.x - DC_POS.x) ** 2 + (d2.y - DC_POS.y) ** 2);
    if (d2.payloadMB > 0.01 && !d2.collecting) {
      if (!d2.beamforming) {
        d2.beamforming = true;
        d2.status = 'beam';
        addD2Log(d2.name, dIdx, 'Beamforming link established to DC (range: ' + distToDC.toFixed(0) + ')', true);
        addDCLog('Incoming beamforming link from ' + d2.name + ' detected', true);
      }
      // stream data
      const streamRate = (2.5 + Math.random() * 1.5) * dt * simSpeed;
      const streamed = Math.min(d2.payloadMB, streamRate);
      d2.payloadMB -= streamed;
      dcTotalReceived += streamed;
      // beam particles
      if (Math.random() < 0.4) {
        d2.beamPackets.push({ frac: 0, speed: 0.4 + Math.random() * 0.3 });
      }
      d2.beamPackets.forEach(pk => { pk.frac += dt * pk.speed * simSpeed * 2; });
      d2.beamPackets = d2.beamPackets.filter(pk => pk.frac < 1);
      // DC receive log (throttled)
      if (Math.random() < 0.03) {
        const d1Positions = d2.regionSet.map(ri => {
          const ds = d1List.filter(d => d.region === ri);
          return ds.map(d => 'D1-' + (ri+1) + String.fromCharCode(65+d.idx) + '(' + d.x.toFixed(0) + ',' + d.y.toFixed(0) + ')').join(' ');
        }).join(' | ');
        addDCLog('Receiving from ' + d2.name + ' — Total: ' + dcTotalReceived.toFixed(1) + ' MB | D1 Pos: ' + d1Positions);
      }
      if (d2.payloadMB < 0.01) {
        d2.beamforming = false;
        d2.payloadMB = 0;
        addD2Log(d2.name, dIdx, 'Beamforming complete — all data transmitted to DC');
        addDCLog(d2.name + ' transfer complete. Total DC received: ' + dcTotalReceived.toFixed(1) + ' MB', true);
      }
    } else {
      if (d2.beamforming && d2.payloadMB < 0.01) {
        d2.beamforming = false;
        d2.status = 'transit';
      }
      d2.beamPackets = [];
    }
  });
}

// ═══════════════════════════════════════════════════════════════
//  UI UPDATES
// ═══════════════════════════════════════════════════════════════
function initRegionCards() {
  const el = document.getElementById('regionCards');
  SIM.regions.forEach((reg, ri) => {
    const card = document.createElement('div');
    card.className = 'region-card' + (ri === 4 ? ' wide' : '');
    card.id = 'rcard' + ri;
    card.innerHTML =
      '<div class="rc-head"><div class="rc-dot" style="background:' + REG_COLS[ri] + '"></div>' +
      '<div class="rc-name" style="color:' + REG_COLS[ri] + '">R' + (ri + 1) + '</div></div>' +
      '<div class="rc-meta" id="rmeta' + ri + '">0 active</div>';
    el.appendChild(card);
  });
}
initRegionCards();

function updateUI() {
  // stats
  document.getElementById('statActive').textContent = totalActiveNodes;
  const avgRel = (SIM.regions.reduce((s, r) => s + r.reliability, 0) / 5 * 100).toFixed(1);
  document.getElementById('statRel').textContent = avgRel + '%';

  // region cards — show RL energy alongside D1 energy
  SIM.regions.forEach((reg, ri) => {
    const active = nodeStates[ri].filter(ns => ns.active).length;
    const rlE = reg.rl_energy_kJ || reg.d2_energy_kJ || 0;
    document.getElementById('rmeta' + ri).textContent =
      active + ' active | ' + reg.d1_energy_kJ + 'kJ D1 | ' + rlE + 'kJ RL';
  });

  // RL Decision Engine panel
  const rlPanel = document.getElementById('rlDecisionText');
  const activeD2 = d2List.find(d => d.currentRlSpeed > 0);
  if (activeD2) {
    rlPanel.innerHTML =
      'Decisions: ' + rlDecisionCount +
      ' | Active speed: ' + activeD2.currentRlSpeed.toFixed(1) + ' m/s' +
      '<br>Model: PPO | Mode: Dynamic routing';
  }

  // RL badge update
  const rlBadge = document.getElementById('rl-badge');
  const beaming = d2List.filter(d => d.beamforming).length;
  const collecting = d2List.filter(d => d.collecting).length;
  if (collecting > 0) {
    rlBadge.textContent = 'RL Agent: Collecting Data';
  } else if (beaming > 0) {
    rlBadge.textContent = 'RL Agent: Beamforming';
  } else {
    rlBadge.textContent = 'RL Agent: Dynamic Routing (' + rlDecisionCount + ' decisions)';
  }

  // Drone2 status cards
  d2List.forEach((d2, i) => {
    const suffix = i === 0 ? 'A' : 'B';
    const infoEl = document.getElementById('d2info' + suffix);
    const statusEl = document.getElementById('d2status' + suffix);
    const payloadEl = document.getElementById('d2payload' + suffix);
    const fillEl = document.getElementById('d2fill' + suffix);
    const regLabel = d2.currentRegion >= 0 ? 'In R' + (d2.currentRegion + 1) : 'En route';
    infoEl.textContent = regLabel + ' | Collected: ' + d2.collectedTotal + ' pkts | RL: ' + d2.currentRlSpeed.toFixed(0) + ' m/s';
    if (payloadEl) payloadEl.textContent = d2.payloadMB.toFixed(1) + ' / ' + d2.payloadMax + ' MB';
    if (fillEl) fillEl.style.width = ((d2.payloadMB / d2.payloadMax) * 100).toFixed(1) + '%';
    if (d2.status === 'collect') {
      statusEl.textContent = 'Collecting';
      statusEl.className = 'd2-status status-collect';
    } else if (d2.status === 'beam') {
      statusEl.textContent = 'Beamforming';
      statusEl.className = 'd2-status status-beam';
    } else if (d2.status === 'relay') {
      statusEl.textContent = 'Relaying';
      statusEl.className = 'd2-status status-relay';
    } else {
      statusEl.textContent = 'RL Transit';
      statusEl.className = 'd2-status status-rl';
    }
  });
}

// Event log rendering
let activeLogTab = 'd1';
function switchLogTab(tab) {
  activeLogTab = tab;
  document.querySelectorAll('.log-tab').forEach(t => t.classList.toggle('active', t.dataset.tab === tab));
  const panelMap = { d1: 'logD1', d2: 'logD2', rl: 'logRL', dc: 'logDC' };
  document.querySelectorAll('.log-panel').forEach(p => p.classList.toggle('active', p.id === panelMap[tab]));
}

let lastD1Len = 0, lastD2Len = 0, lastDCLen = 0, lastRLLen = 0;
function renderLogs() {
  if (d1Logs.length !== lastD1Len) {
    lastD1Len = d1Logs.length;
    const el = document.getElementById('logD1');
    el.innerHTML = d1Logs.slice(0, 60).map(e =>
      '<div class="log-entry' + (e.highlight ? ' highlight' : '') + '">' +
      '<span class="ts">' + e.ts + '</span>' +
      '<span class="tag" style="color:' + REG_COLS[e.region] + '">' + e.tag + '</span>' +
      '<span class="msg">' + e.msg + '</span></div>'
    ).join('');
    document.getElementById('d1Count').textContent = d1Logs.length;
  }
  if (d2Logs.length !== lastD2Len) {
    lastD2Len = d2Logs.length;
    const el = document.getElementById('logD2');
    el.innerHTML = d2Logs.slice(0, 60).map(e =>
      '<div class="log-entry' + (e.highlight ? ' highlight' : '') + '">' +
      '<span class="ts">' + e.ts + '</span>' +
      '<span class="tag" style="color:' + D2_COLORS[e.dIdx] + '">' + e.tag + '</span>' +
      '<span class="msg">' + e.msg + '</span></div>'
    ).join('');
    document.getElementById('d2Count').textContent = d2Logs.length;
  }
  if (rlLogs.length !== lastRLLen) {
    lastRLLen = rlLogs.length;
    const el = document.getElementById('logRL');
    el.innerHTML = rlLogs.slice(0, 60).map(e =>
      '<div class="log-entry' + (e.highlight ? ' rl-highlight' : '') + '">' +
      '<span class="ts">' + e.ts + '</span>' +
      '<span class="tag" style="color:#8b5cf6">' + e.tag + '</span>' +
      '<span class="msg">' + e.msg + '</span></div>'
    ).join('');
    document.getElementById('rlCount').textContent = rlLogs.length;
  }
  if (dcLogs.length !== lastDCLen) {
    lastDCLen = dcLogs.length;
    const el = document.getElementById('logDC');
    el.innerHTML = dcLogs.slice(0, 60).map(e =>
      '<div class="log-entry' + (e.highlight ? ' highlight' : '') + '">' +
      '<span class="ts">' + e.ts + '</span>' +
      '<span class="tag" style="color:#22c55e">' + e.tag + '</span>' +
      '<span class="msg">' + e.msg + '</span></div>'
    ).join('');
    document.getElementById('dcCount').textContent = dcLogs.length;
  }
}

// Phase label
function getPhase() {
  const beaming = d2List.filter(d => d.beamforming).length;
  if (beaming > 0) return 'Drone2 beamforming data to DC (' + dcTotalReceived.toFixed(1) + ' MB received)';
  const collecting = d2List.filter(d => d.collecting).length;
  if (collecting > 0) return 'Drone2 collecting from Drone1s (RL-decided)';
  const relaying = d2List.filter(d => d.status === 'relay').length;
  if (relaying > 0) return 'Drone2 relaying to Data Centre';
  return 'Drone2s in transit (RL-planned route, ' + rlDecisionCount + ' decisions)';
}

// ═══════════════════════════════════════════════════════════════
//  MAIN RENDER LOOP
// ═══════════════════════════════════════════════════════════════
let frameCount = 0;

function frame(ts) {
  const dt = Math.min((ts - lastTs) / 1000, 0.05);
  lastTs = ts;
  if (playing) update(dt);

  ctx.clearRect(0, 0, W, H);
  drawBackground();
  drawGroundGrid();
  drawDCConnections();
  drawRegionCircles();
  drawBeams();
  drawNodes();
  drawDC();
  d1List.forEach(d => drawDrone1(d));
  d2List.forEach((d, i) => drawDrone2(d, i));
  drawD2Links();
  drawBeamforming();

  document.getElementById('phase-badge').textContent = getPhase();
  document.getElementById('time-badge').textContent = 'T ' + fmtTime(simTime);

  frameCount++;
  if (frameCount % 6 === 0) {
    updateUI();
    renderLogs();
  }

  requestAnimationFrame(frame);
}

function togglePlay() {
  playing = !playing;
  document.getElementById('btnPlay').innerHTML = playing ? '&#9646;&#9646; Pause' : '&#9654; Play';
}

requestAnimationFrame(ts => { lastTs = ts; requestAnimationFrame(frame); });
</script>
</body>
</html>"""


# ────────────────────────────────────────────────────────────────
# 3.  Main
# ────────────────────────────────────────────────────────────────

def main():
    print("\n[*] Running Phase-1 UAV simulation (RL-based) ...")
    sim_json = build_sim_json()

    print("[*] Generating 3-D dashboard HTML ...")
    html = html_template(sim_json)

    out_path = os.path.join(os.path.dirname(__file__), 'uav_3d_dashboard.html')
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)

    print(f"[OK] Saved -> {out_path}")
    print(f"     Open this file in your browser to see the RL-driven 3-D dashboard!\n")

    import webbrowser
    webbrowser.open('file:///' + out_path.replace('\\', '/'))


if __name__ == '__main__':
    main()
