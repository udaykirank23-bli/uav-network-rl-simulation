"""
test_rl_dashboard.py
Test script to verify RL-based 3D dashboard generation
"""

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

print("=" * 70)
print("  RL-BASED 3D DASHBOARD GENERATION TEST")
print("=" * 70)

try:
    print("\n[1/3] Importing modules ...")
    from generate_3d_dashboard import build_sim_json
    print("  [OK] Imports successful")
    
    print("\n[2/3] Building RL simulation JSON ...")
    sim_json = build_sim_json()
    print("  [OK] JSON generated")
    
    print("\n[3/3] Validating JSON output ...")
    import json
    data = json.loads(sim_json)
    print(f"  [OK] Valid JSON with {len(data['regions'])} regions")
    
    # Print region summary
    for region in data['regions']:
        print(f"\n  Region {region['region']}:")
        print(f"    - RL sequence: {region['rl_sequence']}")
        print(f"    - RL speeds:   {region['rl_speeds']}")
        print(f"    - RL energy:   {region['rl_energy_kJ']} kJ")
        print(f"    - D2 energy:   {region['d2_energy_kJ']} kJ")
        print(f"    - RL success:  {region['rl_success']}")
        print(f"    - Nodes:       {region['nodes_served']}")
        print(f"    - Reliability: {region['reliability']}")
    
    print(f"\n  RL model available: {data['rl_model']}")
    
    print("\n" + "=" * 70)
    print("  [OK] ALL TESTS PASSED")
    print("=" * 70 + "\n")

except Exception as e:
    print(f"\n[FAIL] Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
