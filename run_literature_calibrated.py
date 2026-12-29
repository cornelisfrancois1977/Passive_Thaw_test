import sys
import time
import numpy as np
import renal_cryo_v926 as sim

# ==============================================================================
# Literature-Calibrated Parameters
# ==============================================================================
sim.P.sigma_t = 1.50e6          # Pa: frozen parenchymal fracture threshold
sim.P.sigma_t_vasc = 3.20e6     # Pa: vascular tensile fracture strength (3.2 MPa)
sim.P.T_frac_lo = -150.0        # C: brittle fracture lower bound
sim.P.T_frac_hi = -40.0         # C: brittle frozen-ice core upper bound
sim.P.E_T_points = np.array([-140.0, -80.0, -40.0, -20.0])
sim.P.E_T_values = np.array([800e6, 800e6, 800e6, 170e6])  # 0.8 GPa
sim.P.nu_poisson = 0.25
sim.P.rate_window = 5.0         # s: short early-thaw window
sim.P.min_rate_window = 1.0     # s
sim.P.h_gas = 5000.0            # W/m^2/K
sim.P.dt = 0.01                 # s
sim.OUT_PREFIX = "LIT_CALIB_"

if "--h-gas" in sys.argv:
    sim.P.h_gas = float(sys.argv[sys.argv.index("--h-gas") + 1])
if "--dt" in sys.argv:
    sim.P.dt = float(sys.argv[sys.argv.index("--dt") + 1])

if __name__ == "__main__":
    t0 = time.time()
    is_quick = "--quick" in sys.argv
    n_workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    print(f"=== Running Literature-Calibrated Model (h_gas={sim.P.h_gas:g}, dt={sim.P.dt:g}, workers={n_workers}) ===", flush=True)
    sim._GRID.clear()
    sim.generate_figures_and_table(quick=is_quick, workers=n_workers, include_damage_maps=True)
    print(f"=== Completed in {time.time() - t0:.1f} s ===", flush=True)
