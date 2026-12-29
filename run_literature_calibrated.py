import time
import numpy as np
import renal_cryo_v925 as sim

# 1. Fracture thresholds: Solanki & Rabin (2021) & Vispute & Rabin (2026)
sim.P.sigma_t = 1.50e6          # Pa: frozen parenchymal fracture threshold
sim.P.sigma_t_vasc = 3.20e6     # Pa: vascular tensile fracture strength (3.2 MPa)

# 2. Brittle frozen-ice core window: Etheridge et al. (2013) (-40 C core isotherm)
sim.P.T_frac_lo = -150.0        # C
sim.P.T_frac_hi = -40.0         # C (5 mm vessel freezes to ~-50 to -65 C)

# 3. Young's modulus & Poisson's ratio: Solanki & Rabin (2021) Table 1
sim.P.E_T_points = np.array([-140.0, -80.0, -40.0, -20.0])
sim.P.E_T_values = np.array([800e6, 800e6, 800e6, 170e6])  # 0.8 GPa in frozen solid
sim.P.nu_poisson = 0.25

# 4. Early-thaw rate window: Vispute & Rabin (2026)
sim.P.rate_window = 5.0         # s
sim.P.min_rate_window = 1.0     # s

# 5. Forced-convection probe heating: Etheridge et al. (2013)
sim.P.h_gas = 5000.0            # W/m^2/K
sim.P.dt = 0.01                 # s
sim.OUT_PREFIX = "LIT_CALIB_"

if __name__ == "__main__":
    t0 = time.time()
    print("=== Running Literature-Calibrated Model (T_frac_hi = -40 C) ===", flush=True)
    sim._GRID.clear()
    sim.check_setup()

    results = {}
    for mode in ("passive", "hybrid", "active"):
        ts = time.time()
        print(f"[start] {mode} (37.5 min protocol)...", flush=True)
        results[mode] = sim.run_protocol(mode)
        print(f"[done]  {mode} finished in {time.time() - ts:.1f} s", flush=True)

    seepage_floor = (sim.P.k0 * sim.P.vessel_area * sim.P.dP) / (sim.P.mu_blood * sim.P.L_char) * 60.0 * 1e6
    sim.write_updated_manuscript_text(results, seepage_floor)
    sim.export_thaw_zero_diagnostics(results)

    print("\n=== TABLE 2 OUTPUTS (LITERATURE CALIBRATED) ===")
    for k in ("pps_max", "shock_max", "peak_phase", "peak_time", "peak_T", "max_rewarming_rate_min", "D_vasc_max", "LI"):
        p5 = results["passive"]["metrics"][0.005][k]
        a5 = results["active"]["metrics"][0.005][k]
        h5 = results["hybrid"]["metrics"][0.005][k]
        print(f"{k:24s} | Passive 5mm: {p5} | Hybrid 5mm: {h5} | Active 5mm: {a5}")
    print(f"\nTotal runtime: {time.time() - t0:.1f} s")
