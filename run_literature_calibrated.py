import numpy as np
import renal_cryo_v926 as sim

# ==============================================================================
# Literature-Calibrated Parameters (from uploaded papers)
# ==============================================================================
# 1. Fracture thresholds: Solanki & Rabin (2021) & Vispute & Rabin (2026)
#    report 3.2 MPa tensile fracture strength (and ~1.0-3.2 MPa hazardous range).
sim.P.sigma_t = 1.50e6          # Pa: frozen parenchymal fracture threshold
sim.P.sigma_t_vasc = 3.20e6     # Pa: vascular tensile fracture strength (3.2 MPa)

# 2. Brittle fracture temperature window: Muller-Schweinitzer (2009) reports
#    arterial fractures occur when traversing -150 C to -100 C rapidly.
#    Solanki & Rabin (2021) note stress relaxation occurs above -90 C.
sim.P.T_frac_lo = -150.0        # C
sim.P.T_frac_hi = -90.0         # C

# 3. Young's modulus & Poisson's ratio: Solanki & Rabin (2021) Table 1
sim.P.E_T_points = np.array([-140.0, -110.0, -90.0, -40.0])
sim.P.E_T_values = np.array([800e6, 800e6, 400e6, 170e6])  # 0.8 GPa in brittle regime
sim.P.nu_poisson = 0.25

# 4. Early-thaw rate window: Vispute & Rabin (2026) show thermal-shock spikes
#    occur within < 1 min of sudden warming; evaluate over a 5 s window from 1 s.
sim.P.rate_window = 5.0         # s
sim.P.min_rate_window = 1.0     # s

# 5. Internal probe convective heat-transfer coefficient: Etheridge et al. (2013)
#    report 17,400 - 20,000 W/m^2/K for impinging gas jets inside a 1.5 mm probe.
#    Note: Explicit stability requires h*dt*(A/V)max/(rho*c) <= 0.2.
#    At dt = 0.002 s, h_gas up to ~15,000 W/m^2/K is numerically stable.
sim.P.h_gas = 15000.0           # W/m^2/K (impinging gas jet regime)
sim.P.dt = 0.002                # s (reduced dt for explicit stability at high h_gas)

sim.OUT_PREFIX = "LIT_CALIB_"

if __name__ == "__main__":
    print("=== Running Literature-Calibrated Renal Cryoablation Model ===")
    sim._GRID.clear()
    sim.generate_figures_and_table(quick=False, workers=4, include_damage_maps=True)
    sim.export_early_thaw_traces({
        m: sim.run_protocol(m, record_early_traces=True, record_midplane=True)
        for m in ("passive", "hybrid", "active")
    })
