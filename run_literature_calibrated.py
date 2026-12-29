import csv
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


def run_bridge_sweep(workers=4):
    """Run Dirichlet and Robin freeze BCs and evaluate sigma_t_vasc across 0.50-3.20 MPa."""
    thresholds_mpa = (0.50, 1.00, 2.00, 3.20)
    modes = ("passive", "hybrid", "active")
    saved_bc = sim.P.freeze_bc

    rows = [[
        "freeze_bc", "sigma_t_vasc_MPa", "mode", "vessel_mm", "dist_from_surface_mm",
        "ETSS_5s_MPa", "max_rate_5s_C_min", "vasc_exceeded",
        "D_vasc", "D_vasc_unclipped", "D_vasc_saturated",
        "EP_m2", "LI_mL_min", "ETSS_30s_MPa", "LI_30s_mL_min"
    ]]

    results_by_bc = {}
    try:
        for fbc in ("dirichlet", "robin"):
            sim.P.freeze_bc = fbc
            sim._GRID.clear()
            print(f"\n=== Simulating freeze_bc = '{fbc}' ({workers} worker(s)) ===", flush=True)
            jobs = [(m, None) for m in modes]
            res_list = sim._map_jobs(jobs, workers)
            res_map = dict(zip(modes, res_list))
            results_by_bc[fbc] = res_map

            for stv_mpa in thresholds_mpa:
                stv_pa = stv_mpa * 1e6
                for m in modes:
                    for rv in sim.VESSELS:
                        mm = res_map[m]["metrics"][rv]
                        pps5, dv5, dvu5, ep5, li5, _ = sim._trace_row(
                            res_map[m], rv, 5.0, 1.0, stv=stv_pa
                        )
                        pps30, _, _, _, li30, _ = sim._trace_row(
                            res_map[m], rv, 30.0, 30.0, stv=stv_pa
                        )
                        rows.append([
                            fbc, f"{stv_mpa:.2f}", m, f"{rv*1e3:.0f}", f"{mm['dist_from_surface_mm']:.1f}",
                            f"{pps5/1e6:.3f}", f"{mm['max_rewarming_rate_min']:.2f}",
                            "Yes" if pps5 > stv_pa else "No",
                            f"{dv5:.3f}", f"{dvu5:.2f}",
                            "Yes" if dv5 >= 1.0 - 1e-12 else "No",
                            f"{ep5:.2e}", f"{li5:.3e}",
                            f"{pps30/1e6:.3f}", f"{li30:.3e}"
                        ])
    finally:
        sim.P.freeze_bc = saved_bc
        sim._GRID.clear()

    fn = f"{sim.OUT_PREFIX}bridge_table.csv"
    with open(fn, "w", newline="") as f:
        csv.writer(f).writerows(rows)

    print("\n=== BRIDGE TABLE (5 mm VESSEL SUMMARY) ===")
    print("freeze_bc | sigma_t_vasc | mode    | ETSS_5s (MPa) | D_vasc | Saturated | LI_5s (mL/min)")
    for r in rows[1:]:
        if r[3] == "5":
            print(f"{r[0]:9s} | {r[1]:12s} | {r[2]:7s} | {r[5]:13s} | {r[8]:6s} | {r[10]:9s} | {r[12]}")
    print(f"\n[done] Saved {fn}")
    return results_by_bc


if __name__ == "__main__":
    t0 = time.time()
    is_quick = "--quick" in sys.argv
    n_workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    print(f"=== Running Literature-Calibrated Bridge Suite (h_gas={sim.P.h_gas:g}, dt={sim.P.dt:g}, workers={n_workers}) ===", flush=True)

    # 1. Generate standard calibrated figures, Table 2, and manuscript text (Dirichlet baseline)
    sim._GRID.clear()
    sim.generate_figures_and_table(quick=is_quick, workers=n_workers, include_damage_maps=True)

    # 2. Run combined Dirichlet + Robin bridge table across 0.50, 1.00, 2.00, 3.20 MPa
    run_bridge_sweep(workers=n_workers)

    print(f"=== All tasks completed in {time.time() - t0:.1f} s ===", flush=True)
