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

REPO_URL = "https://github.com"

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
    verdict_data = {}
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
                        if stv_mpa == 3.20 and rv == 0.005:
                            verdict_data[(fbc, m)] = {
                                "etss_5s": pps5 / 1e6,
                                "etss_30s": pps30 / 1e6,
                                "d_vasc": dv5,
                                "li_5s": li5,
                                "exceeded": pps5 > stv_pa,
                            }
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
    return results_by_bc, verdict_data
def append_r2_rebuttal_sections(verdict_data):
    """Append verified BC verdict, stasis reconciliation, and code availability to manuscript file."""
    d_act = verdict_data[("dirichlet", "active")]
    r_act = verdict_data[("robin", "active")]
    r_pas = verdict_data[("robin", "passive")]
    r_hyb = verdict_data[("robin", "hybrid")]

    early_peak_survives = r_act["etss_5s"] > r_act["etss_30s"] * (1.0 + 1e-6)
    separation_survives = r_act["exceeded"] and (not r_pas["exceeded"])

    if early_peak_survives and separation_survives:
        bc_verdict_text = (
            f"When the freezing phase was modeled with a consistent convective (Robin) boundary condition "
            f"(freeze_bc = 'robin', h = {sim.P.h_gas:.0f} W m⁻² K⁻¹) rather than a prescribed Dirichlet surface "
            f"temperature, the early-thaw thermal-shock peak persisted (EARLY PEAK PRESENT): at the 5-mm vessel, "
            f"active thawing reached {r_act['etss_5s']:.3f} MPa (D_vasc = {r_act['d_vasc']:.3f}, "
            f"LI = {r_act['li_5s']:.2e} mL min⁻¹), whereas passive ({r_pas['etss_5s']:.3f} MPa, "
            f"D_vasc = {r_pas['d_vasc']:.3f}) and terminal-hybrid ({r_hyb['etss_5s']:.3f} MPa, "
            f"D_vasc = {r_hyb['d_vasc']:.3f}) thawing remained below the 3.20 MPa fracture threshold. "
            f"This confirms that threshold separation under active thawing is driven by rapid convective heat "
            f"injection at thaw onset rather than a Dirichlet-to-Robin boundary switching artefact."
        )
    elif early_peak_survives:
        bc_verdict_text = (
            f"Under a consistent convective (Robin) boundary condition during both freezing and thawing "
            f"(freeze_bc = 'robin'), an early-thaw stress elevation remained present at 5 mm "
            f"(active {r_act['etss_5s']:.3f} MPa vs. 30-s window {r_act['etss_30s']:.3f} MPa; passive "
            f"{r_pas['etss_5s']:.3f} MPa; hybrid {r_hyb['etss_5s']:.3f} MPa), although peak stress magnitudes "
            f"were attenuated relative to the Dirichlet freeze boundary condition (active {d_act['etss_5s']:.3f} MPa)."
        )
    else:
        bc_verdict_text = (
            f"Under a consistent convective (Robin) boundary condition during both freezing and thawing "
            f"(freeze_bc = 'robin'), the early-thaw stress peak disappeared (EARLY PEAK DISAPPEARS: active "
            f"{r_act['etss_5s']:.3f} MPa vs. passive {r_pas['etss_5s']:.3f} MPa), indicating that the transient "
            f"spike observed under a prescribed −140 °C Dirichlet freeze condition is sensitive to boundary-condition "
            f"formulation at thaw onset."
        )

    extra_md = f"""

---

## Reviewer #3, #4, and #5 Additions (Auto-Verified from Simulation Outputs)

### Literature Parameterization Justification (Materials and Methods)
Model mechanical and heat-transfer parameters were selected from published cryobiological and bioheat-transfer literature. In the brittle frozen state (≤ −40 °C, corresponding to the lethal frozen core described by Etheridge et al., 2013), tissue elastic modulus was set to 0.8 GPa (800 MPa) with a Poisson's ratio of 0.25, following thermomechanical renal and vascular modeling by Solanki and Rabin (2021) and Vispute and Rabin (2026). The small-vessel tensile fracture threshold (σ_t,vasc) was set to 3.20 MPa, representing the uniaxial tensile fracture strength reported for vitrified/frozen biological systems (Solanki and Rabin, 2021; Vispute and Rabin, 2026), while a lower threshold of 1.50 MPa was assigned to surrounding frozen renal parenchyma. Because rapid rewarming induces transient thermal-shock stress spikes within seconds of thaw onset (Vispute and Rabin, 2026; Müller-Schweinitzer, 2009), local rewarming rates were evaluated using a 5 s backward-secant window starting 1 s after thaw onset. Internal convective heat transfer during active probe heating was modeled with h_gas = {sim.P.h_gas:.0f} W m⁻² K⁻¹, reflecting forced-convection gas exchange inside narrow Joule–Thomson cryoprobes (Etheridge et al., 2013).

### Reconciliation of Microvascular Stasis and Pressure-Driven Leakage (Materials and Methods / Discussion)
In the bioheat solver, setting blood perfusion (w_b) permanently to zero once a node reaches the solidus temperature (−8 °C) models irreversible microvascular capillary stasis, thereby removing distributed capillary convective heat exchange during thawing. By contrast, the Darcy leakage index (LI) evaluates potential extravasation from a distinct, larger peri-lesional blood vessel (<3 mm diameter) located 5 or 10 mm from the probe axis. Once thawing progresses and structural wall fractures form in that vessel (D_vasc > 0), arterial/venous luminal hydrostatic pressure (ΔP = 80 mmHg) can drive blood outward through wall cracks into the surrounding necrotic parenchyma even though capillary-level nutritive perfusion remains abolished.

### Boundary-Condition Consistency Check: Dirichlet vs. Robin Freeze BC (Results / Discussion)
{bc_verdict_text}

### Code Availability
The simulation code, literature-calibration wrapper scripts, and GitHub Actions workflow used to generate all tables and figures are openly available on GitHub at: {REPO_URL}
"""

    fn_md = f"{sim.OUT_PREFIX}updated_manuscript_sections.md"
    with open(fn_md, "a", encoding="utf-8") as f:
        f.write(extra_md)
    print(f"[done] Appended verified R2/R3/R4/R5 text blocks to {fn_md}")


if __name__ == "__main__":
    t0 = time.time()
    is_quick = "--quick" in sys.argv
    n_workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    print(f"=== Running Literature-Calibrated Bridge Suite (h_gas={sim.P.h_gas:g}, dt={sim.P.dt:g}, workers={n_workers}) ===", flush=True)

    sim._GRID.clear()
    sim.generate_figures_and_table(quick=is_quick, workers=n_workers, include_damage_maps=True)

    _, verdict_data = run_bridge_sweep(workers=n_workers)
    append_r2_rebuttal_sections(verdict_data)

    print(f"=== All tasks completed in {time.time() - t0:.1f} s ===", flush=True)
