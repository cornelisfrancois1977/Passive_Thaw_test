import math
from pathlib import Path
"""
Renal cryoablation axisymmetric bioheat / phase-change / thermal-shock model
Renal cryoablation passive-thaw simulation v9.26 (R2 reporting additions; solver physics unchanged from v9.25).
Changes over v9.25:
  - vascular sigma_t sweep now includes 0.05 MPa
  - unclipped parenchymal damage and saturation flags in Table 2 and sweep CSVs
  - BC comparison reports 30 s and 1 s analyses and an explicit early-thaw verdict
  - passive thermal histories exported; max rate and brittle-range dwell time in protocol sweeps
  - convergence reports parenchymal/unclipped damage; output name carries the rate window
  - analytical cylinder stress also reported at the 5 and 10 mm radii
  - manuscript text states saturation, probe-diameter and ETSS scaling limitations
Changes over v9.24:
  - Figure 3 spatial damage maps disabled by default (opt-in via --damage-maps) and audited
    with check_damage_map_consistency() (PASS/FAIL vs Table 2 at 5 mm and 10 mm nodes).
  - Explicit thaw-phase 0 C crossing diagnostics (thaw_zero_diagnostics.csv), flagging any
    node with dist_from_surface_mm > 5.0 mm exceeding 0 C during thaw as SUSPECT_ABOVE_0C.
  - Freeze-side ultrasonic-gel isotherm calibration routine (--calibrate-isotherms [csv])
    comparing simulated 0 / -20 / -40 C ice-ball widths and LIR against published targets
    (Cornelis et al. 2025 CVIR Oncol 1:3 Table 1). Gel widths calibrate freeze-side geometry
    only and do NOT validate in vivo thaw-phase thermometry. sensitivity tables report primary AND early analyses, same phase-change curve in
post-processing and solver, --rate-window, protocol sweeps (h, tau, hybrid window, passive model, BC),
wall-sampled vessel heat sink, insulated model also applied to hybrid's passive segment, Figure 1,
vascular damage map, frozen-region cylinder stress. R2 reviewer additions: consistent Robin-in-freeze BC option (--freeze-bc robin),
unpowered shaft / insulated passive-thaw comparators (--passive-model), 0-60 s early-thaw traces
(--early-traces), memory-safe convergence ring buffer, analytical long-cylinder thermal-stress
cross-check, unclipped damage/saturation reporting, probe-surface distance (3.5/8.5 mm),
full mechanical sensitivity tables (--sensitivity-tables), and paired Monte Carlo / LHS UQ (--mc N).
Based on v9.22 (v9.16 + convective (Robin) probe-heating boundary instead of a prescribed
temperature ramp, frozen-tissue k_f = 2.1 W/m/K, enlarged domain.

Probe boundary conditions
  freeze : probe surface held at -140 C (Dirichlet), as before.
  active : from thaw onset the probe surface exchanges heat with an internal gas at +60 C,
           q'' = h (T_gas - T_surface). The boundary can only add heat while T_surface < T_gas,
           so it cannot act as a heat sink colder than the surrounding ice, and no ramp rate is tuned.
  passive: cryogen flow stops at thaw onset; surface stays convectively coupled (h_gas) to an internal
           gas relaxing toward Ta with time constant tau_probe (tau_probe = 0 releases it instantaneously).
  hybrid : passive, then the same convective heating during the final t_hybrid_active seconds.
  Heating is applied per exposed face of each probe-surface cell (radial face: A/V = 1/dr; tip faces: 1/dz),
  so tip and corner cells receive the correct flux per unit area.
h (P.h_gas) is the single assumed heating parameter; Figure 4 sweeps it. No protocol ordering is imposed:
check_rate_ordering reports it and never forces it.

Passive/residual probe cooling: when cryogen flow stops, the probe is NOT released instantaneously. Its surface
stays convectively coupled (h_gas) to an internal gas that relaxes from T_probe_freeze toward Ta with time
constant tau_probe (assumed, P.tau_probe; tau_probe = 0 recovers the old instantaneous release). Hybrid uses the
same relaxation until its terminal heating window.

Vascular stasis: any tissue node that reaches T_sol (-8 C) is flagged (has_frozen) and its perfusion is
permanently zero afterwards, even after rewarming above 0 C. Only never-frozen tissue perfuses (T > 0 C).
Whether the 5 and 10 mm vessels stay below 0 C during thaw is REPORTED (Table 2, a [check] line, --thaw-scan);
it is never forced by the code.

Run:
    python renal_cryo_v924.py --quick --noshow [--workers 2]
    python renal_cryo_v924.py --noshow [--workers 2]
    python renal_cryo_v924.py --selfcheck          # seconds: operator conservation + BC/bounds checks
    python renal_cryo_v924.py --convergence [mode]  # dt and grid convergence (slow; optional)
    python renal_cryo_v924.py --smoke --noshow --quick   # reduced durations, files prefixed SMOKE_, NOT results
    Optional protocol variants (defaults shown in the P class):
    --h-gas VALUE           probe-gas heat-transfer coefficient, W/m2/K (default 1000)
    --hybrid-window SECONDS terminal active-heating interval for hybrid thaw (default 300)
    --t-gas VALUE           internal heating-gas temperature, C (default 60)
    --tau-probe SECONDS     residual probe-cooling time constant in passive/hybrid thaw (default 120; 0 = instant release)
    --min-rate-window SEC   earliest elapsed thaw time at which shock rate is evaluated (default 30 = rate_window)
    --thaw-scan             scan h_gas; report max vessel T during thaw for active/hybrid (+ passive reference)
"""

import csv
import sys
import numpy as np
import matplotlib

if "--noshow" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


class P:
    # Domain and grid
    R_max, Z_max, nr, nz = 0.060, 0.060, 120, 120   # same ~0.5 x 1.0 mm cells; bath farther from the ice ball
    dt = 0.01
    r_probe, probe_half_len = 0.0015, 0.015
    vessel_z = 0.003

    # Steel probe: retained in every protocol, including active heating
    k_steel, rho_steel, c_steel = 16.0, 8000.0, 500.0

    # Tissue thermal properties
    rho_u, rho_f = 1050.0, 920.0
    c_u, c_f = 3600.0, 1800.0
    k_u, k_f = 0.5, 2.1   # frozen soft tissue ~2.0-2.3 W/m/K
    L = 300e3
    T_liq, T_sol = -1.0, -8.0

    # Zero perfusion until T > 0 C, and permanently zero in any node that has reached T_sol (microvascular stasis);
    # physiological renal perfusion above 0 C applies only to tissue that has never frozen
    w_b, rho_b, c_b = 0.02, 1050.0, 3600.0
    Ta = 37.0

    # Probe temperatures and rewarming protocol
    T_probe_freeze = -140.0
    T_probe_active = 60.0
    h_gas = 1000.0            # W/m^2/K; ASSUMED probe-gas heat-transfer coefficient during active heating (swept in Fig. 4)

    # Double freeze-thaw protocol: 10 / 10 / 10 / 7.5 minutes
    t_freeze, t_thaw, t_freeze2, t_thaw2 = 600.0, 600.0, 600.0, 450.0
    t_hybrid_active = 300.0  # terminal active-heating interval in each thaw (protocol choice; --hybrid-window)

    # Thermal-shock / mechanical model
    E_T_points = np.array([-120.0, -80.0, -40.0, -20.0])
    E_T_values = np.array([1500e6, 2500e6, 170e6, 200e6])
    E_pc, eps_pc, pc_stress_frac = 200e6, 0.09, 0.001
    L_ref = 0.010
    T_frac_hi, T_frac_lo = -40.0, -160.0
    rate_window = 30.0
    min_rate_window = 30.0  # s; = rate_window: shock rate is evaluated only after a full window (hides the first 30 s of each
                            #    thaw from the ETSS; the excluded early rate is reported separately as max_rate_early_min)
    tau_probe = 120.0       # s; ASSUMED time constant of residual probe cooling after cryogen flow stops (passive/hybrid)
    chi_cool, chi_warm = 0.0, 1.0

    # Strength thresholds
    sigma_t_unfrozen = 0.0395e6
    sigma_t = 0.25e6               # assumed frozen parenchymal threshold (He & Bischof 2005; Rabin et al. 1996)
    sigma_t_vasc = 0.50e6          # assumed small-vessel (<3 mm) vascular threshold

    # Darcy leakage
    k0, kmax = 1e-18, 1e-12
    mu_blood = 3.5e-3
    dP = 80 * 133.322
    L_char = 0.004
    vessel_radius = 0.00075
    vessel_area = np.pi * vessel_radius**2

    # R2 reviewer-requested options (defaults preserve v9.22 baseline)
    freeze_bc = "dirichlet"          # "dirichlet" (v9.22 baseline) | "robin" (consistent BC across freeze & thaw)
    passive_model = "gas_relax"      # "gas_relax" (v9.22 baseline) | "shaft_cond" | "insulated"
    nu_poisson = 0.45                # Poisson ratio for analytical long-cylinder thermal-stress cross-check
    early_trace_s = 60.0             # s; duration of early-thaw high-resolution trace export
    early_trace_dt = 0.2             # s; sampling interval for early-thaw traces
    vessel_heatsink = False          # sensitivity: hold the vessel lumen at Ta (upper-bound heat sink; a ring in 2D axisymmetry)
    sample_wall = False              # sample the probe-side wall node instead of the vessel-centre node
    hybrid_only_final = False        # hybrid active heating only at the end of the final thaw (probe release)
    D_exponent = 1.5                 # damage-law exponent
    perm_law = "log"                 # "log" (baseline) | "linear" damage-permeability interpolation
    sigma_t_sweep_mpa = (0.05, 0.25, 0.50, 1.00, 2.00)
    D_exponent_sweep = (1.0, 1.5, 3.0)
    sigma_t_vasc_sweep_mpa = (0.05, 0.25, 0.50, 0.75, 1.00, 2.00)
    rate_window_sweep_s = (1.0, 2.0, 5.0, 10.0, 30.0)
    T_frac_hi_sweep_C = (-20.0, -40.0, -60.0, -100.0)
    L_ref_sweep_m = (0.005, 0.010, 0.015)
    E_scale_sweep = (0.5, 1.0, 1.5)
    kmax_sweep = (1e-14, 1e-12, 1e-10)


# Qualitative experimental thaw reference (Littrup et al., JVIR 2009 phantom study)
PAPER_THAW_REFERENCE = {
    "source": "Littrup et al., Lethal Isotherms of Cryoablation in a Phantom Study (JVIR 2009)",
    "use": "qualitative comparison of spatially varying thaw trajectories",
    "numeric_digitization_performed": False,
    "simulation_protocol_is_unchanged": True,
}

# Published phantom benchmarks transcribed from Littrup et al. (2009) tables.
PAPER_39C_15MIN = {
    "1.7mm": {
        1: {"total_diameter_cm": 3.1, "lethal_diameter_cm": 1.1, "lethal_area_percent": 12},
        2: {"total_diameter_cm": 4.6, "lethal_diameter_cm": 2.4, "lethal_area_percent": 25},
        3: {"total_diameter_cm": 5.4, "lethal_diameter_cm": 3.6, "lethal_area_percent": 44},
        4: {"total_diameter_cm": 6.1, "lethal_diameter_cm": 4.4, "lethal_area_percent": 52},
    },
    "2.4mm": {
        1: {"total_diameter_cm": 3.4, "lethal_diameter_cm": 1.2, "lethal_area_percent": 13},
        2: {"total_diameter_cm": 4.8, "lethal_diameter_cm": 3.3, "lethal_area_percent": 46},
        3: {"total_diameter_cm": 5.7, "lethal_diameter_cm": 4.1, "lethal_area_percent": 51},
        4: {"total_diameter_cm": 6.6, "lethal_diameter_cm": 4.9, "lethal_area_percent": 56},
    },
}

PAPER_LETHAL_AREA_TIME_CM2 = {
    "2x1.7mm": {5: 1.0, 10: 2.5, 15: 4.1},
    "2x2.4mm": {5: 1.1, 10: 5.6, 15: 8.1},
    "3x1.7mm": {5: 1.3, 10: 7.0, 15: 9.9},
    "3x2.4mm": {5: 3.4, 10: 9.0, 15: 13.0},
}

PAPER_EXPERIMENTAL_PROTOCOL = {
    "phantom_baseline_temperatures_C": [6.0, 24.0, 39.0],
    "thermocouple_distances_cm": [0.5, 1.0, 1.5],
    "first_freeze_min": 15.0,
    "passive_thaw_min": 5.0,
    "second_freeze_min": 10.0,
    "second_passive_thaw_min": 5.0,
    "lethal_isotherm_C": -30.0,
}


ALPHA_F = P.k_f / (P.rho_f * P.c_f)
PHASE_NAMES = ("Freeze 1", "Thaw 1", "Freeze 2", "Final thaw")
VESSELS = (0.005, 0.010)
REC_EVERY = 20
_GRID = {}
SMOKE = False
OUT_PREFIX = ""


def _steps(t_thaw2=None):
    t2 = P.t_thaw2 if t_thaw2 is None else float(t_thaw2)
    n1 = round(P.t_freeze / P.dt)
    n2 = n1 + round(P.t_thaw / P.dt)
    n3 = n2 + round(P.t_freeze2 / P.dt)
    n4 = n3 + round(t2 / P.dt)
    return int(n1), int(n2), int(n3), int(n4)


def E_of_T(T):
    return np.interp(T, P.E_T_points, P.E_T_values)


def kv_of_T(T, E_scale=1.0, L_ref=None):
    lr = P.L_ref if L_ref is None else L_ref
    return E_scale * E_of_T(T) * 6.0e-5 * lr**2 / ALPHA_F


def props(T, has_frozen=None):
    """Smooth cosine phase transition; perfusion only where T > 0 C and the node has never frozen."""
    s = np.clip((T - P.T_sol) / (P.T_liq - P.T_sol), 0.0, 1.0)
    liquid = 0.5 * (1.0 - np.cos(np.pi * s))
    dliquid = np.where(
        (T > P.T_sol) & (T < P.T_liq),
        0.5 * np.pi * np.sin(np.pi * s) / (P.T_liq - P.T_sol),
        0.0
    )
    rho = P.rho_f + (P.rho_u - P.rho_f) * liquid
    cp = P.c_f + (P.c_u - P.c_f) * liquid
    k = P.k_f + (P.k_u - P.k_f) * liquid
    ceff = cp + P.L * dliquid
    perfusing = T > 0.0
    if has_frozen is not None:
        perfusing = perfusing & ~has_frozen    # irreversible stasis: frozen-once tissue never re-perfuses
    perf = np.where(perfusing, P.w_b, 0.0)
    return rho, ceff, k, perf, liquid


def _grid():
    if not _GRID:
        r = np.linspace(0.0, P.R_max, P.nr)
        z = np.linspace(-P.Z_max, P.Z_max, P.nz)
        dr = float(r[1] - r[0])
        dz = float(z[1] - z[0])
        R = r[None, :]
        mask = ((np.abs(z)[:, None] < P.probe_half_len - 1e-9) &
                (r[None, :] < P.r_probe - 1e-9))
        m = mask
        up = np.zeros_like(m); up[1:] = m[:-1]
        dn = np.zeros_like(m); dn[:-1] = m[1:]
        rt = np.zeros_like(m); rt[:, :-1] = m[:, 1:]
        lf = np.zeros_like(m); lf[:, 1:] = m[:, :-1]; lf[:, 0] = m[:, 0]  # axis is a symmetry plane
        surface = m & ~(up & dn & rt & lf)
        # area/volume of the exposed faces of each probe cell (rt/up/dn are neighbour-in-mask flags)
        geom = (m & ~rt).astype(float) / dr + (m & ~up).astype(float) / dz + (m & ~dn).astype(float) / dz
        idx, lumen = {}, np.zeros_like(mask)
        iz_v = int(np.argmin(abs(z - P.vessel_z)))
        for rv in VESSELS:
            ring = np.hypot(r[None, :] - rv, z[:, None] - P.vessel_z) <= P.vessel_radius
            ring[iz_v, int(np.argmin(abs(r - rv)))] = True
            lumen |= ring
            ir = int(np.argmin(abs(r - rv)))
            if P.sample_wall:
                ir = int(np.flatnonzero(ring[iz_v])[0]) - 1     # first node outside the lumen, probe side
            idx[rv] = (iz_v, ir)
        _GRID.update(
            r=r, z=z, dr=dr, dz=dz, R=R, lumen=lumen,
            mask=mask, surface=surface, heat_geom=geom,
            idx=idx
        )
    return _GRID


def _heat_step_factor(h):
    """Explicit-stability factor of the convective probe heating: h*dt*(A/V)max/(rho*c) (must stay <= 0.2)."""
    g = _grid()
    return float(h * P.dt * g["heat_geom"].max() / (P.rho_steel * P.c_steel))


def check_setup():
    g = _grid()
    alpha_max = max(
        P.k_f / (P.rho_f * P.c_f),
        P.k_u / (P.rho_u * P.c_u),
        P.k_steel / (P.rho_steel * P.c_steel)
    )
    dt_lim = 1.0 / (2.0 * alpha_max * (2.0 / g["dr"]**2 + 1.0 / g["dz"]**2))  # axis-node (4/dr^2) criterion
    if P.dt > 0.8 * dt_lim:  # 20% safety margin
        raise ValueError(f"Explicit dt={P.dt:g} s exceeds stability limit {dt_lim:g} s.")
    robin = _heat_step_factor(P.h_gas)
    if robin > 0.2:
        raise ValueError(f"Probe heating step factor h*dt*(A/V)max/(rho*c) = {robin:.3f} exceeds 0.2; reduce h_gas or dt.")
    print(f"[setup] stability limit: {dt_lim:.4g} s; using dt={P.dt:g} s; probe heating step factor {robin:.3f}")
    r_eff = float(g["r"][g["mask"].any(axis=0)].max()) + 0.5 * g["dr"]
    print(f"[setup] effective probe radius on this grid: {r_eff*1e3:.3f} mm (nominal {P.r_probe*1e3:.2f} mm)")
    for rv in VESSELS:
        iz, ir = g["idx"][rv]
        print(f"[setup] vessel {rv*1e3:.0f} mm sampled at node r={g['r'][ir]*1e3:.2f} mm, z={g['z'][iz]*1e3:.2f} mm "
              f"(nominal r={rv*1e3:.2f} mm, z={P.vessel_z*1e3:.2f} mm)")


def _harmonic(a, b):
    return 2.0 * a * b / np.maximum(a + b, 1e-30)


def _conservative_diffusion(T, k, dr, dz):
    nz, nr = T.shape
    out = np.zeros_like(T)

    k_rf = _harmonic(k[:, :-1], k[:, 1:])
    grad_rf = (T[:, 1:] - T[:, :-1]) / dr
    r_face = (np.arange(nr - 1, dtype=float) + 0.5) * dr
    flux_rf = k_rf * grad_rf

    radial = np.zeros_like(T)
    radial[:, 1:-1] = (
        r_face[1:][None, :] * flux_rf[:, 1:] -
        r_face[:-1][None, :] * flux_rf[:, :-1]
    ) / (np.maximum(np.arange(1, nr - 1)[None, :] * dr, dr / 2.0) * dr)
    radial[:, 0] = 4.0 * k_rf[:, 0] * (T[:, 1] - T[:, 0]) / dr**2  # axis: lap = 2*T_rr = 4(T1-T0)/dr^2
    out += radial

    k_zf = _harmonic(k[:-1, :], k[1:, :])
    flux_zf = k_zf * (T[1:, :] - T[:-1, :]) / dz
    axial = np.zeros_like(T)
    axial[1:-1, :] = (flux_zf[1:, :] - flux_zf[:-1, :]) / dz
    out += axial
    return out


def _probe_temperature(mode, in_freeze):
    """Dirichlet probe-surface temperature during freezing when freeze_bc == 'dirichlet'; else None."""
    if mode not in ("active", "hybrid", "passive"):
        raise ValueError(f"Unknown rewarming protocol: {mode}")
    if P.freeze_bc == "robin":
        return None
    return P.T_probe_freeze if in_freeze else None


def _passive_gas_temperature(t_since):
    """Residual-cold model or unpowered/insulated passive comparator."""
    if P.passive_model in ("shaft_cond", "insulated"):
        return None
    if P.tau_probe <= 0.0:
        return None
    return P.Ta + (P.T_probe_freeze - P.Ta) * float(np.exp(-t_since / P.tau_probe))


def _gas_temperature(mode, in_thaw, t_since, duration):
    """Gas temperature acting on the probe surface (Robin coupling), or None."""
    if mode not in ("active", "hybrid", "passive"):
        raise ValueError(f"Unknown rewarming protocol: {mode}")
    if not in_thaw:
        return P.T_probe_freeze if P.freeze_bc == "robin" else None
    if mode == "active":
        return P.T_probe_active
    if mode == "hybrid" and t_since >= max(0.0, duration - P.t_hybrid_active) - 1e-9:
        return P.T_probe_active
    return _passive_gas_temperature(t_since)


def _compute_stress_and_damage(T, dT_dt_s, liquid=None):
    """Compute phase-change preload, thermal shock stress, and scalar damage indices."""
    if liquid is None:
        _, _, _, _, liquid = props(T)
    frozen_frac = 1.0 - liquid

    sigma_pc = (P.pc_stress_frac * P.E_pc * P.eps_pc) * frozen_frac
    in_brittle = (T >= P.T_frac_lo) & (T <= P.T_frac_hi)
    rate_eff = np.where(dT_dt_s > 0.0, P.chi_warm * dT_dt_s, P.chi_cool * np.abs(dT_dt_s))
    sigma_shock = np.where(in_brittle, kv_of_T(T) * rate_eff * frozen_frac, 0.0)
    pps = sigma_pc + sigma_shock

    D_par = np.clip(np.maximum((pps - P.sigma_t) / P.sigma_t, 0.0) ** P.D_exponent, 0.0, 1.0)
    D_vasc = np.clip(np.maximum((pps - P.sigma_t_vasc) / P.sigma_t_vasc, 0.0) ** P.D_exponent, 0.0, 1.0)
    return pps, sigma_shock, D_par, D_vasc


def _permeability(D, k0, kmax):
    return k0 + D * (kmax - k0) if P.perm_law == "linear" else k0 * ((kmax / k0) ** D)


def run_protocol(mode, h_gas=None, t_thaw2=None, fast_sweep=False, vessel_only_ring=False, record_early_traces=False, record_midplane=False):
    """Run full double freeze-thaw simulation for a given protocol.

    Time-level convention: the state T^j lives at t = j*dt. Freezing Dirichlet values are imposed on the
    level just produced. Convective probe heating is a source term on the probe-surface nodes, evaluated
    with the gas temperature of the step that starts at level j.

    fast_sweep=True skips stress/damage evaluation during freeze phases. D_par, D_vasc and LI are
    unchanged when the phase-change preload is below both thresholds (checked here); other stress
    metrics from such runs must not be reported.
    """
    h = P.h_gas if h_gas is None else float(h_gas)
    g = _grid()
    dr, dz, mask, surface = g["dr"], g["dz"], g["mask"], g["surface"]
    heat_geom = g["heat_geom"]
    if _heat_step_factor(h) > 0.2:
        raise ValueError(f"h_gas = {h:g} W/m2/K is too large for dt = {P.dt:g} s (explicit probe heating).")
    n1, n2, n3, n4 = _steps(t_thaw2)
    preload_pa = P.pc_stress_frac * P.E_pc * P.eps_pc
    skip_freeze_stress = bool(fast_sweep) and preload_pa < min(P.sigma_t, P.sigma_t_vasc)

    T = np.full((P.nz, P.nr), P.Ta, dtype=float)
    peak_D_par = np.zeros_like(T)
    peak_D_vasc = np.zeros_like(T)
    snapshots = {}
    has_frozen = np.zeros(T.shape, dtype=bool)   # True once a tissue node has reached T_sol

    # Ring buffer for the rolling lookback window of exactly P.rate_window seconds
    win_steps = int(round(P.rate_window / P.dt)) + 1
    if vessel_only_ring:
        T_ring_v = np.empty((win_steps, len(VESSELS)), dtype=float)
        T_ring = None
    else:
        T_ring = np.empty((win_steps, P.nz, P.nr), dtype=float)
        T_ring_v = None
    diag_steps = min(max(1, int(round(1.0 / P.dt))), win_steps - 1)   # >= 1 s secant for the excluded early window
    early_every = max(1, int(round(P.early_trace_dt / P.dt)))
    early_traces = []   # (phase_name, t_since_s, T_surf_mean, T_5mm, T_10mm, rate_surf_C_min, rate_5mm_C_min)
    midplane_profiles = {}   # label -> 1D radial profile at z=0
    prev_surf_mean = None
    prev_5mm = None
    prev_trace_t = None
    full_v_times = []
    full_v_T = {rv: [] for rv in VESSELS}
    full_rec_every = max(1, int(round(0.1 / P.dt)))

    times = []
    vessel_T = {rv: [] for rv in VESSELS}
    vessel_metrics = {
        rv: {
            "pps_max": 0.0,
            "shock_max": 0.0,
            "peak_phase": "phase-change only",
            "peak_time": 0.0,
            "peak_T": P.Ta,          # temperature at the instant of peak ETSS
            "max_T": -1e9,           # maximum vessel temperature over the whole protocol
            "max_T_time": 0.0,
            "max_T_thaw": -1e9,      # maximum vessel temperature during the thaw phases only
            "max_T_thaw1": -1e9,
            "max_T_thaw2": -1e9,
            "first_0C_thaw1_s": float("nan"),
            "first_0C_thaw2_s": float("nan"),
            "max_rate_early_min": 0.0,   # diagnostic: max >=1 s secant rate in the first rate_window s of thaw (not used in ETSS)
            "rate_at_peak_pps_min": 0.0,
            "max_rewarming_rate_min": 0.0,
            "max_rewarming_rate_time_s": 0.0,
            "max_rewarming_rate_temp_C": P.Ta,
            "D_par_max": 0.0,
            "D_vasc_max": 0.0,
            "D_par_unclipped_max": 0.0,
            "D_vasc_unclipped_max": 0.0,
            "dist_from_surface_mm": round((rv - P.r_probe) * 1e3, 3),
        }
        for rv in VESSELS
    }

    def level_info(jl):
        """Phase of time level jl: (in_freeze, in_thaw, t_since, duration, phase_idx, phase_start)."""
        jj = min(jl, n4 - 1)
        in_thaw1 = n1 <= jj < n2
        in_thaw2 = n3 <= jj < n4
        in_freeze = (jj < n1) or (n2 <= jj < n3)
        if in_thaw1:
            return in_freeze, True, (jl - n1) * P.dt, (n2 - n1) * P.dt, 1, n1
        if in_thaw2:
            return in_freeze, True, (jl - n3) * P.dt, (n4 - n3) * P.dt, 3, n3
        if jj < n1:
            return in_freeze, False, 0.0, 0.0, 0, 0
        return in_freeze, False, 0.0, 0.0, 2, n2

    def bc_level(jl):
        """Dirichlet probe-surface temperature for time level jl (freezing only; None = free surface)."""
        return _probe_temperature(mode, level_info(jl)[0])

    def gas_level(j):
        """Heating-gas temperature for the step that starts at time level j (None = no heating)."""
        _, in_thaw_, t_since_, duration_, phase_, _ = level_info(j)
        if P.hybrid_only_final and mode == "hybrid" and phase_ == 1:
            return _passive_gas_temperature(t_since_)
        return _gas_temperature(mode, in_thaw_, t_since_, duration_)

    bc0 = bc_level(0)
    if bc0 is not None:
        T[surface] = bc0
    props_cur = props(T, has_frozen)  # cached; refreshed after boundary conditions each step
    T_min, T_max = float(T.min()), float(T.max())
    max_surface_step = 0.0
    prev_surface, prev_thaw = T[surface], False

    for step in range(n4):
        jl = step + 1                      # time level being produced

        rho, ceff, k, perf, _ = props_cur
        _, in_thaw_cur, _, _, _, _ = level_info(step)
        k_probe_eff = 1e-6 if (P.passive_model == "insulated" and in_thaw_cur and gas_level(step) is None) else P.k_steel
        k = np.where(mask, k_probe_eff, k)
        rho = np.where(mask, P.rho_steel, rho)
        ceff = np.where(mask, P.c_steel, ceff)
        perf = np.where(mask, 0.0, perf)

        diffusion = _conservative_diffusion(T, k, dr, dz)
        perfusion = perf * P.rho_b * P.c_b * (P.Ta - T)
        heating = np.zeros_like(T)
        gas_T = gas_level(step)
        if gas_T is not None:
            heating[surface] = h * (gas_T - T[surface]) * heat_geom[surface]   # W/m^3: h * (A/V) of exposed faces
        T += (diffusion + perfusion + heating) / (rho * ceff) * P.dt

        T[-1, :] = P.Ta
        T[0, :] = P.Ta
        T[:, -1] = P.Ta
        in_freeze, in_thaw, t_since, duration, phase_idx, phase_start = level_info(jl)
        bc = bc_level(jl)
        if bc is not None:
            T[surface] = bc                # surface only; steel interior retains thermal mass
        if P.vessel_heatsink:
            T[g["lumen"]] = P.Ta
        has_frozen |= (T <= P.T_sol) & ~mask   # probe steel is not tissue
        props_cur = props(T, has_frozen)       # same T later used for stress: identical to recomputing

        # numerical diagnostics
        T_min = min(T_min, float(T.min()))
        T_max = max(T_max, float(T.max()))
        cur_surface = T[surface]
        if in_thaw and prev_thaw:
            max_surface_step = max(max_surface_step, float(np.max(np.abs(cur_surface - prev_surface))))
        prev_surface, prev_thaw = cur_surface, in_thaw

        if vessel_only_ring:
            for iv_, rv_ in enumerate(VESSELS):
                iz_, ir_ = g["idx"][rv_]
                T_ring_v[jl % win_steps, iv_] = T[iz_, ir_]
        else:
            T_ring[jl % win_steps] = T
        if jl == n3:
            snapshots["end_freeze2"] = T.copy()
        elif jl == n3 + min(round(60.0 / P.dt), n4 - n3):
            snapshots["final_thaw_60s"] = T.copy()
        if record_midplane:
            if jl == n1:
                midplane_profiles["end_freeze1"] = T[P.nz // 2, :].copy()
            elif jl == n3:
                midplane_profiles["end_freeze2"] = T[P.nz // 2, :].copy()
            elif in_thaw and any(abs(t_since - ts_) < 0.51 * P.dt for ts_ in (1.0, 5.0, 15.0, 30.0, 60.0)):
                key_mp = f"thaw{'1' if phase_idx == 1 else '2'}_{t_since:.0f}s"
                midplane_profiles[key_mp] = T[P.nz // 2, :].copy()

        for iv_, rv in enumerate(VESSELS):
            iz, ir = g["idx"][rv]
            tv = float(T[iz, ir])
            if tv > vessel_metrics[rv]["max_T"]:
                vessel_metrics[rv]["max_T"] = tv
                vessel_metrics[rv]["max_T_time"] = jl * P.dt
            if in_thaw and tv > vessel_metrics[rv]["max_T_thaw"]:
                vessel_metrics[rv]["max_T_thaw"] = tv
            if phase_idx == 1:
                if tv > vessel_metrics[rv]["max_T_thaw1"]:
                    vessel_metrics[rv]["max_T_thaw1"] = tv
                if tv >= 0.0 and math.isnan(vessel_metrics[rv]["first_0C_thaw1_s"]):
                    vessel_metrics[rv]["first_0C_thaw1_s"] = (jl - phase_start) * P.dt
            elif phase_idx == 3:
                if tv > vessel_metrics[rv]["max_T_thaw2"]:
                    vessel_metrics[rv]["max_T_thaw2"] = tv
                if tv >= 0.0 and math.isnan(vessel_metrics[rv]["first_0C_thaw2_s"]):
                    vessel_metrics[rv]["first_0C_thaw2_s"] = (jl - phase_start) * P.dt
            el_ = jl - phase_start
            if in_thaw and diag_steps <= el_ < win_steps - 1:
                t_prev_e = float(T_ring_v[(jl - el_) % win_steps, iv_] if vessel_only_ring else T_ring[(jl - el_) % win_steps, iz, ir])
                r_early = (tv - t_prev_e) / (el_ * P.dt) * 60.0
                if r_early > vessel_metrics[rv]["max_rate_early_min"]:
                    vessel_metrics[rv]["max_rate_early_min"] = r_early
        if record_early_traces and in_thaw and t_since <= P.early_trace_s + 1e-9 and ((jl - phase_start) % early_every == 0):
            t_surf_m = float(np.mean(T[surface]))
            t_5 = float(T[g["idx"][0.005]])
            t_10 = float(T[g["idx"][0.010]])
            if prev_trace_t is not None and t_since > prev_trace_t:
                dt_tr = t_since - prev_trace_t
                r_surf = (t_surf_m - prev_surf_mean) / dt_tr * 60.0
                r_5 = (t_5 - prev_5mm) / dt_tr * 60.0
            else:
                r_surf, r_5 = 0.0, 0.0
            early_traces.append((PHASE_NAMES[phase_idx], t_since, t_surf_m, t_5, t_10, r_surf, r_5))
            prev_surf_mean, prev_5mm, prev_trace_t = t_surf_m, t_5, t_since
        elif not in_thaw:
            prev_trace_t = None
        if jl % full_rec_every == 0:
            full_v_times.append(jl * P.dt)
            for rv in VESSELS:
                iz, ir = g["idx"][rv]
                full_v_T[rv].append(float(T[iz, ir]))

        # Phase-local backward-secant MEAN rate. The window grows from min_rate_window up to
        # rate_window as the thaw proceeds, so fast passage through the brittle band at thaw onset
        # is no longer hidden by a blind first rate_window seconds.
        lookback = win_steps - 1
        min_steps = min(max(1, int(round(P.min_rate_window / P.dt))), lookback)
        elapsed = jl - phase_start
        if in_thaw and elapsed >= min_steps:
            n_back = min(elapsed, lookback)
            if vessel_only_ring:
                dT_dt_s = np.zeros_like(T)
                for iv_, rv_ in enumerate(VESSELS):
                    iz_, ir_ = g["idx"][rv_]
                    dT_dt_s[iz_, ir_] = max(0.0, (T[iz_, ir_] - T_ring_v[(jl - n_back) % win_steps, iv_]) / (n_back * P.dt))
            else:
                T_prev = T_ring[(jl - n_back) % win_steps]
                dT_dt_s = np.maximum(0.0, (T - T_prev) / (n_back * P.dt))
        else:
            dT_dt_s = np.zeros_like(T)

        if not (skip_freeze_stress and not in_thaw):
            pps, shock, D_par, D_vasc = _compute_stress_and_damage(T, dT_dt_s, liquid=props_cur[4])
            pps, shock = np.where(mask, 0.0, pps), np.where(mask, 0.0, shock)   # probe is not tissue
            D_par, D_vasc = np.where(mask, 0.0, D_par), np.where(mask, 0.0, D_vasc)
            peak_D_par = np.maximum(peak_D_par, D_par)
            peak_D_vasc = np.maximum(peak_D_vasc, D_vasc)

            for rv in VESSELS:
                iz, ir = g["idx"][rv]
                m = vessel_metrics[rv]
                local_rate_min = float(dT_dt_s[iz, ir]) * 60.0
                if local_rate_min > m["max_rewarming_rate_min"]:
                    m["max_rewarming_rate_min"] = local_rate_min
                    m["max_rewarming_rate_time_s"] = jl * P.dt
                    m["max_rewarming_rate_temp_C"] = float(T[iz, ir])
                m["D_par_max"] = max(m["D_par_max"], float(D_par[iz, ir]))
                m["D_vasc_max"] = max(m["D_vasc_max"], float(D_vasc[iz, ir]))
                p_val = float(pps[iz, ir])
                if p_val > P.sigma_t:
                    m["D_par_unclipped_max"] = max(m["D_par_unclipped_max"], ((p_val - P.sigma_t) / P.sigma_t) ** P.D_exponent)
                if p_val > P.sigma_t_vasc:
                    m["D_vasc_unclipped_max"] = max(m["D_vasc_unclipped_max"], ((p_val - P.sigma_t_vasc) / P.sigma_t_vasc) ** P.D_exponent)
                if float(pps[iz, ir]) > m["pps_max"]:
                    m["pps_max"] = float(pps[iz, ir])
                    m["shock_max"] = float(shock[iz, ir])
                    m["peak_time"] = jl * P.dt
                    m["peak_T"] = float(T[iz, ir])
                    m["rate_at_peak_pps_min"] = local_rate_min
                    if float(shock[iz, ir]) > 1e-6:
                        m["peak_phase"] = PHASE_NAMES[phase_idx]

        if step % REC_EVERY == 0:
            times.append(jl * P.dt / 60.0)
            for rv in VESSELS:
                iz, ir = g["idx"][rv]
                vessel_T[rv].append(float(T[iz, ir]))

    # Compute permeability and Darcy leakage index
    seepage_floor = (P.k0 * P.vessel_area * P.dP) / (P.mu_blood * P.L_char) * 60.0 * 1e6  # mL/min
    for rv in VESSELS:
        m = vessel_metrics[rv]
        ep = _permeability(m["D_vasc_max"], P.k0, P.kmax)
        q_ml_min = (ep * P.vessel_area * P.dP) / (P.mu_blood * P.L_char) * 60.0 * 1e6
        m["EP"] = ep
        m["LI"] = max(seepage_floor, q_ml_min)
        has_thaw = m["max_T_thaw"] > -1e8
        if not has_thaw:
            m["max_T_thaw"] = float("nan")
        m["thaw_below_0"] = ("Yes" if m["max_T_thaw"] < 0.0 else "No") if has_thaw else "N/A"
        m["frozen_node"] = "Yes" if bool(has_frozen[g["idx"][rv]]) else "No"
        m["par_exceeded"] = "Yes" if m["pps_max"] > P.sigma_t else "No"
        m["vasc_exceeded"] = "Yes" if m["pps_max"] > P.sigma_t_vasc else "No"
        for tk in ("max_T_thaw1", "max_T_thaw2"):
            if m[tk] <= -1e8:
                m[tk] = float("nan")
        m["suspect_above_0C"] = (
            "SUSPECT_ABOVE_0C"
            if (has_thaw and m["dist_from_surface_mm"] > 5.0 and m["max_T_thaw"] >= 0.0)
            else "OK"
        )
        m["D_vasc_saturated"] = "Yes" if m["D_vasc_max"] >= 1.0 - 1e-12 else "No"

    return {
        "times_min": np.array(times),
        "vessel_T": {rv: np.array(vessel_T[rv]) for rv in VESSELS},
        "final_vessel_T": {rv: float(T[g["idx"][rv]]) for rv in VESSELS},
        "peak_D_par": peak_D_par,
        "peak_D_vasc": peak_D_vasc,
        "snapshots": snapshots,
        "T_final": T.copy(),
        "metrics": vessel_metrics,
        "early_traces": early_traces,
        "midplane_profiles": midplane_profiles,
        "full_v_times_s": np.array(full_v_times),
        "full_v_T": {rv: np.array(full_v_T[rv]) for rv in VESSELS},
        "n_steps": (n1, n2, n3, n4),
        "checks": {"T_min": T_min, "T_max": T_max, "max_surface_step_K": max_surface_step,
                   "skip_freeze_stress": skip_freeze_stress,
                   "frozen_nodes": int(has_frozen.sum())},
    }


def check_bounds(results):
    """Discrete maximum principle: with no heat source, T must stay within the boundary/initial range."""
    lo = P.T_probe_freeze - 1.0
    hi = max(P.Ta, P.T_probe_active) + 1.0
    all_ok = True
    for mode, res in results.items():
        c = res["checks"]
        ok = np.isfinite(c["T_min"]) and np.isfinite(c["T_max"]) and c["T_min"] >= lo and c["T_max"] <= hi
        all_ok &= bool(ok)
        print(f"[check] {mode}: T range [{c['T_min']:.2f}, {c['T_max']:.2f}] C within [{lo:.0f}, {hi:.0f}] -> "
              f"{'PASS' if ok else 'FAIL'} | max surface change/step in thaw {c['max_surface_step_K']:.3f} K (informational: includes physical conduction)")
    return all_ok


def check_rate_ordering(results):
    """Sanity check: max windowed mean rewarming rate should satisfy passive < hybrid < active."""
    all_ok = True
    for rv in VESSELS:
        p, h, a = (results[k]["metrics"][rv]["max_rewarming_rate_min"] for k in ("passive", "hybrid", "active"))
        ok = p < h < a
        all_ok &= ok
        print(f"[check] {int(rv*1000)} mm max windowed mean rate (C/min): passive {p:.2f} | hybrid {h:.2f} | active {a:.2f} -> {'PASS' if ok else 'REVIEW (do not force)'}")
    return all_ok


def check_thaw_below_zero(results):
    """Informational (never forced): does each vessel stay below 0 C throughout both thaw phases?"""
    for rv in VESSELS:
        parts = ", ".join(f"{k} {results[k]['metrics'][rv]['max_T_thaw']:.1f}" for k in ("passive", "hybrid", "active"))
        ok = all(results[k]["metrics"][rv]["max_T_thaw"] < 0.0 for k in results)
        print(f"[check] {int(rv*1000)} mm max vessel T during thaw (C): {parts} -> "
              f"{'all < 0 C' if ok else 'REVIEW: reaches/exceeds 0 C in at least one protocol (not forced; see --thaw-scan)'}")
    return True


def check_threshold_pattern(results):
    """Informational (never forced): which protocols exceed the vascular threshold at each vessel?"""
    for rv in VESSELS:
        ex = [k for k in ("passive", "hybrid", "active") if results[k]["metrics"][rv]["vasc_exceeded"] == "Yes"]
        print(f"[check] {int(rv*1000)} mm protocols exceeding the {P.sigma_t_vasc/1e6:.2f} MPa vascular threshold: "
              f"{', '.join(ex) if ex else 'none'}")
    return True


def write_updated_manuscript_text(results, seepage_floor):
    """Write updated Abstract, Methods, Results, Table 2, and Figure 2 caption."""
    a5 = results["active"]["metrics"][0.005]
    p5 = results["passive"]["metrics"][0.005]
    h5 = results["hybrid"]["metrics"][0.005]
    a10 = results["active"]["metrics"][0.010]
    p10 = results["passive"]["metrics"][0.010]
    h10 = results["hybrid"]["metrics"][0.010]

    preload_mpa = (P.pc_stress_frac * P.E_pc * P.eps_pc) / 1e6
    sigma_t_mpa = P.sigma_t / 1e6
    sigma_vasc_mpa = P.sigma_t_vasc / 1e6

    _g = _grid()
    _izr, _irr5 = _g["idx"][0.005]
    _irr10 = _g["idx"][0.010][1]
    vessel_r5, vessel_r10, vessel_zs = _g["r"][_irr5] * 1e3, _g["r"][_irr10] * 1e3, _g["z"][_izr] * 1e3
    smoke_banner = "**SMOKE TEST — reduced durations; values are not scientific results.**\n\n" if SMOKE else ""
    # ---- output-dependent narrative: no outcome is asserted unless the numbers support it ----
    def _lc(x): return x[0].lower() + x[1:]
    def _clear(m): return m["par_exceeded"] == "No" and m["vasc_exceeded"] == "No"
    def _floor(m): return m["LI"] <= seepage_floor * (1.0 + 1e-6)
    def _thr(m):
        pe, ve = m["par_exceeded"] == "Yes", m["vasc_exceeded"] == "Yes"
        if pe and ve:
            return f"exceeded both the {sigma_t_mpa:.2f} MPa assumed parenchymal threshold and the {sigma_vasc_mpa:.2f} MPa assumed vascular threshold"
        if pe:
            return f"exceeded the {sigma_t_mpa:.2f} MPa assumed parenchymal threshold but not the {sigma_vasc_mpa:.2f} MPa assumed vascular threshold"
        if ve:
            return f"exceeded the {sigma_vasc_mpa:.2f} MPa assumed vascular threshold but not the {sigma_t_mpa:.2f} MPa assumed parenchymal threshold"
        return f"did not exceed the {sigma_t_mpa:.2f} MPa assumed parenchymal or the {sigma_vasc_mpa:.2f} MPa assumed vascular threshold"
    def _floor_phrase(items):
        at = [n for n, m in items if _floor(m)]
        if len(at) == len(items):
            return "all at the physiological seepage floor"
        if not at:
            return "all above the physiological seepage floor"
        return " and ".join(at) + " at the physiological seepage floor"
    def _pair_thr(items):
        if all(_clear(m) for _, m in items):
            return f"Neither passive nor hybrid thaw exceeded the {sigma_t_mpa:.2f} MPa assumed parenchymal or the {sigma_vasc_mpa:.2f} MPa assumed vascular threshold"
        return f"Passive thaw {_thr(items[0][1])}, and hybrid thaw {_thr(items[1][1])}"

    ph5 = [("passive", p5), ("hybrid", h5)]
    ten = [("active", a10), ("passive", p10), ("hybrid", h10)]
    lower = p5["pps_max"] < a5["pps_max"] and h5["pps_max"] < a5["pps_max"]
    ten_vals = (f"active ETSS {a10['pps_max']/1e6:.3f} MPa; passive ETSS {p10['pps_max']/1e6:.3f} MPa; "
                f"hybrid ETSS {h10['pps_max']/1e6:.3f} MPa")
    ten_all_floor = all(_floor(m) for _, m in ten)
    if all(_clear(m) for _, m in ten):
        well = "well " if max(m["pps_max"] for _, m in ten) < 0.5 * P.sigma_t else ""
        ten_core = f"all three protocols remained {well}below both thresholds"
    else:
        ten_core = "; ".join(f"{n} thaw {_thr(m)}" for n, m in ten)
    ten_leak = (f"leakage indices at 10 mm were {a10['LI']:.3e}, {p10['LI']:.3e} and {h10['LI']:.3e} mL min⁻¹ "
                f"for active, passive and hybrid thaw, respectively")
    ten_floor_txt = (f"maintaining baseline permeability ({a10['EP']:.2e} m²) and the physiological seepage floor "
                     f"({seepage_floor:.2e} mL min⁻¹)")

    abs_tail = (
        f"{'By contrast, passive' if lower else 'Passive'} and hybrid thaw at 5 mm produced {'lower ' if lower else ''}peak stresses of "
        f"{p5['pps_max']/1e6:.3f} MPa and {h5['pps_max']/1e6:.3f} MPa (rates at peak ETSS {p5['rate_at_peak_pps_min']:.2f} and "
        f"{h5['rate_at_peak_pps_min']:.2f} °C min⁻¹); {_lc(_pair_thr(ph5))}, with leakage indices of {p5['LI']:.3e} and "
        f"{h5['LI']:.3e} mL min⁻¹ ({_floor_phrase(ph5)}). At 10 mm, {ten_core} ({ten_vals}), "
        f"{ten_floor_txt if ten_all_floor else ten_leak}."
    )

    conc_ok = (a5["pps_max"] > max(p5["pps_max"], h5["pps_max"]) and a5["LI"] > max(p5["LI"], h5["LI"])
               and a5["D_par_max"] > max(p5["D_par_max"], h5["D_par_max"]))
    concl = (
        "In this model, rapid active probe-surface rewarming increased the estimated thermal-shock stress, the parenchymal damage index, "
        "and the model-estimated Darcy leakage index at the 5-mm vessel relative to passive and terminal-hybrid rewarming."
        if conc_ok else
        "In this model, the estimated thermal-shock stress, parenchymal damage index and model-estimated Darcy leakage index at the 5-mm "
        "vessel did not all increase with active rewarming relative to passive and terminal-hybrid rewarming (Table 2); the hypothesis "
        "should be judged from the reported values rather than assumed."
    )

    res1 = (
        f"This modeled scalar stress estimate {_thr(a5)} (parenchymal: {a5['par_exceeded']}; vascular: {a5['vasc_exceeded']}), "
        f"with a vascular peak damage index of {a5['D_vasc_max']:.3f}, an effective permeability of {a5['EP']:.2e} m², and a "
        f"model-estimated Darcy leakage index of {a5['LI']:.3e} mL min⁻¹"
        f"{' (at the physiological seepage floor)' if _floor(a5) else ''}."
    )
    res2 = (
        f"Passive conductive rewarming at 5 mm gave a peak estimated thermal-shock stress of {p5['pps_max']/1e6:.3f} MPa "
        f"(shock component {p5['shock_max']/1e6:.3f} MPa; rate at peak ETSS {p5['rate_at_peak_pps_min']:.2f} °C min⁻¹), and hybrid "
        f"rewarming gave {h5['pps_max']/1e6:.3f} MPa (shock component {h5['shock_max']/1e6:.3f} MPa; rate at peak ETSS "
        f"{h5['rate_at_peak_pps_min']:.2f} °C min⁻¹). {_pair_thr(ph5)}. Vascular damage indices were {p5['D_vasc_max']:.3f} (passive) "
        f"and {h5['D_vasc_max']:.3f} (hybrid), with leakage indices of {p5['LI']:.3e} and {h5['LI']:.3e} mL min⁻¹ ({_floor_phrase(ph5)})."
    )
    if p10["shock_max"] < 1e-6 and h10["shock_max"] < 1e-6:
        ph10 = (f"whereas passive and hybrid thaw remained at the phase-change preload baseline "
                f"({preload_mpa:.3f} MPa)")
    else:
        ph10 = (f"whereas passive and hybrid thaw produced peak estimated thermal-shock stresses of {p10['pps_max']/1e6:.3f} and "
                f"{h10['pps_max']/1e6:.3f} MPa (shock components {p10['shock_max']/1e6:.3f} and {h10['shock_max']/1e6:.3f} MPa)")
    res3 = (
        f"At the 10-mm vessel, {ten_core}. Active thaw produced a peak estimated thermal-shock stress of {a10['pps_max']/1e6:.3f} MPa "
        f"(shock component {a10['shock_max']/1e6:.3f} MPa; rate at peak ETSS {a10['rate_at_peak_pps_min']:.2f} °C min⁻¹), {ph10}. "
        + (f"All 10-mm cases stayed at intact baseline permeability ({a10['EP']:.2e} m²) and the physiological seepage floor "
           f"({seepage_floor:.2e} mL min⁻¹)." if ten_all_floor else f"{_lc(ten_leak)[0].upper()}{_lc(ten_leak)[1:]}.")
    )

    passive_bc_note = (
        f"passive thaw kept the surface convectively coupled to the relaxing internal gas (tau_probe = {P.tau_probe:.0f} s)"
        if P.tau_probe > 0.0
        else "passive thaw released the surface instantaneously"
    )
    if (P.freeze_bc, P.passive_model, P.vessel_heatsink, P.rate_window) != ("dirichlet", "gas_relax", False, 30.0):
        smoke_banner += "**NON-DEFAULT OPTIONS: the Methods wording below describes the default model. Edit before use.**\n\n"
    five = [("passive", p5), ("active", a5), ("hybrid", h5)]
    sat = [n for n, m in five if m["D_vasc_saturated"] == "Yes"]
    if len(sat) == 3:
        concl += (" The vascular damage index was saturated in all three protocols at 5 mm, so differences in stress "
                  "did not translate into differences in permeability or leakage at this threshold.")
    elif sat:
        concl += f" The vascular damage index at 5 mm was saturated for {' and '.join(sat)} thaw."
    cols = [p5, a5, h5, p10, a10, h10]
    def _row(label, unit, fn):
        return f"| {label} | {unit} | " + " | ".join(fn(m) for m in cols) + " |\n"
    extra_rows = (
        _row("Distance from probe surface", "mm", lambda m: f"{m['dist_from_surface_mm']:.1f}")
        + _row("Parenchymal peak damage index", "–", lambda m: f"{m['D_par_max']:.3f}")
        + _row("Unclipped parenchymal damage", "–", lambda m: f"{m['D_par_unclipped_max']:.2f}")
        + _row("Parenchymal damage saturated", "–", lambda m: "Yes" if m["D_par_max"] >= 1.0 - 1e-12 else "No")
        + _row("Unclipped vascular damage", "–", lambda m: f"{m['D_vasc_unclipped_max']:.2f}")
        + _row("Vascular damage saturated", "–", lambda m: m["D_vasc_saturated"])
    )
    md_text = f"""{smoke_banner}# Updated Manuscript Sections (Auto-Generated from Simulation Outputs)

## Abstract
**Purpose:** To explore in silico whether rapid active probe rewarming changes estimated thermal stress and model-estimated Darcy leakage during renal cryoablation.

**Materials and Methods:** A 2D axisymmetric finite-difference model coupled the Pennes bioheat equation with smooth enthalpy-based phase change, temperature-gated renal perfusion (restored above 0 °C only in tissue that never froze; permanently abolished by microvascular stasis in tissue that reached {abs(P.T_sol):.0f} °C below zero), an empirical scalar thermal-shock stress estimate (not a mechanically solved principal stress), a stress-driven damage index, and damage-dependent Darcy flow. A vessel was placed 5 or 10 mm from a 1.5-mm-radius cryoprobe. After freezing at −140 °C, three rewarming strategies were compared: (1) active rewarming (convective probe-surface heating from an internal gas at +60 °C, h = {P.h_gas:.0f} W m⁻² K⁻¹), (2) passive thaw with no probe heating and residual probe cooling dissipating with a time constant of {P.tau_probe:.0f} s, and (3) hybrid thaw with conductive warming followed by active probe heating during the final {P.t_hybrid_active:.0f} s of each thaw. Peak vessel rewarming rate (backward-secant mean over a window of up to {P.rate_window:.0f} s) and peak estimated thermal-shock stress (ETSS) were recorded against an assumed small-vessel (<3 mm) vascular tensile threshold of {sigma_vasc_mpa:.2f} MPa and an assumed frozen parenchymal threshold of {sigma_t_mpa:.2f} MPa.

**Results:** At 5 mm, full active thaw reached an ETSS of {a5['pps_max']/1e6:.3f} MPa (shock component {a5['shock_max']/1e6:.3f} MPa) during {a5['peak_phase']} (t = {a5['peak_time']:.1f} s; T = {a5['peak_T']:.2f} °C; rewarming rate at peak ETSS {a5['rate_at_peak_pps_min']:.2f} °C min⁻¹), yielding an effective permeability of {a5['EP']:.2e} m² and a leakage index of {a5['LI']:.3e} mL min⁻¹. {abs_tail}

**Conclusion:** {concl}

---

## Materials and Methods — Thermal & Mechanical Thresholds (Updated Paragraphs)
Heat transfer followed the Pennes bioheat equation with a smooth cosine enthalpy formulation capturing latent heat across an effective freezing range of −8 to −1 °C. Blood perfusion was set strictly to zero at or below 0 °C. Tissue that cooled to −{abs(P.T_sol):.0f} °C or below at any time was assumed to undergo irreversible microvascular stasis: its perfusion was permanently abolished for the rest of the simulation, including after rewarming above 0 °C. Only tissue that had never frozen was restored to physiological renal cortical perfusion (w_b = {P.w_b:.2f} s⁻¹) once it was above 0 °C. Stasis was tracked with a per-node flag set when the local temperature first reached the solidus temperature. The protocol simulated a double freeze–thaw cycle: freeze 1 (10 min), thaw 1 (10 min), freeze 2 (10 min), and a final thaw (7.5 min). During freezing phases, the probe surface was held at −140 °C. Three rewarming strategies were compared: (1) active rewarming, in which the probe surface exchanged heat convectively with an internal gas at +60 °C from thaw onset (h = {P.h_gas:.0f} W m⁻² K⁻¹); (2) passive thaw, in which cryogen flow stopped at thaw onset and the probe surface stayed convectively coupled (h = {P.h_gas:.0f} W m⁻² K⁻¹) to an internal gas relaxing from −140 °C toward {P.Ta:.0f} °C with an assumed time constant of {P.tau_probe:.0f} s, so that residual probe cooling dissipated gradually instead of being switched off instantaneously; and (3) hybrid thaw, in which conductive warming was followed by the same convective probe-surface heating during the final {P.t_hybrid_active:.0f} s of each thaw. The steel probe retained its density, heat capacity and conductivity; the probe-surface temperature was imposed (−140 °C) during freezing only; during active and hybrid heating its tissue-contacting surface exchanged heat convectively with an internal gas at +60 °C (h = {P.h_gas:.0f} W m⁻² K⁻¹, an assumed value varied in a sensitivity analysis), and {passive_bc_note}. Cryogen and heater energy input and internal gas dynamics were not simulated. Local rewarming rates were defined as backward-secant mean rates within each thaw phase (not instantaneous rates), taken over the time elapsed since thaw onset once at least {P.min_rate_window:g} s had elapsed and over a {P.rate_window:.0f}-s window thereafter; they were therefore undefined during the first {P.min_rate_window:g} s of each thaw and were not used in the stress calculation. The maximum short-window (≥1 s) rate in that interval is reported separately in Table 2 so that the excluded early transient remains visible. Vessel quantities were sampled at the nearest grid node (r = {vessel_r5:.2f} and {vessel_r10:.2f} mm; z = {vessel_zs:.2f} mm).

The frozen parenchymal ({sigma_t_mpa:.2f} MPa) and small-vessel ({sigma_vasc_mpa:.2f} MPa) thresholds are assumed values, not measurements in frozen human kidney; results across 0.05–2.00 MPa are reported in the sensitivity analysis.

---

## Model interpretation and limitations

The reported ETSS is an empirical scalar stress estimate assembled from a
phase-change preload and a temperature/rate-dependent shock term. It is not a
stress tensor solution and does not represent a mechanically solved maximum
principal stress. The damage and permeability relationships are phenomenological
model assumptions; the resulting Darcy leakage is an index, not a direct
prediction of measured hemorrhage or crack flow. The probe surface was held at −140 °C during freezing and heated through an assumed convective coefficient (h = {P.h_gas:.0f} W m⁻² K⁻¹) during active and hybrid thaw; no cryogen flow, heater power limit or gas dynamics was modeled. The temperature-dependent modulus table, the {sigma_t_mpa:.2f} and {sigma_vasc_mpa:.2f} MPa thresholds, and the damage–permeability mapping are assumptions rather than measured renal properties, and the Littrup phantom data support only qualitative comparison of thaw trajectories. Because cooling is a prescribed temperature and heating a fixed-coefficient boundary, the model does not estimate the energy required to rewarm the probe or the response of a real heating system. Permanent post-freeze stasis is a modeling assumption (no reperfusion over the simulated horizon); it removes the perfusion heat source from the thawing ice ball and therefore slows rewarming relative to a model in which perfusion returns above 0 °C. The passive probe time constant ({P.tau_probe:.0f} s) and the heat-transfer coefficient are assumed values rather than measurements, and the ordering of the protocols may depend on them; both should be varied in a sensitivity analysis.

---

The modeled probe was {2e3*P.r_probe:.0f} mm in diameter, whereas the cited clinical series used 1.5-mm-diameter probes;
vessel distances from the modeled probe surface were {a5['dist_from_surface_mm']:.1f} and {a10['dist_from_surface_mm']:.1f} mm.
The point-wise ETSS omits the Poisson ratio and its shock component scales with L_ref², so halving L_ref divides
that component by 4.

---

## Results (Updated Paragraphs)
As summarized in Table 2, at the 5-mm peri-lesional vessel, full active rewarming generated a peak estimated thermal-shock stress of {a5['pps_max']/1e6:.3f} MPa (dominated by a thermal-shock component of {a5['shock_max']/1e6:.3f} MPa) during {a5['peak_phase']} at t = {a5['peak_time']:.1f} s, as the vessel passed through {a5['peak_T']:.2f} °C at a local rewarming rate of {a5['rate_at_peak_pps_min']:.2f} °C min⁻¹. {res1}

{res2}

{res3}

---

## Updated Figure 2 Caption
**Figure 2:** Vessel temperature dynamics across double freeze–thaw cycles under Active, Hybrid, and Passive rewarming protocols. Temporal evolution of vessel temperature (°C) over two freeze–thaw cycles (shaded blue regions indicate freezing phases from 0–10 min and 20–30 min; unshaded regions indicate thawing phases) for vessels positioned at radial distances of 5 mm (left) and 10 mm (right). Active rewarming uses convective probe-surface heating from an internal gas at +60 °C (h = {P.h_gas:.0f} W m⁻² K⁻¹). In passive thaw the probe-side gas relaxes from −140 °C toward body temperature with a time constant of {P.tau_probe:.0f} s after cryogen flow stops, so residual probe cooling fades gradually while the tissue warms by conduction. Hybrid thaw follows passive conductive warming before active probe heating during the final {P.t_hybrid_active:.0f} s of each thaw.

---

## Updated Table 2
**Table 2:** Computed thermal, estimated-stress, and model-estimated leakage outcomes at the peri-lesional vessel under passive, active, and hybrid thawing. Values represent nominal model outputs evaluated against the assumed frozen parenchymal threshold ({sigma_t_mpa:.2f} MPa) and small-vessel vascular tensile threshold ({sigma_vasc_mpa:.2f} MPa).

| Quantity | Unit | 5 mm Passive | 5 mm Active | 5 mm Hybrid | 10 mm Passive | 10 mm Active | 10 mm Hybrid |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Peak estimated thermal-shock stress (ETSS) | MPa | {p5['pps_max']/1e6:.3f} | {a5['pps_max']/1e6:.3f} | {h5['pps_max']/1e6:.3f} | {p10['pps_max']/1e6:.3f} | {a10['pps_max']/1e6:.3f} | {h10['pps_max']/1e6:.3f} |
| Shock peak component | MPa | {p5['shock_max']/1e6:.3f} | {a5['shock_max']/1e6:.3f} | {h5['shock_max']/1e6:.3f} | {p10['shock_max']/1e6:.3f} | {a10['shock_max']/1e6:.3f} | {h10['shock_max']/1e6:.3f} |
| Peak phase | – | {p5['peak_phase']} | {a5['peak_phase']} | {h5['peak_phase']} | {p10['peak_phase']} | {a10['peak_phase']} | {h10['peak_phase']} |
| Peak time | s | {p5['peak_time']:.1f} | {a5['peak_time']:.1f} | {h5['peak_time']:.1f} | {p10['peak_time']:.1f} | {a10['peak_time']:.1f} | {h10['peak_time']:.1f} |
| Temperature at peak ETSS | °C | {p5['peak_T']:.2f} | {a5['peak_T']:.2f} | {h5['peak_T']:.2f} | {p10['peak_T']:.2f} | {a10['peak_T']:.2f} | {h10['peak_T']:.2f} |
| Maximum vessel temperature | °C | {p5['max_T']:.2f} | {a5['max_T']:.2f} | {h5['max_T']:.2f} | {p10['max_T']:.2f} | {a10['max_T']:.2f} | {h10['max_T']:.2f} |
| Maximum vessel temperature during thaw | °C | {p5['max_T_thaw']:.2f} | {a5['max_T_thaw']:.2f} | {h5['max_T_thaw']:.2f} | {p10['max_T_thaw']:.2f} | {a10['max_T_thaw']:.2f} | {h10['max_T_thaw']:.2f} |
| Vessel below 0 °C throughout thaw | – | {p5['thaw_below_0']} | {a5['thaw_below_0']} | {h5['thaw_below_0']} | {p10['thaw_below_0']} | {a10['thaw_below_0']} | {h10['thaw_below_0']} |
| Vessel node frozen (perfusion abolished) | – | {p5['frozen_node']} | {a5['frozen_node']} | {h5['frozen_node']} | {p10['frozen_node']} | {a10['frozen_node']} | {h10['frozen_node']} |
| Mean rewarming rate at peak ETSS (window ≤30 s) | °C min⁻¹ | {p5['rate_at_peak_pps_min']:.2f} | {a5['rate_at_peak_pps_min']:.2f} | {h5['rate_at_peak_pps_min']:.2f} | {p10['rate_at_peak_pps_min']:.2f} | {a10['rate_at_peak_pps_min']:.2f} | {h10['rate_at_peak_pps_min']:.2f} |
| Maximum mean rewarming rate (window ≤30 s) | °C min⁻¹ | {p5['max_rewarming_rate_min']:.2f} | {a5['max_rewarming_rate_min']:.2f} | {h5['max_rewarming_rate_min']:.2f} | {p10['max_rewarming_rate_min']:.2f} | {a10['max_rewarming_rate_min']:.2f} | {h10['max_rewarming_rate_min']:.2f} |
| Max short-window rate in first {P.rate_window:.0f} s of thaw (excluded from ETSS) | °C min⁻¹ | {p5['max_rate_early_min']:.2f} | {a5['max_rate_early_min']:.2f} | {h5['max_rate_early_min']:.2f} | {p10['max_rate_early_min']:.2f} | {a10['max_rate_early_min']:.2f} | {h10['max_rate_early_min']:.2f} |
| Parenchymal threshold exceeded ({sigma_t_mpa:.2f} MPa) | – | {p5['par_exceeded']} | {a5['par_exceeded']} | {h5['par_exceeded']} | {p10['par_exceeded']} | {a10['par_exceeded']} | {h10['par_exceeded']} |
| Vascular threshold exceeded ({sigma_vasc_mpa:.2f} MPa) | – | {p5['vasc_exceeded']} | {a5['vasc_exceeded']} | {h5['vasc_exceeded']} | {p10['vasc_exceeded']} | {a10['vasc_exceeded']} | {h10['vasc_exceeded']} |
| Vascular peak damage index (PDI) | – | {p5['D_vasc_max']:.3f} | {a5['D_vasc_max']:.3f} | {h5['D_vasc_max']:.3f} | {p10['D_vasc_max']:.3f} | {a10['D_vasc_max']:.3f} | {h10['D_vasc_max']:.3f} |
| Effective permeability (EP) | m² | {p5['EP']:.2e} | {a5['EP']:.2e} | {h5['EP']:.2e} | {p10['EP']:.2e} | {a10['EP']:.2e} | {h10['EP']:.2e} |
| Model-estimated Darcy leakage index (LI) | mL min⁻¹ | {p5['LI']:.3e} | {a5['LI']:.3e} | {h5['LI']:.3e} | {p10['LI']:.3e} | {a10['LI']:.3e} | {h10['LI']:.3e} |
{extra_rows}"""
    with open(OUT_PREFIX + "updated_manuscript_sections.md", "w", encoding="utf-8") as f:
        f.write(md_text)


def _job(args):
    mode, rate, *rest = args
    fast = bool(rest[0]) if rest else False
    print(f"[run] {mode}" + ("" if rate is None else f" h={rate:.0f} W/m2K") + (" (fast sweep)" if fast else ""), flush=True)
    return run_protocol(mode, h_gas=rate, fast_sweep=fast)


_OVR = ("R_max", "Z_max", "nr", "nz", "dt", "h_gas", "tau_probe", "T_probe_active", "t_hybrid_active", "rate_window", "min_rate_window",
        "t_freeze", "t_thaw", "t_freeze2", "t_thaw2",
        "freeze_bc", "passive_model", "vessel_heatsink", "sample_wall", "hybrid_only_final", "D_exponent", "perm_law")


def _init_worker(vals):
    for k_, v_ in vals.items():
        setattr(P, k_, v_)
    _GRID.clear()   # a forked worker may hold the parent's grid; rebuild it from the overridden P


def _map_jobs(jobs, workers):
    """Run independent simulations, serially or in worker processes; output order = input order."""
    if workers <= 1:
        return [_job(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=({k_: getattr(P, k_) for k_ in _OVR},)) as ex:
        return list(ex.map(_job, jobs))


def make_figure1(res):
    """Geometry and isotherms, drawn from the model itself (full stated domain)."""
    g = _grid()
    r, z = g["r"] * 1e3, g["z"] * 1e3
    fig, ax = plt.subplots(figsize=(5.5, 8), dpi=300)
    handles = []
    for key, level, color, label in (
            ("end_freeze2", P.T_liq, "tab:blue", f"Ice-ball edge ({P.T_liq:g} °C), end of freeze 2"),
            ("end_freeze2", P.T_sol, "navy", f"Fully frozen ({P.T_sol:g} °C), end of freeze 2"),
            ("end_freeze2", -40.0, "purple", "-40 °C, end of freeze 2"),
            ("final_thaw_60s", 0.0, "tab:red", "0 °C, 60 s into final active thaw")):
        T = res["snapshots"].get(key)
        if T is not None and T.min() < level < T.max():
            ax.contour(r, z, T, levels=[level], colors=color)
            handles.append(plt.Line2D([], [], color=color, label=label))
    ax.add_patch(plt.Rectangle((0, -P.probe_half_len * 1e3), P.r_probe * 1e3, 2e3 * P.probe_half_len, color="gray"))
    for rv in VESSELS:
        ax.plot(rv * 1e3, P.vessel_z * 1e3, "ko")
    ax.set_xlim(0, P.R_max * 1e3)
    ax.set_ylim(-P.Z_max * 1e3, P.Z_max * 1e3)
    ax.set_aspect("equal")
    ax.set_xlabel("Radial distance r (mm)")
    ax.set_ylabel("Axial position z (mm)")
    ax.set_title("Axisymmetric computational domain")
    ax.legend(handles=handles, fontsize=6, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT_PREFIX + "figure1_geometry.png")
    plt.close(fig)


def check_damage_map_consistency(results):
    """Verify peak_D_par / peak_D_vasc maps match Table 2 vessel_metrics at 5 and 10 mm nodes."""
    g = _grid()
    all_ok = True
    for mode, res in results.items():
        for rv in VESSELS:
            iz, ir = g["idx"][rv]
            m = res["metrics"][rv]
            dp_map = float(res["peak_D_par"][iz, ir])
            dv_map = float(res["peak_D_vasc"][iz, ir])
            ok_p = abs(dp_map - m["D_par_max"]) <= 1e-12
            ok_v = abs(dv_map - m["D_vasc_max"]) <= 1e-12
            ok = ok_p and ok_v
            all_ok = all_ok and ok
            status = "PASS" if ok else "FAIL"
            print(f"[map-check] {status} | {mode:7s} r={rv*1e3:4.0f} mm: "
                  f"D_par map={dp_map:.4f} vs tbl={m['D_par_max']:.4f}; "
                  f"D_vasc map={dv_map:.4f} vs tbl={m['D_vasc_max']:.4f}")
    return all_ok


def export_thaw_zero_diagnostics(results):
    """Report max thaw T and 0 C crossing times per protocol and vessel node."""
    fn = f"{OUT_PREFIX}thaw_zero_diagnostics.csv"
    rows = [[
        "mode", "vessel_mm", "dist_from_surface_mm",
        "max_T_thaw1_C", "first_0C_thaw1_s",
        "max_T_thaw2_C", "first_0C_thaw2_s",
        "max_T_thaw_overall_C", "thaw_below_0", "flag",
        "freeze_bc", "passive_model", "R_max_mm", "Z_max_mm", "k_f", "w_b", "T_probe_freeze_C",
    ]]
    print("\n=== THAW 0 C CROSSING DIAGNOSTICS ===")
    for mode in ("passive", "active", "hybrid"):
        if mode not in results:
            continue
        for rv in VESSELS:
            m = results[mode]["metrics"][rv]
            rows.append([
                mode, f"{rv*1e3:.0f}", f"{m['dist_from_surface_mm']:.2f}",
                f"{m['max_T_thaw1']:.2f}", f"{m['first_0C_thaw1_s']:.2f}",
                f"{m['max_T_thaw2']:.2f}", f"{m['first_0C_thaw2_s']:.2f}",
                f"{m['max_T_thaw']:.2f}", m["thaw_below_0"], m["suspect_above_0C"],
                P.freeze_bc, P.passive_model,
                f"{P.R_max*1e3:.1f}", f"{P.Z_max*1e3:.1f}",
                f"{P.k_f:.2f}", f"{P.w_b:.4f}", f"{P.T_probe_freeze:.1f}",
            ])
            t1s = "N/A" if math.isnan(m["first_0C_thaw1_s"]) else f"{m['first_0C_thaw1_s']:.1f}s"
            t2s = "N/A" if math.isnan(m["first_0C_thaw2_s"]) else f"{m['first_0C_thaw2_s']:.1f}s"
            print(f"[thaw-0C] {mode:7s} r={rv*1e3:4.0f} mm (d_surf={m['dist_from_surface_mm']:.1f} mm): "
                  f"T1_max={m['max_T_thaw1']:.2f} C (0C@{t1s}), "
                  f"T2_max={m['max_T_thaw2']:.2f} C (0C@{t2s}) -> {m['suspect_above_0C']}")
    with open(fn, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[done] Saved {fn}")


def _isotherm_diameter_mm(r_m, T_mid_C, level_C):
    """Linearly interpolate outermost radial crossing of level_C on z=0 midplane; return diameter in mm."""
    below = np.where(T_mid_C <= level_C)[0]
    if below.size == 0:
        return 0.0
    i = int(below[-1])
    if i >= len(r_m) - 1:
        return float(2.0 * r_m[i] * 1e3)
    t0, t1 = float(T_mid_C[i]), float(T_mid_C[i + 1])
    if t1 == t0:
        r_cross = float(r_m[i])
    else:
        frac = (level_C - t0) / (t1 - t0)
        frac = max(0.0, min(1.0, frac))
        r_cross = float(r_m[i] + frac * (r_m[i + 1] - r_m[i]))
    return float(2.0 * r_cross * 1e3)


def calibrate_isotherms(csv_path=None):
    """Compare simulated freeze-only ultrasonic-gel isotherms (w_b=0) against published targets.

    NOTE: Ultrasonic-gel isotherm widths (e.g. Cornelis et al. 2025, CVIR Oncol 1:3 Table 1)
    constrain FREEZE-SIDE ice-ball geometry only; they do NOT validate in vivo thaw-phase
    temperature trajectories or ETSS.
    """
    if csv_path is None:
        csv_path = "cornelis_2025_isotherms.csv"
    if not Path(csv_path).exists():
        print(f"[calibrate] Target CSV not found: {csv_path}")
        return
    with open(csv_path, "r", encoding="utf-8") as f:
        targets = list(csv.DictReader(f))
    if not targets:
        print(f"[calibrate] Empty target CSV: {csv_path}")
        return

    saved = (P.w_b, P.Ta, P.t_thaw, P.t_freeze2, P.t_thaw2)
    cache = {}
    out_rows = [[
        "system", "probe_type", "condition", "T_bath_C",
        "target_0C_mm", "sim_0C_mm", "err_0C_mm",
        "target_m20C_mm", "sim_m20C_mm", "err_m20C_mm",
        "target_m40C_mm", "sim_m40C_mm", "err_m40C_mm",
        "target_LIR20_pct", "sim_LIR20_pct",
        "target_LIR40_pct", "sim_LIR40_pct",
        "note",
    ]]
    try:
        P.w_b = 0.0
        P.t_thaw = 0.0
        P.t_freeze2 = 0.0
        P.t_thaw2 = 0.0
        g = _grid()
        iz0 = int(np.argmin(np.abs(g["z"])))
        for row in targets:
            tb = float(row["T_bath_C"])
            if tb not in cache:
                P.Ta = tb
                _GRID.clear()
                check_setup()
                print(f"[calibrate] Freeze-only gel run (w_b=0, T_bath={tb:.1f} C, t_freeze={P.t_freeze:.1f} s)...")
                res = run_protocol("passive", fast_sweep=True)
                # Use final freeze snapshot stored at end of run_protocol (only freeze ran)
                T_end = res.get("T_final")
                if T_end is None:
                    raise RuntimeError("No T_final captured in freeze-only calibration run.")
                T_mid = T_end[iz0, :]
                d0 = _isotherm_diameter_mm(g["r"], T_mid, 0.0)
                dm20 = _isotherm_diameter_mm(g["r"], T_mid, -20.0)
                dm40 = _isotherm_diameter_mm(g["r"], T_mid, -40.0)
                lir20 = (dm20 / d0 * 100.0) if d0 > 0 else 0.0
                lir40 = (dm40 / d0 * 100.0) if d0 > 0 else 0.0
                cache[tb] = (d0, dm20, dm40, lir20, lir40)
            d0, dm20, dm40, lir20, lir40 = cache[tb]
            t0 = float(row["iso_0C_mm"])
            tm20 = float(row["iso_m20C_mm"])
            tm40 = float(row["iso_m40C_mm"])
            out_rows.append([
                row["system"], row["probe_type"], row["condition"], f"{tb:.1f}",
                f"{t0:.1f}", f"{d0:.2f}", f"{d0 - t0:+.2f}",
                f"{tm20:.1f}", f"{dm20:.2f}", f"{dm20 - tm20:+.2f}",
                f"{tm40:.1f}", f"{dm40:.2f}", f"{dm40 - tm40:+.2f}",
                f"{float(row['LIR20_pct']):.2f}", f"{lir20:.2f}",
                f"{float(row['LIR40_pct']):.2f}", f"{lir40:.2f}",
                "Gel freeze-side only; does NOT validate in vivo thaw thermometry",
            ])
    finally:
        P.w_b, P.Ta, P.t_thaw, P.t_freeze2, P.t_thaw2 = saved
        _GRID.clear()

    fn_cal = f"{OUT_PREFIX}calibration_quality.csv"
    with open(fn_cal, "w", newline="") as f:
        csv.writer(f).writerows(out_rows)
    print(f"[done] Saved {fn_cal}")


def generate_figures_and_table(quick=False, workers=1, include_damage_maps=False):
    check_setup()
    protocols = ("active", "hybrid", "passive")
    results = {}

    print(f"[run] Simulating nominal protocols ({workers} worker(s))...")
    for mode, res in zip(protocols, _map_jobs([(m, None) for m in protocols], workers)):
        results[mode] = res

    seepage_floor = (P.k0 * P.vessel_area * P.dP) / (P.mu_blood * P.L_char) * 60.0 * 1e6
    sigma_t_mpa = P.sigma_t / 1e6
    sigma_vasc_mpa = P.sigma_t_vasc / 1e6

    # Print and save Table 2
    rows = [
        ("Peak estimated thermal-shock stress (ETSS)", "MPa", lambda m: f"{m['pps_max']/1e6:.3f}"),
        ("Shock peak component", "MPa", lambda m: f"{m['shock_max']/1e6:.3f}"),
        ("Peak phase", "-", lambda m: m["peak_phase"]),
        ("Peak time", "s", lambda m: f"{m['peak_time']:.1f}"),
        ("Temperature at peak ETSS", "C", lambda m: f"{m['peak_T']:.2f}"),
        ("Maximum vessel temperature", "C", lambda m: f"{m['max_T']:.2f}"),
        ("Maximum vessel temperature during thaw", "C", lambda m: f"{m['max_T_thaw']:.2f}"),
        ("Vessel below 0 °C throughout thaw", "-", lambda m: m["thaw_below_0"]),
        ("Vessel node frozen (perfusion abolished)", "-", lambda m: m["frozen_node"]),
        ("Mean rewarming rate at peak ETSS (window ≤30 s)", "C/min", lambda m: f"{m['rate_at_peak_pps_min']:.2f}"),
        ("Maximum mean rewarming rate (window ≤30 s)", "C/min", lambda m: f"{m['max_rewarming_rate_min']:.2f}"),
        (f"Max short-window rate in first {P.rate_window:.0f} s of thaw (excluded from ETSS)", "C/min", lambda m: f"{m['max_rate_early_min']:.2f}"),
        (f"Parenchymal threshold exceeded ({sigma_t_mpa:.2f} MPa)", "-", lambda m: m["par_exceeded"]),
        (f"Vascular threshold exceeded ({sigma_vasc_mpa:.2f} MPa)", "-", lambda m: m["vasc_exceeded"]),
        ("Distance from probe surface", "mm", lambda m: f"{m['dist_from_surface_mm']:.1f}"),
        ("Parenchymal peak damage index", "-", lambda m: f"{m['D_par_max']:.3f}"),
        ("Unclipped vascular damage", "-", lambda m: f"{m['D_vasc_unclipped_max']:.2f}"),
        ("Vascular peak damage index (PDI)", "-", lambda m: f"{m['D_vasc_max']:.3f}"),
        ("Unclipped parenchymal damage", "-", lambda m: f"{m['D_par_unclipped_max']:.2f}"),
        ("Parenchymal damage saturated", "-", lambda m: "Yes" if m["D_par_max"] >= 1.0 - 1e-12 else "No"),
        ("Vascular damage saturated", "-", lambda m: m["D_vasc_saturated"]),
        ("Effective permeability (EP)", "m^2", lambda m: f"{m['EP']:.2e}"),
        ("Model-estimated Darcy leakage index (LI)", "mL/min", lambda m: f"{m['LI']:.3e}"),
    ]

    header = ["Quantity", "Unit", "5mm_Passive", "5mm_Active", "5mm_Hybrid",
              "10mm_Passive", "10mm_Active", "10mm_Hybrid"]
    print("\n=== TABLE 2 OUTPUTS ===")
    print(" | ".join(header))
    with open(OUT_PREFIX + "table2_outputs.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for label, unit, fn in rows:
            vals = [
                fn(results["passive"]["metrics"][0.005]),
                fn(results["active"]["metrics"][0.005]),
                fn(results["hybrid"]["metrics"][0.005]),
                fn(results["passive"]["metrics"][0.010]),
                fn(results["active"]["metrics"][0.010]),
                fn(results["hybrid"]["metrics"][0.010]),
            ]
            print(f"{label} ({unit}): " + " | ".join(vals))
            writer.writerow([label, unit] + vals)

    check_bounds(results)
    check_rate_ordering(results)
    check_thaw_below_zero(results)
    check_threshold_pattern(results)

    # Write updated manuscript text
    write_updated_manuscript_text(results, seepage_floor)

    # Figure 2: Vessel temperature dynamics
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    freeze_windows = [(0, 10), (20, 30)]
    colors = {"active": "#1f77b4", "hybrid": "#ff7f0e", "passive": "#2ca02c"}
    labels = {"active": "Active", "hybrid": "Hybrid", "passive": "Passive"}

    for ax, rv in zip(axes, VESSELS):
        for x0, x1 in freeze_windows:
            ax.axvspan(x0, x1, color="#dceefb", alpha=0.6)
        for mode in protocols:
            ax.plot(results[mode]["times_min"], results[mode]["vessel_T"][rv],
                    label=labels[mode], color=colors[mode], lw=2.0)
        ax.axhline(0.0, color="gray", ls="--", lw=0.8)
        ax.set_title(f"{int(rv*1000)} mm vessel")
        ax.set_xlabel("Time (min)")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
    axes[0].set_ylabel("Vessel temperature (°C)")
    fig.tight_layout()
    fig.savefig(OUT_PREFIX + "figure2_vessel_temp.png", dpi=300)
    plt.close(fig)

    # Audit damage arrays vs Table 2 metrics and export thaw 0 C crossing diagnostics
    check_damage_map_consistency(results)
    export_thaw_zero_diagnostics(results)

    # Figure 3: Spatial peak damage indices (opt-in only via --damage-maps in v9.25)
    g = _grid()
    r_mm = g["r"] * 1000.0
    z_mm = g["z"] * 1000.0
    r_mask = r_mm <= 25.0
    z_mask = (z_mm >= -25.0) & (z_mm <= 25.0)

    if include_damage_maps:
      for dkey, dname, dfile in (("peak_D_par", "parenchymal", "figure3_spatial_damage.png"),
                                 ("peak_D_vasc", "vascular", "figure3b_vascular_damage.png")):
          fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
          for ax, mode in zip(axes, protocols):
              D_sub = results[mode][dkey][np.ix_(z_mask, r_mask)]
              im = ax.contourf(r_mm[r_mask], z_mm[z_mask], D_sub,
                               levels=np.linspace(0, 1, 21), cmap="inferno")
              if np.max(D_sub) >= 0.5:
                  ax.contour(r_mm[r_mask], z_mm[z_mask], D_sub,
                             levels=[0.5], colors="cyan", linestyles="--", linewidths=1.5)
              # Draw probe bar
              ax.add_patch(plt.Rectangle((0, -P.probe_half_len * 1000),
                                         P.r_probe * 1000, 2 * P.probe_half_len * 1000,
                                         color="#bdc3c7", zorder=4))
              # High-contrast vessel markers (cyan fill with black border)
              for rv in VESSELS:
                  ax.plot(rv * 1000, P.vessel_z * 1000, marker="o", markersize=6,
                          markerfacecolor="cyan", markeredgecolor="black", markeredgewidth=1.2, zorder=5)
              ax.set_title(labels[mode])
              ax.set_xlabel("Radial distance r (mm)")
          axes[0].set_ylabel("Axial position z (mm)")
          cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
          cbar.set_label(f"Peak {dname} damage index")
          fig.savefig(OUT_PREFIX + dfile, dpi=300, bbox_inches="tight")
          plt.close(fig)

    make_figure1(results["active"])

    # Figure 4: Sensitivity to the probe-gas heat-transfer coefficient h
    hs = np.logspace(2.0, 3.7, 3 if quick else 9)   # ~100-5000 W/m^2/K; quick = coarser sweep only
    etss_act, etss_hyb = [], []
    li_act = []
    li_hyb = []
    li_pas = results["passive"]["metrics"][0.005]["LI"]

    jobs = [(mode, float(h_), True) for h_ in hs for mode in ("active", "hybrid")]
    print(f"[sweep] {len(jobs)} runs ({workers} worker(s))...")
    sweep = _map_jobs(jobs, workers)
    for i in range(len(hs)):
        li_act.append(sweep[2 * i]["metrics"][0.005]["LI"])
        li_hyb.append(sweep[2 * i + 1]["metrics"][0.005]["LI"])
        etss_act.append(sweep[2 * i]["metrics"][0.005]["pps_max"] / 1e6)
        etss_hyb.append(sweep[2 * i + 1]["metrics"][0.005]["pps_max"] / 1e6)
    with open(OUT_PREFIX + "figure4_h_sweep.csv", "w", newline="") as f:
        csv.writer(f).writerows([["h_W_m2K", "ETSS_active_MPa", "ETSS_hybrid_MPa", "LI_active", "LI_hybrid"]] +
                                list(zip(hs, etss_act, etss_hyb, li_act, li_hyb)))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.loglog(hs, li_act, "o-", color=colors["active"], label="Active", lw=2)
    ax.loglog(hs, li_hyb, "s--", color=colors["hybrid"], label="Hybrid", lw=2)
    ax.loglog(hs, [li_pas] * len(hs), "^:", color=colors["passive"], label="Passive", lw=2)
    ax.set_title("Leakage index versus probe heat-transfer coefficient")
    ax.set_xlabel("Probe-gas heat-transfer coefficient h (W m$^{-2}$ K$^{-1}$)")
    ax.set_ylabel("Model-estimated Darcy leakage index (mL/min)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT_PREFIX + "figure4_leakage_h.png", dpi=300)
    plt.close(fig)
    print(f"[done] Saved {OUT_PREFIX}table2_outputs.csv, {OUT_PREFIX}updated_manuscript_sections.md, {OUT_PREFIX}figure2_vessel_temp.png, {OUT_PREFIX}thaw_zero_diagnostics.csv, {OUT_PREFIX}figure4_leakage_h.png")


def run_selfchecks():
    saved_opts = (P.freeze_bc, P.passive_model)
    P.freeze_bc, P.passive_model = "dirichlet", "gas_relax"
    try:
        return _run_selfchecks()
    finally:
        P.freeze_bc, P.passive_model = saved_opts


def _run_selfchecks():
    """Fast unit/behaviour checks of the numerical machinery (does not run the full protocol)."""
    ok = True
    # 1) conservation of the axisymmetric operator (rough variable k, bump touching the axis)
    nr, nz, dr, dz = 40, 50, 5e-4, 1e-3
    rng = np.random.default_rng(0)
    k = 0.5 + 4.0 * rng.random((nz, nr))
    T = np.zeros((nz, nr)); T[15:35, 0:20] = 100.0 * rng.random((20, 20))
    out = _conservative_diffusion(T, k, dr, dz)
    w = np.arange(nr, dtype=float) * dr * dr; w[0] = dr * dr / 8.0      # axis cell: radius dr/2
    tot, scale = float(np.sum(w[None, :] * out)), float(np.sum(np.abs(w[None, :] * out)))
    rel = (abs(tot) / scale) if scale > 0.0 else 0.0
    good = rel < 1e-12; ok &= good
    print(f"[selfcheck] operator conservation (variable k, axis included): relative residual {rel:.2e} -> {'PASS' if good else 'FAIL'}")
    # 2) uniform field is invariant
    mx = float(np.max(np.abs(_conservative_diffusion(np.full((nz, nr), 37.0), k, dr, dz))))
    good = mx == 0.0; ok &= good
    print(f"[selfcheck] uniform field: max |div| = {mx:.1e} -> {'PASS' if good else 'FAIL'}")
    # 3) bounds + no boundary jumps on a short protocol (reduced durations, restored afterwards)
    saved = (P.t_freeze, P.t_thaw, P.t_freeze2, P.t_thaw2, P.t_hybrid_active, P.rate_window, P.min_rate_window)
    P.t_freeze = P.t_thaw = P.t_freeze2 = P.t_thaw2 = 12.0; P.t_hybrid_active = 4.0; P.rate_window = 3.0; P.min_rate_window = 0.5
    try:
        res = {m_: run_protocol(m_) for m_ in ("passive", "active", "hybrid")}
    finally:
        P.t_freeze, P.t_thaw, P.t_freeze2, P.t_thaw2, P.t_hybrid_active, P.rate_window, P.min_rate_window = saved
    ok &= check_bounds(res)
    good = all(res[m_]["metrics"][rv]["max_T"] >= res[m_]["metrics"][rv]["peak_T"] - 1e-9 for m_ in res for rv in VESSELS)
    ok &= good
    print(f"[selfcheck] max vessel T >= T at peak ETSS for all runs -> {'PASS' if good else 'FAIL'}")
    Tt = np.array([-20.0, 10.0, 37.0, -5.0]); hf = np.array([True, True, False, False])
    pf, p0 = props(Tt, hf)[3], props(Tt)[3]
    good = bool(pf[0] == 0.0 and pf[1] == 0.0 and pf[2] == P.w_b and pf[3] == 0.0 and p0[1] == P.w_b); ok &= good
    print(f"[selfcheck] stasis: frozen-flagged nodes never perfuse, never-frozen nodes perfuse above 0 C -> {'PASS' if good else 'FAIL'}")
    good = all(res[m_]["checks"]["frozen_nodes"] > 0 for m_ in res); ok &= good
    print(f"[selfcheck] has_frozen flags nodes in every protocol -> {'PASS' if good else 'FAIL'}")
    gt = [_gas_temperature("passive", True, t_, 600.0) for t_ in (0.0, 60.0, 300.0)]
    good = ((P.tau_probe <= 0.0 and all(v is None for v in gt)) or
            (abs(gt[0] - P.T_probe_freeze) < 1e-9 and gt[0] < gt[1] < gt[2] <= P.Ta))
    good = bool(good and _gas_temperature("active", False, 0.0, 600.0) is None); ok &= good
    print(f"[selfcheck] residual probe cooling: continuous at thaw onset and relaxing toward Ta -> {'PASS' if good else 'FAIL'}")
    g_ = _grid()
    good = bool(np.all(g_["heat_geom"][g_["surface"]] > 0.0)); ok &= good
    print(f"[selfcheck] every probe-surface cell has an exposed face (heat_geom > 0) -> {'PASS' if good else 'FAIL'}")
    rob = _heat_step_factor(P.h_gas)
    good = rob <= 0.2; ok &= good
    print(f"[selfcheck] probe heating step factor h*dt*(A/V)max/(rho c) = {rob:.3f} (<= 0.2) -> {'PASS' if good else 'FAIL'}")
    print("[selfcheck] ALL PASS" if ok else "[selfcheck] FAILURES — do not use results")
    return ok


def thaw_scan(workers=1, quick=False):
    """Scan the probe-gas coefficient h; report the highest vessel temperature reached during thaw.

    Answers, for the current T_probe_active: for which h do the 5 and 10 mm vessels stay strictly below 0 C
    throughout both thaw phases? Passive is included for reference. Nothing is forced or tuned.
    """
    check_setup()
    hs = np.logspace(1.0, 3.7, 4 if quick else 10)   # ~10-5000 W/m^2/K
    jobs = [("passive", None, True)] + [(mode, float(h_), True) for h_ in hs for mode in ("active", "hybrid")]
    print(f"[thaw-scan] {len(jobs)} runs ({workers} worker(s)), T_gas = {P.T_probe_active:g} C")
    runs = _map_jobs(jobs, workers)
    rows = [["mode", "h_gas_W_m2K", "T_gas_C", "vessel_mm", "max_T_thaw_C", "below_0_throughout_thaw"]]
    ok_h = {"active": [], "hybrid": []}
    for (mode, h_, _), res in zip(jobs, runs):
        both = True
        for rv in VESSELS:
            t_ = res["metrics"][rv]["max_T_thaw"]
            both = both and (t_ < 0.0)
            rows.append([mode, "" if h_ is None else f"{h_:.1f}", "" if mode == "passive" else f"{P.T_probe_active:g}",
                         f"{rv*1e3:.0f}", f"{t_:.2f}", "Yes" if t_ < 0.0 else "No"])
        if mode in ok_h and both:
            ok_h[mode].append(h_)
    fn_out = f"{OUT_PREFIX}thaw_scan.csv"
    with open(fn_out, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print("\n=== THAW SCAN ===")
    for r_ in rows:
        print(" | ".join(r_))
    p_ = runs[0]["metrics"]
    print("[thaw-scan] passive max vessel T during thaw: " + ", ".join(f"{int(rv*1000)} mm {p_[rv]['max_T_thaw']:.2f} C" for rv in VESSELS))
    for mode, lst in ok_h.items():
        if lst:
            print(f"[thaw-scan] {mode}: highest scanned h keeping both vessels < 0 C throughout thaw: {max(lst):.0f} W/m2K "
                  f"(scanned {hs[0]:.0f}-{hs[-1]:.0f}; check the CSV for monotonicity)")
        else:
            print(f"[thaw-scan] {mode}: no scanned h in {hs[0]:.0f}-{hs[-1]:.0f} W/m2K keeps both vessels < 0 C throughout thaw "
                  f"at T_gas = {P.T_probe_active:g} C")
    print(f"[done] Saved {fn_out}")


def convergence_study(mode="active", max_ring_gb=6.0):
    """dt and grid convergence of the headline outputs for one protocol (slow; optional).

    Domain: r in [0, R_max], z in [-Z_max, Z_max] (60 mm each), so dr = 60/(nr-1) mm and dz = 120/(nz-1) mm.
    On-node grids place both vessels (r = 5 and 10 mm) and z = 3 mm exactly on nodes when nr-1 is a multiple of 12
    and nz-1 is a multiple of 40: 121x241 (0.5 mm cells) and 241x481 (0.25 mm cells) qualify, so differences between
    them reflect resolution, not vessel-sampling offset. The default grid is included for reference only.

    Explicit stability caps dt (about 0.0083 s at 121x241 and 0.0021 s at 241x481), hence the smaller dt there.
    The rolling rate window stores (rate_window/dt + 1) full-field snapshots; a case needing more than max_ring_gb
    GB for that buffer is skipped (241x481 at dt = 0.002 needs about 14 GB), and the finest case actually run
    becomes the reference.
    """
    cases = [("on-node 61x121 dt=0.01", 61, 121, 0.01),
             ("on-node 121x241 dt=0.005", 121, 241, 0.005),
             ("on-node 121x241 dt=0.0025", 121, 241, 0.0025),
             ("on-node 181x361 dt=0.003", 181, 361, 0.003)]
    saved = (P.nr, P.nz, P.dt)
    out = []
    try:
        for label, nr, nz, dt in cases:
            ring_mb = (int(round(P.rate_window / dt)) + 1) * len(VESSELS) * 8 / 1e6
            if ring_mb / 1e3 > max_ring_gb:
                print(f"[convergence] skipping {label}: vessel buffer needs {ring_mb:.1f} MB", flush=True)
                continue
            P.nr, P.nz, P.dt = nr, nz, dt
            _GRID.clear()
            check_setup()
            print(f"[convergence] {mode}: {label} (vessel ring {ring_mb:.2f} MB)", flush=True)
            out.append((label, run_protocol(mode, vessel_only_ring=True)))
    finally:
        P.nr, P.nz, P.dt = saved
        _GRID.clear()
    if not out:
        print(f"[convergence] No case ran (all exceeded max_ring_gb={max_ring_gb:g} GB).")
        return
    ref = out[-1][1]
    print(f"[convergence] reference (finest case run): {out[-1][0]}")
    keys = (("ETSS_MPa", lambda m, r_: m["pps_max"] / 1e6), ("max_rate_C_min", lambda m, r_: m["max_rewarming_rate_min"]),
            ("D_vasc", lambda m, r_: m["D_vasc_max"]),
            ("D_par", lambda m, r_: m["D_par_max"]), ("D_par_unclipped", lambda m, r_: m["D_par_unclipped_max"]),
            ("D_vasc_unclipped", lambda m, r_: m["D_vasc_unclipped_max"]), ("LI_mL_min", lambda m, r_: m["LI"]))
    rows = [["case", "vessel_mm", "quantity", "value", "rel_diff_vs_finest", "final_vessel_T_C"]]
    for label, res in out:
        for rv in VESSELS:
            for qn, fn in keys:
                v, vr = fn(res["metrics"][rv], None), fn(ref["metrics"][rv], None)
                rel = abs(v - vr) / max(abs(vr), 1e-30)
                rows.append([label, f"{rv*1e3:.0f}", qn, f"{v:.6g}", f"{rel:.3e}", f"{res['final_vessel_T'][rv]:.3f}"])
    fn_out = f"{OUT_PREFIX}convergence_{mode}_window{P.rate_window:g}s.csv"
    with open(fn_out, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print("\n=== CONVERGENCE (relative difference vs finest grid) ===")
    for r_ in rows[1:]:
        print(" | ".join(r_))
    print(f"[done] Saved {fn_out}")




def _rankdata(x):
    """Simple average-rank helper (no scipy dependency required)."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x)
    ranks = np.empty_like(x, dtype=float)
    ranks[order] = np.arange(1, len(x) + 1, dtype=float)
    return ranks


def _spearman(x, y):
    rx, ry = _rankdata(x), _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 1e-30 else 0.0


def _eval_trace_etss(times_s, temps_C, n_steps, dt_trace, rate_window_s, T_frac_hi, T_frac_lo,
                     E_scale, beta_T, L_ref, sigma_t_par, sigma_t_vasc, k0, kmax, dP_pa, mu_blood, L_char,
                     alpha_f=None, min_rate_window_s=None, exponent=None):
    """Vectorised post-processing of a vessel temperature trace; mirrors the solver's definitions."""
    af = ALPHA_F if alpha_f is None else alpha_f
    ex = P.D_exponent if exponent is None else exponent
    n1, n2, n3, n4 = n_steps
    min_w = rate_window_s if min_rate_window_s is None else min_rate_window_s
    win_n = max(1, int(round(rate_window_s / dt_trace)))
    dT_dt = np.zeros_like(temps_C)
    for a, b, last in ((n1, n2, False), (n3, n4, True)):
        t0, t1 = a * P.dt, b * P.dt
        ph = np.flatnonzero((times_s >= t0 - 1e-6) & (times_s <= t1 + 1e-6 if last else times_s < t1 - 1e-6))
        if ph.size == 0:
            continue
        i = ph[times_s[ph] - t0 >= min_w - 1e-6]
        j = np.maximum(i - win_n, ph[0])
        ok = i > j
        i, j = i[ok], j[ok]
        dT_dt[i] = np.maximum(0.0, (temps_C[i] - temps_C[j]) / (times_s[i] - times_s[j]))

    s_ = np.clip((temps_C - P.T_sol) / (P.T_liq - P.T_sol), 0.0, 1.0)
    frozen_frac = 1.0 - 0.5 * (1.0 - np.cos(np.pi * s_))
    preload = P.pc_stress_frac * P.E_pc * P.eps_pc
    brittle = (temps_C >= T_frac_lo) & (temps_C <= T_frac_hi)
    kv = E_scale * E_of_T(temps_C) * beta_T * (L_ref ** 2) / af
    shock = np.where(brittle, kv * P.chi_warm * dT_dt * frozen_frac, 0.0)
    pps_max = float(np.max(preload * frozen_frac + shock))
    d_par = float(np.clip(max(pps_max / sigma_t_par - 1.0, 0.0) ** ex, 0.0, 1.0))
    d_vasc_u = max(pps_max / sigma_t_vasc - 1.0, 0.0) ** ex
    d_vasc = float(min(d_vasc_u, 1.0))
    ep = _permeability(d_vasc, k0, kmax)
    li = (ep * P.vessel_area * dP_pa) / (mu_blood * L_char) * 60.0 * 1e6
    return pps_max, d_vasc, d_vasc_u, ep, li, d_par


# (name, rate window s, minimum elapsed thaw time s)
ANALYSES = (("primary_30s", 30.0, 30.0), ("early_1s", 1.0, 1.0))


def _trace_row(res, rv, rw, mrw, **kw):
    t_s = res["full_v_times_s"]
    return _eval_trace_etss(
        t_s, res["full_v_T"][rv], res["n_steps"], float(np.median(np.diff(t_s))), rw,
        kw.get("thi", P.T_frac_hi), P.T_frac_lo, kw.get("es", 1.0), 6.0e-5, kw.get("lr", P.L_ref),
        kw.get("stp", P.sigma_t), kw.get("stv", P.sigma_t_vasc), P.k0, kw.get("km", P.kmax),
        P.dP, P.mu_blood, P.L_char, min_rate_window_s=mrw, exponent=kw.get("ex"))


def run_sensitivity_tables(results):
    """One-at-a-time sweeps under BOTH analyses, plus window x brittle-limit grid."""
    rows = [["analysis", "sweep", "value", "mode", "vessel_mm", "ETSS_MPa", "D_par", "D_vasc",
             "D_vasc_unclipped", "LI_mL_min", "D_par_unclipped", "D_par_saturated", "D_vasc_saturated"]]

    def add(an, sw, val, mode, rv, rw, mrw, **kw):
        pps, dv, dvu, _, li, dp = _trace_row(results[mode], rv, rw, mrw, **kw)
        rows.append([an, sw, val, mode, f"{rv*1e3:.0f}", f"{pps/1e6:.4g}", f"{dp:.4g}", f"{dv:.4g}",
                     f"{dvu:.4g}", f"{li:.4g}",
                     f"{max(pps / kw.get('stp', P.sigma_t) - 1.0, 0.0) ** kw.get('ex', P.D_exponent):.4g}",
                     "Yes" if dp >= 1.0 - 1e-12 else "No", "Yes" if dv >= 1.0 - 1e-12 else "No"])

    for mode in results:
        for rv in VESSELS:
            for an, rw, mrw in ANALYSES:
                add(an, "baseline", "", mode, rv, rw, mrw)
                for lr in P.L_ref_sweep_m:
                    add(an, "L_ref_mm", lr * 1e3, mode, rv, rw, mrw, lr=lr)
                for es in P.E_scale_sweep:
                    add(an, "K_v_scale", es, mode, rv, rw, mrw, es=es)
                for v in P.sigma_t_sweep_mpa:
                    add(an, "sigma_t_par_MPa", v, mode, rv, rw, mrw, stp=v * 1e6)
                for v in P.sigma_t_vasc_sweep_mpa:
                    add(an, "sigma_t_vasc_MPa", v, mode, rv, rw, mrw, stv=v * 1e6)
                for km in P.kmax_sweep:
                    add(an, "kmax_m2", km, mode, rv, rw, mrw, km=km)
                for ex in P.D_exponent_sweep:
                    add(an, "D_exponent", ex, mode, rv, rw, mrw, ex=ex)
            for rw in P.rate_window_sweep_s:
                for thi in P.T_frac_hi_sweep_C:
                    for an, mrw in (("exclude_full_window", rw), ("include_from_1s", 1.0)):
                        add(an, "window_s|T_hi_C", f"{rw:g}|{thi:g}", mode, rv, rw, mrw, thi=thi)
    fn = f"{OUT_PREFIX}sensitivity_tables_r2.csv"
    with open(fn, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[done] Saved {fn}")


def _brittle_dwell_s(res, rv):
    """Total time (all phases) the sampled node spends inside [T_frac_lo, T_frac_hi]."""
    t_s, T_v = res["full_v_times_s"], res["full_v_T"][rv]
    inside = (T_v >= P.T_frac_lo) & (T_v <= P.T_frac_hi)
    return float(np.count_nonzero(inside) * np.median(np.diff(t_s)))


def export_thermal_history(res, fn):
    """Modeled 5/10 mm temperature history (for qualitative comparison with published thermometry only)."""
    with open(fn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_s", "T_5mm_C", "T_10mm_C"])
        w.writerows(zip(res["full_v_times_s"], res["full_v_T"][0.005], res["full_v_T"][0.010]))


def _sweep_job(args):
    label, mode, overrides, base = args
    for k_, v_ in {**base, **overrides}.items():
        setattr(P, k_, v_)
    _GRID.clear()
    print(f"[sweep] {label}: {mode}", flush=True)
    res = run_protocol(mode, vessel_only_ring=True)
    out = []
    for rv in VESSELS:
        m = res["metrics"][rv]
        for an, rw, mrw in ANALYSES:
            pps, dv, dvu, _, li, dp = _trace_row(res, rv, rw, mrw)
            out.append([label, mode, an, f"{rv*1e3:.0f}", f"{pps/1e6:.4g}", f"{dp:.4g}", f"{dv:.4g}",
                        f"{dvu:.4g}", f"{li:.4g}", f"{m['max_T_thaw']:.2f}", f"{m['max_rate_early_min']:.4g}",
                        f"{max(pps / P.sigma_t - 1.0, 0.0) ** P.D_exponent:.4g}",
                        "Yes" if dp >= 1.0 - 1e-12 else "No", "Yes" if dv >= 1.0 - 1e-12 else "No",
                        f"{m['max_rewarming_rate_min']:.4g}", f"{_brittle_dwell_s(res, rv):.1f}"])
    if mode == "passive" and (label == "baseline" or label.startswith("passive_model=")):
        export_thermal_history(res, f"{OUT_PREFIX}passive_history_{label.split('=')[-1]}.csv")
    for k_, v_ in base.items():
        setattr(P, k_, v_)
    _GRID.clear()
    return out


def protocol_sweeps(workers=1):
    """Sweeps that need new simulations: h, tau, hybrid schedule, passive model, BC type, heat sink."""
    base = {k_: getattr(P, k_) for k_ in _OVR}
    modes = ("active", "hybrid", "passive")
    cases = [("baseline", modes, {})]
    cases += [(f"h={h:g}", modes, {"h_gas": float(h)}) for h in (100, 500, 2000, 5000)]
    cases += [(f"tau={t:g}", ("hybrid", "passive"), {"tau_probe": float(t)}) for t in (0, 30, 300)]
    cases += [(f"hybrid_window={w:g}", ("hybrid",), {"t_hybrid_active": float(w)}) for w in (60, 150)]
    cases += [("release_60s_final_only", ("hybrid",), {"t_hybrid_active": 60.0, "hybrid_only_final": True})]
    cases += [(f"passive_model={p}", ("passive",), {"passive_model": p}) for p in ("shaft_cond", "insulated")]
    cases += [("freeze_bc=robin", modes, {"freeze_bc": "robin"})]
    cases += [("wall_no_sink", modes, {"sample_wall": True}),
              ("wall_heat_sink", modes, {"sample_wall": True, "vessel_heatsink": True})]
    jobs = [(label, m, ov, base) for label, ms, ov in cases for m in ms]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            done = list(ex.map(_sweep_job, jobs))
    else:
        done = [_sweep_job(j) for j in jobs]
    fn = f"{OUT_PREFIX}protocol_sweeps.csv"
    with open(fn, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case", "mode", "analysis", "vessel_mm", "ETSS_MPa", "D_par", "D_vasc",
                    "D_vasc_unclipped", "LI_mL_min", "max_T_thaw_C", "max_early_rate_C_min",
                    "D_par_unclipped", "D_par_saturated", "D_vasc_saturated", "max_rate_C_min", "brittle_dwell_s"])
        for block_ in done:
            w.writerows(block_)
    print(f"[done] Saved {fn}")


def analytical_cylinder_stress(results):
    """Long-cylinder thermoelastic hoop stress check (Reviewer #4) on the axial midplane radial profile."""
    g = _grid()
    r = g["r"]
    in_tissue = r >= P.r_probe
    rt = r[in_tissue]
    r_in, r_out = float(rt[0]), float(rt[-1])
    rows = [["mode", "snapshot", "max_hoop_stress_MPa", "r_at_max_mm", "dist_from_surface_mm", "T_at_max_C", "nu_poisson",
             "hoop_at_r5mm_MPa", "hoop_at_r10mm_MPa"]]
    for mode, res in results.items():
        for snap, prof in res.get("midplane_profiles", {}).items():
            Tt = prof[in_tissue]
            # frozen annulus contiguous with the probe; the thawed rim/tissue carries no thermal strain here
            frozen_mask = np.logical_and.accumulate(Tt <= P.T_sol)
            if np.count_nonzero(frozen_mask) < 3:
                rows.append([mode, snap, "0", "nan", "nan", "nan", f"{P.nu_poisson:g}", "nan", "nan"])
                continue
            n_f = int(np.count_nonzero(frozen_mask))
            r_out = float(rt[n_f - 1])
            dT = np.where(frozen_mask, Tt - P.T_sol, 0.0)     # stress-free reference = solidus
            integrand = dT * rt
            cum = np.zeros_like(rt)
            cum[1:] = np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * (rt[1:] - rt[:-1]))
            total_int = float(cum[n_f - 1])
            E_arr = E_of_T(Tt)
            geom_term = ((rt ** 2 + r_in ** 2) / (rt ** 2 * max(r_out ** 2 - r_in ** 2, 1e-18))) * total_int
            sigma_theta = (E_arr * 6.0e-5 / (1.0 - P.nu_poisson)) * (cum / np.maximum(rt ** 2, 1e-18) + geom_term - dT)
            sigma_theta = np.where(frozen_mask, sigma_theta, 0.0)
            i_max = int(np.argmax(sigma_theta))
            rows.append([mode, snap, f"{sigma_theta[i_max]/1e6:.4g}", f"{rt[i_max]*1e3:.3f}",
                         f"{(rt[i_max]-P.r_probe)*1e3:.3f}", f"{Tt[i_max]:.2f}", f"{P.nu_poisson:g}",
                         *[f"{np.interp(rv, rt, sigma_theta)/1e6:.4g}" if rv <= r_out else "nan" for rv in VESSELS]])
    fn = f"{OUT_PREFIX}analytical_cylinder_stress.csv"
    with open(fn, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[done] Saved {fn}")
    return rows


def export_early_thaw_traces(results):
    """Export 0-60 s probe-surface and 5/10 mm vessel temperature & rewarming-rate traces (Reviewer #4)."""
    rows = [["mode", "phase", "t_since_thaw_s", "T_probe_surface_mean_C", "T_5mm_C", "T_10mm_C",
             "rate_probe_surface_C_min", "rate_5mm_C_min"]]
    for mode, res in results.items():
        for rec in res.get("early_traces", []):
            rows.append([mode, rec[0], f"{rec[1]:.3f}", f"{rec[2]:.3f}", f"{rec[3]:.3f}",
                         f"{rec[4]:.3f}", f"{rec[5]:.3f}", f"{rec[6]:.3f}"])
    fn = f"{OUT_PREFIX}early_thaw_traces.csv"
    with open(fn, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[done] Saved {fn}")

    if "--noshow" not in sys.argv or True:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=150)
        for mode, res in results.items():
            tr = [r for r in res.get("early_traces", []) if r[0] == "Thaw 1"]
            if not tr:
                continue
            ts = [r[1] for r in tr]
            axes[0].plot(ts, [r[2] for r in tr], label=f"{mode} (probe surface)")
            axes[0].plot(ts, [r[3] for r in tr], linestyle="--", label=f"{mode} (5 mm)")
            axes[1].plot(ts, [r[6] for r in tr], label=f"{mode} (5 mm rate)")
        axes[0].set_xlabel("Time since Thaw 1 onset (s)")
        axes[0].set_ylabel("Temperature (°C)")
        axes[0].set_title(f"Early-thaw temperature (freeze_bc={P.freeze_bc}, passive={P.passive_model})")
        axes[0].legend(fontsize=7)
        axes[1].set_xlabel("Time since Thaw 1 onset (s)")
        axes[1].set_ylabel("Rewarming rate (°C/min)")
        axes[1].set_title("5-mm node early-thaw rewarming rate")
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig_fn = f"{OUT_PREFIX}early_thaw_traces.png"
        fig.savefig(fig_fn)
        plt.close(fig)
        print(f"[done] Saved {fig_fn}")


def run_paired_monte_carlo(results, n_samples=1000, seed=42):
    """Paired Tier-1 Monte Carlo UQ across active/hybrid/passive using saved thermal histories."""
    rng = np.random.default_rng(seed)
    L_ref_s = rng.uniform(0.005, 0.015, n_samples)
    E_scale_s = rng.uniform(0.5, 1.5, n_samples)
    beta_s = rng.uniform(4.0e-5, 8.0e-5, n_samples)
    thi_s = rng.choice(np.array([-20.0, -40.0, -60.0]), size=n_samples)
    rw_s = rng.choice(np.array([1.0, 2.0, 5.0, 10.0, 30.0]), size=n_samples)
    stv_s = 10.0 ** rng.uniform(np.log10(0.30e6), np.log10(2.00e6), n_samples)
    stp_s = 10.0 ** rng.uniform(np.log10(0.132e6), np.log10(1.00e6), n_samples)
    kmax_s = 10.0 ** rng.uniform(-14.0, -10.0, n_samples)
    dP_s = rng.uniform(60.0, 100.0, n_samples) * 133.322
    Lchar_s = rng.uniform(0.002, 0.006, n_samples)

    store = {m: {rv: {"etss": np.zeros(n_samples), "li": np.zeros(n_samples),
                      "exc": np.zeros(n_samples, dtype=bool), "sat": np.zeros(n_samples, dtype=bool)}
                 for rv in VESSELS} for m in results}

    for mode, res in results.items():
        t_s = res["full_v_times_s"]
        dt_tr = float(np.median(np.diff(t_s))) if len(t_s) > 1 else 0.5
        n_steps = res["n_steps"]
        for rv in VESSELS:
            T_v = res["full_v_T"][rv]
            for i in range(n_samples):
                pps, dv, _, _, li, _ = _eval_trace_etss(
                    t_s, T_v, n_steps, dt_tr, float(rw_s[i]), float(thi_s[i]), P.T_frac_lo,
                    float(E_scale_s[i]), float(beta_s[i]), float(L_ref_s[i]),
                    float(stp_s[i]), float(stv_s[i]), P.k0, float(kmax_s[i]),
                    float(dP_s[i]), P.mu_blood, float(Lchar_s[i]), min_rate_window_s=1.0
                )
                store[mode][rv]["etss"][i] = pps / 1e6
                store[mode][rv]["li"][i] = li
                store[mode][rv]["exc"][i] = pps > stv_s[i]
                store[mode][rv]["sat"][i] = dv >= 1.0 - 1e-12

    rows = [["mode", "vessel_mm", "n", "ETSS_median_MPa", "ETSS_IQR_lo", "ETSS_IQR_hi",
             "P_exceed_vasc", "P_D_saturated", "LI_median_mL_min", "P_active_gt_passive_ETSS", "P_active_gt_passive_LI"]]
    for mode in results:
        for rv in VESSELS:
            d = store[mode][rv]
            q25, q50, q75 = np.percentile(d["etss"], [25, 50, 75])
            li50 = float(np.median(d["li"]))
            if "active" in store and "passive" in store and mode == "active":
                pa_e = float(np.mean(store["active"][rv]["etss"] > store["passive"][rv]["etss"] + 1e-12))
                pa_l = float(np.mean(store["active"][rv]["li"] > store["passive"][rv]["li"] * (1.0 + 1e-9)))
                pa_e_s, pa_l_s = f"{pa_e:.3f}", f"{pa_l:.3f}"
            else:
                pa_e_s, pa_l_s = "", ""
            rows.append([mode, f"{rv*1e3:.0f}", str(n_samples), f"{q50:.4g}", f"{q25:.4g}", f"{q75:.4g}",
                         f"{float(np.mean(d['exc'])):.3f}", f"{float(np.mean(d['sat'])):.3f}",
                         f"{li50:.4g}", pa_e_s, pa_l_s])
    fn = f"{OUT_PREFIX}mc_summary.csv"
    with open(fn, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"[done] Saved {fn}")

    # Spearman rank sensitivities for active at 5 mm
    if "active" in store and 0.005 in store["active"]:
        y_e = store["active"][0.005]["etss"]
        y_l = store["active"][0.005]["li"]
        params = [("L_ref", L_ref_s), ("E_scale", E_scale_s), ("beta_T", beta_s),
                  ("T_frac_hi", thi_s), ("rate_window_s", rw_s),
                  ("sigma_t_vasc", stv_s), ("kmax", kmax_s), ("dP", dP_s), ("L_char", Lchar_s)]
        srows = [["parameter", "spearman_ETSS_5mm_active", "spearman_LI_5mm_active"]]
        for name, arr in params:
            srows.append([name, f"{_spearman(arr, y_e):.3f}", f"{_spearman(arr, y_l):.3f}"])
        sfn = f"{OUT_PREFIX}mc_spearman_sensitivity.csv"
        with open(sfn, "w", newline="") as f:
            csv.writer(f).writerows(srows)
        print(f"[done] Saved {sfn}")


if __name__ == "__main__":
    def _arg_value(flag):
        idx = sys.argv.index(flag)
        if idx + 1 >= len(sys.argv) or sys.argv[idx + 1].startswith("--"):
            sys.exit(f"{flag} requires a value")
        return sys.argv[idx + 1]

    is_quick = "--quick" in sys.argv
    n_workers = int(_arg_value("--workers")) if "--workers" in sys.argv else 1
    if n_workers < 1:
        sys.exit("--workers must be >= 1")
    if "--h-gas" in sys.argv:
        P.h_gas = float(_arg_value("--h-gas"))
        if not P.h_gas > 0.0:
            sys.exit("--h-gas must be positive (W/m2/K)")
    if "--tau-probe" in sys.argv:
        P.tau_probe = float(_arg_value("--tau-probe"))
        if P.tau_probe < 0.0:
            sys.exit("--tau-probe must be >= 0 (seconds)")
    if "--min-rate-window" in sys.argv:
        P.min_rate_window = float(_arg_value("--min-rate-window"))
        if not P.min_rate_window > 0.0:
            sys.exit("--min-rate-window must be > 0 (seconds)")
    if "--t-gas" in sys.argv:
        P.T_probe_active = float(_arg_value("--t-gas"))
    if "--hybrid-window" in sys.argv:
        P.t_hybrid_active = float(_arg_value("--hybrid-window"))
        if not 0.0 < P.t_hybrid_active <= P.t_thaw:
            sys.exit("--hybrid-window must be in (0, t_thaw] seconds")
    if "--smoke" in sys.argv:
        P.t_freeze = P.t_thaw = P.t_freeze2 = P.t_thaw2 = 12.0
        P.t_hybrid_active, P.rate_window, P.min_rate_window = 4.0, 3.0, 0.5
        SMOKE, OUT_PREFIX = True, "SMOKE_"
        print("*** SMOKE MODE: durations reduced to 12 s per phase; outputs prefixed SMOKE_; NOT scientific results ***")
    if "--freeze-bc" in sys.argv:
        P.freeze_bc = _arg_value("--freeze-bc")
        if P.freeze_bc not in ("dirichlet", "robin"):
            sys.exit("--freeze-bc must be 'dirichlet' or 'robin'")
    if "--passive-model" in sys.argv:
        P.passive_model = _arg_value("--passive-model")
        if P.passive_model not in ("gas_relax", "shaft_cond", "insulated"):
            sys.exit("--passive-model must be 'gas_relax', 'shaft_cond', or 'insulated'")
    if "--vessel-heatsink" in sys.argv:
        P.vessel_heatsink = True
    if "--rate-window" in sys.argv:
        P.rate_window = float(_arg_value("--rate-window"))
        if not P.rate_window > 0.0:
            sys.exit("--rate-window must be > 0 (seconds)")
        P.min_rate_window = min(P.min_rate_window, P.rate_window)
    if "--selfcheck" in sys.argv:
        sys.exit(0 if run_selfchecks() else 1)
    if "--convergence" in sys.argv:
        i_ = sys.argv.index("--convergence")
        conv_mode = sys.argv[i_ + 1] if i_ + 1 < len(sys.argv) and not sys.argv[i_ + 1].startswith("--") else "active"
        convergence_study(conv_mode)
        sys.exit(0)
    if "--thaw-scan" in sys.argv:
        thaw_scan(workers=n_workers, quick=is_quick)
        sys.exit(0)
    if "--protocol-sweeps" in sys.argv:
        protocol_sweeps(workers=n_workers)
        sys.exit(0)
    if any(fl in sys.argv for fl in ("--early-traces", "--sensitivity-tables", "--mc", "--bc-compare")):
        check_setup()
        modes_r2 = ("active", "hybrid", "passive")
        res_r2 = {m: run_protocol(m, record_early_traces=("--early-traces" in sys.argv), record_midplane=True)
                  for m in modes_r2}
        analytical_cylinder_stress(res_r2)
        if "--early-traces" in sys.argv:
            export_early_thaw_traces(res_r2)
        if "--sensitivity-tables" in sys.argv:
            run_sensitivity_tables(res_r2)
        if "--mc" in sys.argv:
            n_mc = int(_arg_value("--mc"))
            run_paired_monte_carlo(res_r2, n_samples=n_mc)
        if "--bc-compare" in sys.argv:
            saved_bc = P.freeze_bc
            bc_rows = [["freeze_bc", "mode", "vessel_mm", "dist_from_surface_mm", "ETSS_MPa",
                        "max_rate_C_min", "max_rate_early_C_min", "D_vasc", "D_vasc_unclipped", "saturated", "LI_mL_min",
                        "ETSS_30s_trace_MPa", "ETSS_1s_trace_MPa", "D_par_1s", "D_vasc_1s", "LI_1s_mL_min"]]
            verdict = {}
            for fbc in ("dirichlet", "robin"):
                P.freeze_bc = fbc
                rr = res_r2 if fbc == saved_bc else {m: run_protocol(m, vessel_only_ring=True) for m in modes_r2}
                for m in modes_r2:
                    for rv in VESSELS:
                        mm = rr[m]["metrics"][rv]
                        e30 = _trace_row(rr[m], rv, 30.0, 30.0)
                        e1 = _trace_row(rr[m], rv, 1.0, 1.0)
                        verdict[(fbc, m, rv)] = (e30[0] / 1e6, e1[0] / 1e6)
                        bc_rows.append([fbc, m, f"{rv*1e3:.0f}", f"{mm['dist_from_surface_mm']:.1f}",
                                        f"{mm['pps_max']/1e6:.4g}", f"{mm['max_rewarming_rate_min']:.3g}",
                                        f"{mm['max_rate_early_min']:.3g}", f"{mm['D_vasc_max']:.4g}",
                                        f"{mm['D_vasc_unclipped_max']:.4g}", mm["D_vasc_saturated"], f"{mm['LI']:.4g}",
                                        f"{e30[0]/1e6:.4g}", f"{e1[0]/1e6:.4g}", f"{e1[5]:.4g}", f"{e1[1]:.4g}",
                                        f"{e1[4]:.4g}"])
            P.freeze_bc = saved_bc
            fn_bc = f"{OUT_PREFIX}bc_comparison.csv"
            with open(fn_bc, "w", newline="") as f:
                csv.writer(f).writerows(bc_rows)
            print(f"[done] Saved {fn_bc}")
            for rv in VESSELS:
                for m in modes_r2:
                    d30, d1 = verdict[("dirichlet", m, rv)]
                    r30, r1 = verdict[("robin", m, rv)]
                    flag = "EARLY PEAK PRESENT" if r1 > r30 * (1.0 + 1e-6) else "EARLY PEAK DISAPPEARS"
                    print(f"[early-thaw] {m} {rv*1e3:.0f} mm: 1 s ETSS dirichlet {d1:.3f} -> robin {r1:.3f} MPa "
                          f"(30 s: {d30:.3f} -> {r30:.3f}) | under robin: {flag}")
        check_damage_map_consistency(res_r2)
        export_thaw_zero_diagnostics(res_r2)
        sys.exit(0)
    if "--calibrate-isotherms" in sys.argv:
        i_ = sys.argv.index("--calibrate-isotherms")
        cal_csv = sys.argv[i_ + 1] if i_ + 1 < len(sys.argv) and not sys.argv[i_ + 1].startswith("--") else None
        calibrate_isotherms(cal_csv)
        sys.exit(0)
    generate_figures_and_table(quick=is_quick, workers=n_workers, include_damage_maps=("--damage-maps" in sys.argv))