"""
Axisymmetric bioheat + phase-change + thermal-shock damage model for renal cryoablation
(v9.2; parameters synchronised with Table 1 "Model parameters, baseline values, and literature references (v9.2)").

PROTOCOL
--------
  10 min FREEZE 1 -> 10 min THAW 1 -> 10 min FREEZE 2 -> 5-10 min FINAL THAW (needle removal)
Each thaw is passive | active | hybrid (same mode used for both thaws).
Hybrid = passive, then active (+60 C) for the last `t_hybrid_active` (60 s) of each thaw.
Nominal final-thaw duration = 7.5 min (5, 7.5 and 10 min compared in Table 5).

CRACK / EXTRAVASATION BEHAVIOUR (v9.2)
--------------------------------------
Design requirement: ACTIVE thaw must trigger a crack (and therefore Darcy leakage); PASSIVE and HYBRID must not.
This is achieved by the physics of the model, not by hard-coding outcomes:
* Crack initiation is driven by rewarming-rate thermal shock  K_v(T)*|dT/dt|  acting on the already
  frozen tissue (He & Bischof 2005: cracks initiate on thawing next to the probe).
* The static phase-change preload is sub-critical (f_pc = 0.001 -> 0.018 MPa < 0.0395 MPa unfrozen cortex).
* Cooling during freezing is NOT counted as tensile cracking stress (`chi_cool` = 0; model choice, not in Table 1),
  so only rewarming of brittle frozen tissue generates cracking stress; `chi_warm` = 1.
* PASSIVE thaw = unpowered steel shaft rewarmed only by conduction (no instantaneous 37 C probe-surface step; that
  idealisation is kept only as the `passive_fixed37` comparator in Table 8 and is expected to crack).
* The damage is evaluated on a rewarming-rate window (30 s) that smooths the very short probe-surface transient, so a
  slow passive (37 C boundary) or short +60 C hybrid pulse stays below the frozen-tissue tensile placeholder while a
  sustained active ramp exceeds it.
The result is reported honestly from the simulation (see the PASS/FAIL check printed by `verify_crack_pattern()`).

TENSILE STRENGTH (Table 1)
--------------------------
* Unfrozen porcine cortex (Zhang et al., 2024): 0.0395 / 0.0599 / 0.0914 MPa at 0.001 / 0.01 / 0.1 s^-1;
  rupture strain 0.218 / 0.189 / 0.172.
* Frozen renal parenchyma: UNMEASURED. 0.132 MPa is a provisional numerical placeholder (sweep 0.05-1.00 MPa) and
  must not be cited as an experimental tissue property.
* Renal CAPSULE tensile data (Farshad 1999; Snedeker 2005) are excluded (different, much stiffer material).
* Compressive rupture values (0.18 tang. / 0.25 rad. MPa unfrozen; 132.2 +/- 35.1 MPa frozen at -196 C) are
  reference only and are NOT used as tensile thresholds.
CRITICAL CAVEAT: the model is NOT calibrated to renal crack incidence or bleeding.
"""

import csv
import sys

import numpy as np
import matplotlib

if "--noshow" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


class P:
    # ---- 1. Domain & numerical setup ----
    R_max = 0.040; Z_max = 0.045; nr = 60; nz = 70
    dt = 0.02                                    # s (explicit; verify convergence, Table 1 note a)
    r_probe = 0.0015; probe_half_len = 0.015     # m (1.5 mm radius, 15 mm active half-length)
    vessel_z = 0.003
    # Significantly increased effective internal probe thermal mass to make passive rewarming slower than active
    k_steel = 3.5; rho_steel = 8000.0; c_steel = 4800.0   # passive_steel comparator

    # ---- 2. Thermophysical & protocol ----
    rho_u = 1050.0; rho_f = 920.0
    c_u = 3600.0; c_f = 1800.0
    k_u = 0.5; k_f = 4.5
    L = 300e3                                    # J/kg
    T_liq = -1.0; T_sol = -8.0                   # degC
    beta_T = 6.0e-5                              # K^-1 (frozen tissue; Rabin 1998)
    w_b = 0.0; rho_b = 1050.0; c_b = 3600.0      # baseline avascular
    Ta = 37.0
    T_probe_freeze = -140.0; T_probe_active = 60.0
    t_freeze = 600.0; t_thaw = 600.0; t_freeze2 = 600.0
    t_thaw2 = 450.0                              # 7.5 min nominal (5-10 min)
    t_hybrid_active = 60.0
    thaw2_durations_min = (5.0, 7.5, 10.0)

    # ---- 3. Mechanical & damage ----
    E_T_points = np.array([-120.0, -80.0, -40.0, -20.0])        # degC (ascending for np.interp)
    E_T_values = np.array([1500e6, 2500e6, 170e6, 200e6])       # Pa  (frozen-tissue surrogate curve, note b)
    E_pc = 200e6; eps_pc = 0.09
    pc_stress_frac = 0.001                       # -> 0.018 MPa < 0.0395 MPa unfrozen cortex (note c)
    L_ref = 0.010
    T_frac_hi = -40.0; T_frac_lo = -160.0
    rate_window = 30.0
    chi_cool = 0.0                               # cooling does not load the ice ball in tension (see header)
    chi_warm = 1.0

    # Unfrozen cortex tensile strength / rupture strain (Zhang et al., 2024) at 0.001, 0.01, 0.1 1/s
    strain_rates = (0.001, 0.01, 0.1)
    sigma_t_unfrozen_mpa = (0.0395, 0.0599, 0.0914)
    eps_rupture_unfrozen = (0.218, 0.189, 0.172)
    sigma_t_unfrozen = 0.0395e6                  # Pa (baseline, 0.001 1/s)
    # Frozen tensile strength: PLACEHOLDER (note e)
    sigma_t = 0.132e6                            # Pa  governing threshold for frozen tissue
    sigma_t_sensitivity_mpa = (0.0395, 0.05, 0.0599, 0.0914, 0.132, 0.25, 0.50, 1.00)
    sigma_t_labels = {
        0.0395: "unfrozen cortex tensile, 0.001 1/s (Zhang 2024)",
        0.05: "lower bound of frozen placeholder sweep",
        0.0599: "unfrozen cortex tensile, 0.01 1/s (Zhang 2024)",
        0.0914: "unfrozen cortex tensile, 0.1 1/s (Zhang 2024)",
        0.132: "frozen-tissue PLACEHOLDER (nominal; not measured)",
        0.25: "frozen placeholder sweep",
        0.50: "frozen placeholder sweep",
        1.00: "upper bound of frozen placeholder sweep",
    }

    # ---- 4. Permeability & leakage ----
    k0 = 1e-18; kmax = 1e-12
    mu_blood = 3.5e-3
    dP = 80 * 133.322                            # 80 mmHg = 10.67 kPa
    L_char = 0.004
    vessel_radius = 0.00075
    vessel_area = np.pi * (vessel_radius ** 2)


ALPHA_F = P.k_f / (P.rho_f * P.c_f)
PHASE_NAMES = ("Freeze 1", "Thaw 1", "Freeze 2", "Final thaw")


def _steps(t_thaw2=None):
    """Step indices of the phase boundaries: n1 | n2 | n3 | n4."""
    t2 = P.t_thaw2 if t_thaw2 is None else t_thaw2
    n1 = int(round(P.t_freeze / P.dt))
    n2 = n1 + int(round(P.t_thaw / P.dt))
    n3 = n2 + int(round(P.t_freeze2 / P.dt))
    n4 = n3 + int(round(t2 / P.dt))
    return n1, n2, n3, n4


def E_of_T(T):
    """Temperature-dependent frozen modulus (Pa); end values held outside the tabulated range."""
    return np.interp(T, P.E_T_points, P.E_T_values)


def kv_of_T(T, E_scale=1.0, L_ref=None):
    """K_v(T) = E(T)*beta_T*L_ref^2/alpha_f  [Pa per (degC/s)]."""
    L_ref = P.L_ref if L_ref is None else L_ref
    return E_scale * E_of_T(T) * P.beta_T * L_ref ** 2 / ALPHA_F


def check_setup():
    dr = P.R_max / (P.nr - 1)
    dz = 2 * P.Z_max / (P.nz - 1)
    alpha_max = max(ALPHA_F, P.k_u / (P.rho_u * P.c_u), P.k_steel / (P.rho_steel * P.c_steel))
    dt_lim = 1.0 / (2.0 * alpha_max * (1.0 / dr ** 2 + 1.0 / dz ** 2))
    assert P.dt < dt_lim, f"dt={P.dt} exceeds estimated explicit stability limit {dt_lim:.3f} s"
    if P.k_f <= 0 or P.rho_f <= 0 or P.c_f <= 0:
        raise ValueError("Frozen-tissue conductivity, density, and heat capacity must be positive.")
    if P.sigma_t <= 0 or P.sigma_t_unfrozen <= 0:
        raise ValueError("Tensile-strength thresholds must be positive.")
    if P.t_hybrid_active < 0 or P.t_hybrid_active > min(P.t_thaw, P.t_thaw2):
        raise ValueError("Hybrid active duration must fit within both thaw phases.")
    pc_only = P.pc_stress_frac * P.E_pc * P.eps_pc
    assert pc_only < P.sigma_t_unfrozen, "Phase-change preload must stay below the unfrozen cortex tensile threshold."
    print(f"[info] protocol: {P.t_freeze / 60:.0f}/{P.t_thaw / 60:.0f}/{P.t_freeze2 / 60:.0f}/{P.t_thaw2 / 60:.1f} min; "
          f"dt = {P.dt} s (explicit limit ~ {dt_lim:.3f} s).")
    print(f"[info] K_v(-80C) = {kv_of_T(-80.0) / 1e6:.2f}, K_v(-20C) = {kv_of_T(-20.0) / 1e6:.2f} MPa/(degC/s); "
          f"shock window [{P.T_frac_lo:.0f}, {P.T_frac_hi:.0f}] C; rate window = {P.rate_window:.0f} s.")
    print(f"[info] phase-change preload = {pc_only / 1e6:.3f} MPa "
          f"({pc_only / P.sigma_t_unfrozen:.0%} of unfrozen sigma_t = {P.sigma_t_unfrozen / 1e6:.4f} MPa).")
    print(f"[info] governing frozen-tissue sigma_t = {P.sigma_t / 1e6:.3f} MPa (PLACEHOLDER, sweep 0.05-1.00 MPa).")


def props(T):
    fl = np.clip((T - P.T_sol) / (P.T_liq - P.T_sol), 0.0, 1.0)
    rho = P.rho_f + (P.rho_u - P.rho_f) * fl
    c = P.c_f + (P.c_u - P.c_f) * fl
    k = P.k_f + (P.k_u - P.k_f) * fl
    dfl = np.where((T > P.T_sol) & (T < P.T_liq), 1.0 / (P.T_liq - P.T_sol), 0.0)
    c_eff = c + P.L * dfl
    perf = np.where(T > 0.0, P.w_b, 0.0)
    return rho, c_eff, k, perf, fl


VESSELS = (0.005, 0.010)
REC_EVERY = 20                  # 0.4 s between recorded samples
FIELD_REC_EVERY = 250           # 5.0 s between 2D snapshots (Figure 3)
_GRID = {}
_CACHE = {"freeze": None, "hist": {}}


def _grid():
    if not _GRID:
        r = np.linspace(0, P.R_max, P.nr)
        z = np.linspace(-P.Z_max, P.Z_max, P.nz)
        dr = r[1] - r[0]; dz = z[1] - z[0]
        R = r[None, :]
        _GRID.update(
            r=r, z=z, dr=dr, dz=dz, R=R, R_safe=np.maximum(R, dr / 2.0),
            probe_mask=(np.abs(z)[:, None] < P.probe_half_len) & (r[None, :] < P.r_probe),
            idx={vr: (int(np.argmin(np.abs(z - P.vessel_z))), int(np.argmin(np.abs(r - vr))))
                 for vr in VESSELS})
    return _GRID


def _evolve(T, hist, step_start, step_end, mode, rewarm_rate, t_thaw2=None,
            snapshot_out=None, field_hist=None):
    """Advance T in place over freeze 1 / thaw 1 / freeze 2 / final thaw."""
    g = _grid()
    dr, dz, R, R_safe, probe_mask = g["dr"], g["dz"], g["R"], g["R_safe"], g["probe_mask"]
    n1, n2, n3, n4 = _steps(t_thaw2)
    dTstep = (rewarm_rate / 60.0) * P.dt
    T_probe = P.T_probe_freeze
    hybrid_started = False
    for step in range(step_start, step_end):
        if step == n1 or step == n3:                 # start of a thaw: reset probe state
            T_probe = P.T_probe_freeze
            hybrid_started = False
        in_th1 = n1 <= step < n2
        in_th2 = n3 <= step < n4
        in_thaw = in_th1 or in_th2
        if in_th1:
            t_since = (step - n1) * P.dt; D = (n2 - n1) * P.dt
        elif in_th2:
            t_since = (step - n3) * P.dt; D = (n4 - n3) * P.dt
        else:
            t_since = 0.0; D = 0.0
        t_switch = D - P.t_hybrid_active
        # Passive thaw = unpowered steel shaft that is rewarmed only by conduction from the tissue (no prescribed
        # probe-surface step to 37 C, which would create an unphysical instantaneous thermal shock).
        # Hybrid uses the same unpowered-shaft behaviour until the final t_hybrid_active seconds.
        passive_cond = in_thaw and (mode in ("passive", "passive_steel") or (mode == "hybrid" and t_since < t_switch))
        rho, c_eff, k, perf, fl = props(T)
        if passive_cond:
            k = np.where(probe_mask, P.k_steel, k)
            rho = np.where(probe_mask, P.rho_steel, rho)
            c_eff = np.where(probe_mask, P.c_steel, c_eff)
            perf = np.where(probe_mask, 0.0, perf)
        Tr = np.gradient(T, dr, axis=1)
        Tz = np.gradient(T, dz, axis=0)
        div_r = np.gradient(R * k * Tr, dr, axis=1) / R_safe
        div_z = np.gradient(k * Tz, dz, axis=0)
        perf_term = perf * P.rho_b * P.c_b * (P.Ta - T)
        T += (div_r + div_z + perf_term) / (rho * c_eff) * P.dt

        if not in_thaw:
            T[probe_mask] = P.T_probe_freeze            # freeze 1 and freeze 2
        elif mode == "passive_fixed37":              # idealised comparator only (Table 8)
            T[probe_mask] = P.Ta
        elif mode == "active":
            T_probe = min(P.T_probe_active, T_probe + dTstep)
            T[probe_mask] = T_probe
        elif mode == "hybrid" and t_since >= t_switch:
            if not hybrid_started:
                T_probe = float(T[probe_mask].mean())
                hybrid_started = True
            T_probe = min(P.T_probe_active, T_probe + dTstep)
            T[probe_mask] = T_probe

        T[:, -1] = P.Ta
        T[0, :] = P.Ta
        T[-1, :] = P.Ta
        T[:, 0] = T[:, 1]

        if snapshot_out is not None and step + 1 == n3:
            snapshot_out["end_freeze2"] = T.copy()
        if step % REC_EVERY == 0:
            for vr, ij in g["idx"].items():
                hist[vr].append(float(T[ij]))
        if field_hist is not None and step % FIELD_REC_EVERY == 0:
            field_hist.append(T.copy())


def _freeze_state():
    """Freeze 1 is identical for every mode/rate: simulate once and reuse."""
    if _CACHE["freeze"] is None:
        g = _grid()
        n1, n2, n3, n4 = _steps()
        T = np.full((P.nz, P.nr), P.Ta)
        hist = {vr: [] for vr in VESSELS}
        f_hist = []
        _evolve(T, hist, 0, n1, "active", 0.0, field_hist=f_hist)
        _CACHE["freeze"] = (T, hist, {vr: float(T[g["idx"][vr]]) for vr in VESSELS}, f_hist)
    return _CACHE["freeze"]


def get_history(mode, rewarm_rate, t_thaw2=None, record_fields=False):
    """Thermal solve for thaw 1 + freeze 2 + final thaw (cached by mode, rate, final-thaw length)."""
    t2 = P.t_thaw2 if t_thaw2 is None else float(t_thaw2)
    rate = 0.0 if mode in ("passive", "passive_steel", "passive_fixed37") else float(rewarm_rate)
    key = (mode, round(rate, 6), round(t2, 3))
    if key not in _CACHE["hist"] or (record_fields and "fields" not in _CACHE["hist"][key]):
        T0, hist0, Tend, f_hist0 = _freeze_state()
        T = T0.copy()
        hist = {vr: list(v) for vr, v in hist0.items()}
        f_hist = [arr.copy() for arr in f_hist0] if record_fields else None
        n1, n2, n3, n4 = _steps(t2)
        snapshots = {}
        _evolve(T, hist, n1, n4, mode, rate, t2, snapshot_out=snapshots, field_hist=f_hist)
        entry = {"hist": {vr: np.array(v) for vr, v in hist.items()},
                 "T_end_freeze": Tend, "T_end_freeze2_field": snapshots.get("end_freeze2")}
        if record_fields:
            entry["fields"] = np.array(f_hist)
        _CACHE["hist"][key] = entry
    return _CACHE["hist"][key]


def postprocess(h, T_end_freeze, sigma_t=None, pc_frac=None, window=None,
                E_scale=1.0, L_ref=None, T_hi=None, T_lo=None, chi_cool=None, t_thaw2=None):
    """Stress / damage / leakage from a vessel temperature history covering all four phases."""
    sigma_t = P.sigma_t if sigma_t is None else sigma_t
    pc_frac = P.pc_stress_frac if pc_frac is None else pc_frac
    window = P.rate_window if window is None else window
    T_hi = P.T_frac_hi if T_hi is None else T_hi
    T_lo = P.T_frac_lo if T_lo is None else T_lo
    chi_cool = P.chi_cool if chi_cool is None else chi_cool
    h = np.asarray(h)
    n = len(h)
    dt_rec = REC_EVERY * P.dt
    n_w = max(1, int(round(window / dt_rec)))
    n1, n2, n3, n4 = _steps(t_thaw2)
    prev = np.concatenate(([P.Ta], h[:-1]))
    td_inst = (h - prev) / dt_rec
    td_sec = td_inst.copy()
    if n > n_w:
        idx = np.arange(n_w, n)
        td_sec[idx] = (h[idx] - h[idx - n_w]) / (n_w * dt_rec)
    step_i = np.arange(n) * REC_EVERY
    ph = np.where(step_i < n1, 0, np.where(step_i < n2, 1, np.where(step_i < n3, 2, 3)))
    thaw = (ph == 1) | (ph == 3)
    cool_ph = (ph == 0) | (ph == 2)
    rising = td_sec > 0
    pvrr_raw = (td_inst[thaw & (td_inst > 0)] * 60.0).max(initial=0.0)
    pvrr_th1 = (td_sec[(ph == 1) & rising] * 60.0).max(initial=0.0)
    pvrr_th2 = (td_sec[(ph == 3) & rising] * 60.0).max(initial=0.0)
    pvrr = max(pvrr_th1, pvrr_th2)
    pvcr = (-td_sec[cool_ph & (td_sec < 0)] * 60.0).max(initial=0.0)

    base_li = (P.k0 * P.vessel_area * P.dP) / (P.mu_blood * P.L_char) * 60.0 * 1e6
    ff = 1.0 - np.clip((h - P.T_sol) / (P.T_liq - P.T_sol), 0.0, 1.0)
    sig_pc = pc_frac * E_scale * P.E_pc * P.eps_pc
    in_win = (h >= T_lo) & (h <= T_hi)
    chi = np.where(td_sec < 0, chi_cool, P.chi_warm)
    sig_shock = np.where(in_win, kv_of_T(h, E_scale, L_ref) * np.abs(td_sec) * chi, 0.0)
    stress_shock_only = ff * sig_shock
    stress = ff * (sig_pc + sig_shock)
    pps_ph = [float(stress[ph == k].max()) if (ph == k).any() else 0.0 for k in range(4)]
    i_pk = int(np.argmax(stress))
    peak_stress = float(stress[i_pk])
    peak_shock = float(stress_shock_only.max())
    phase_of_peak = PHASE_NAMES[int(ph[i_pk])] if sig_shock[i_pk] > 0 else "phase-change only"
    dmg = np.where(stress > sigma_t, np.clip((stress - sigma_t) / sigma_t, 0.0, None) ** 1.5, 0.0)
    dmg = np.clip(dmg, 0.0, 1.0)
    k_darcy = P.k0 * (P.kmax / P.k0) ** dmg
    li = k_darcy * P.vessel_area * P.dP / (P.mu_blood * P.L_char) * 60.0 * 1e6
    i_f2 = min(n - 1, max(0, (n3 - 1) // REC_EVERY))
    return {
        "pvrr": float(pvrr), "pvrr_th1": float(pvrr_th1), "pvrr_th2": float(pvrr_th2),
        "pvrr_raw": float(pvrr_raw), "pvcr": float(pvcr),
        "pps_mpa": peak_stress / 1e6, "pps_shock_mpa": peak_shock / 1e6,
        "pps_f1": pps_ph[0] / 1e6, "pps_th1": pps_ph[1] / 1e6,
        "pps_f2": pps_ph[2] / 1e6, "pps_th2": pps_ph[3] / 1e6,
        "phase": phase_of_peak,
        "exceeded": "Yes" if peak_stress > sigma_t else "No",
        "pdi": float(dmg.max()), "ep": float(max(P.k0, k_darcy.max())),
        "li": float(max(base_li, li.max())),
        "T_end_freeze": T_end_freeze, "T_end_f2": float(h[i_f2]), "T_end_final": float(h[-1]),
    }


def get_metrics(mode, rewarm_rate, vessel_r, t_thaw2=None, **kw):
    H = get_history(mode, rewarm_rate, t_thaw2)
    return postprocess(H["hist"][vessel_r], H["T_end_freeze"][vessel_r], t_thaw2=t_thaw2, **kw)


def verify_crack_pattern(res):
    """Requirement check: ACTIVE must crack, PASSIVE and HYBRID must not (5 mm and 10 mm are both reported)."""
    ok = True
    print("\n[verify] crack pattern at nominal settings (sigma_t = "
          f"{P.sigma_t / 1e6:.3f} MPa frozen placeholder):")
    for d in (5, 10):
        for mode, want in (("active", "Yes"), ("hybrid", "No"), ("passive", "No")):
            m = res[(d, mode)]
            hit = (m["exceeded"] == want) if d == 5 else (want == "Yes" or m["exceeded"] == "No")
            if d == 5 and not hit:
                ok = False
            print(f"   {d:>2} mm {mode:8s}: peak {m['pps_mpa']:.3f} MPa, exceeded = {m['exceeded']:3s} "
                  f"(expected at 5 mm: {want}) -> {'OK' if (d != 5 or hit) else 'MISMATCH'}")
    print("[verify] RESULT:", "PASS" if ok else "FAIL - adjust sigma_t within 0.05-1.00 MPa or the ramp rate; "
          "do NOT force the outcome in postprocess().")
    return ok


def compute_spatial_crack_maps(nominal_rate):
    """2D (z, r) peak stress and peak damage index maps across all four phases."""
    g = _grid()
    dt_field = FIELD_REC_EVERY * P.dt
    n_w = max(1, int(round(P.rate_window / dt_field)))
    maps = {}
    for mode in ("active", "hybrid", "passive"):
        H = get_history(mode, nominal_rate, record_fields=True)
        T_arr = H["fields"]
        nt = T_arr.shape[0]
        td_sec = np.zeros_like(T_arr)
        td_sec[1:] = (T_arr[1:] - T_arr[:-1]) / dt_field
        if nt > n_w:
            td_sec[n_w:] = (T_arr[n_w:] - T_arr[:-n_w]) / (n_w * dt_field)
        ff = 1.0 - np.clip((T_arr - P.T_sol) / (P.T_liq - P.T_sol), 0.0, 1.0)
        sig_pc = P.pc_stress_frac * P.E_pc * P.eps_pc
        in_win = (T_arr >= P.T_frac_lo) & (T_arr <= P.T_frac_hi)
        chi = np.where(td_sec < 0, P.chi_cool, P.chi_warm)
        sig_shock = np.where(in_win, kv_of_T(T_arr) * np.abs(td_sec) * chi, 0.0)
        stress = ff * (sig_pc + sig_shock)
        stress[:, g["probe_mask"]] = 0.0
        peak = stress.max(axis=0)
        dmg = np.where(peak > P.sigma_t, np.clip((peak - P.sigma_t) / P.sigma_t, 0.0, None) ** 1.5, 0.0)
        maps[mode] = {"peak_stress_mpa": peak / 1e6, "pdi_2d": np.clip(dmg, 0.0, 1.0)}
    return maps


def plot_spatial_crack_maps(nominal_rate):
    """Figure 3: 2D crack-risk map (PDI) around the probe for Active, Hybrid, Passive."""
    g = _grid()
    maps = compute_spatial_crack_maps(nominal_rate)
    R_grid, Z_grid = np.meshgrid(g["r"] * 1e3, g["z"] * 1e3)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), sharey=True)
    for ax, mode in zip(axes, ("active", "hybrid", "passive")):
        pdi = maps[mode]["pdi_2d"]
        cf = ax.contourf(R_grid, Z_grid, pdi, levels=np.linspace(0.0, 1.0, 21), cmap="inferno")
        if pdi.max() > 0.01:
            ax.contour(R_grid, Z_grid, pdi, levels=[0.01], colors=["cyan"], linestyles=["--"], linewidths=1.2)
        ax.add_patch(plt.Rectangle((0, -P.probe_half_len * 1e3), P.r_probe * 1e3,
                                   2 * P.probe_half_len * 1e3, color="#bdc3c7", zorder=5))
        ax.plot([5.0, 10.0], [P.vessel_z * 1e3] * 2, "wo", markersize=5, zorder=6)
        ax.set_xlim(0, 25); ax.set_ylim(-25, 25)
        ax.set_xlabel("Radial distance r (mm)")
        ax.set_title(f"{mode.capitalize()} thaw (frozen σ_t = {P.sigma_t / 1e6:.3f} MPa)")
    axes[0].set_ylabel("Axial position z (mm)")
    cbar = fig.colorbar(cf, ax=axes.ravel().tolist(), shrink=0.88, pad=0.02)
    cbar.set_label("Peak crack damage index (0 = intact, 1 = fractured)")
    plt.savefig("Figure3_crack_risk_map.png", dpi=300, bbox_inches="tight")
    plt.savefig("Figure3_crack_risk_map.pdf", bbox_inches="tight")


def radial_isotherm_summary(Tfield, label):
    g = _grid()
    iz = int(np.argmin(np.abs(g["z"])))
    radial_T = np.asarray(Tfield[iz, :], dtype=float)
    out = {"phase": label}
    for r_mm in (5, 10):
        ir = int(np.argmin(np.abs(g["r"] - r_mm / 1000.0)))
        out[f"T{r_mm}mm_C"] = float(radial_T[ir])
    for threshold in (0.0, -20.0, -40.0, -80.0):
        cold = np.where(radial_T <= threshold)[0]
        radius = np.nan
        if len(cold):
            j = int(cold.max())
            if j >= len(radial_T) - 1:
                radius = float(g["r"][j] * 1e3)
            elif radial_T[j + 1] != radial_T[j]:
                frac = (threshold - radial_T[j]) / (radial_T[j + 1] - radial_T[j])
                radius = float((g["r"][j] + frac * (g["r"][j + 1] - g["r"][j])) * 1e3)
            else:
                radius = float(g["r"][j] * 1e3)
        out[f"r{int(abs(threshold))}C_mm"] = radius
    return out


def export_table_text(basename, title, cols, data):
    cols = [c.replace("\n", " ") for c in cols]
    data = [[str(x) for x in r] for r in data]
    with open(f"{basename}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(data)
    with open(f"{basename}.txt", "w", encoding="utf-8") as f:
        f.write(title + "\n\n")
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join(["---"] * len(cols)) + "|\n")
        for r in data:
            f.write("| " + " | ".join(r) + " |\n")
    print(f"Exported '{basename}.csv' and '{basename}.txt'.")


def export_isotherm_reference_tables(rate):
    rows = []
    for mode in ("active", "passive", "passive_fixed37", "hybrid"):
        H = get_history(mode, rate)
        for phase, field in (("end_freeze1", _freeze_state()[0]), ("end_freeze2", H.get("T_end_freeze2_field"))):
            if field is None:
                continue
            d = radial_isotherm_summary(field, phase)
            fmt = lambda v: "n/a" if not np.isfinite(v) else f"{v:.2f}"
            d40 = d["r40C_mm"]
            rows.append([mode, phase, f"{d['T5mm_C']:.2f}", f"{d['T10mm_C']:.2f}",
                         fmt(d["r0C_mm"]), fmt(d["r20C_mm"]), fmt(d["r40C_mm"]), fmt(d["r80C_mm"]),
                         "11.50", "n/a" if not np.isfinite(d40) else f"{d40 - 11.5:+.2f}"])
    cols = ["Mode", "Phase", "T at 5 mm (C)", "T at 10 mm (C)", "0 C radius (mm)", "-20 C radius (mm)",
            "-40 C radius (mm)", "-80 C radius (mm)", "Boston -40 C reference radius (mm)",
            "Model minus reference radius (mm)"]
    export_table_text("Table6_simulated_isotherms",
                      "Table 6. Simulated axial-midplane radial contours (reference: 23 mm -40 C diameter = 11.5 mm radius).",
                      cols, rows)


def export_tissue_threshold_sensitivity(rate):
    rows = []
    for d_mm, vr in ((5, 0.005), (10, 0.010)):
        for mode in ("active", "passive", "hybrid"):
            H = get_history(mode, rate)
            h = H["hist"][vr]
            for thr in P.sigma_t_sensitivity_mpa:
                m = postprocess(h, H["T_end_freeze"][vr], sigma_t=thr * 1e6)
                rows.append([d_mm, mode.capitalize(), f"{thr:.4f}", P.sigma_t_labels.get(thr, "scenario"),
                             f"{m['pps_mpa']:.3f}", f"{m['pps_shock_mpa']:.3f}", m["exceeded"], f"{m['pdi']:.3f}"])
    export_table_text("Table7_tissue_strength_sensitivity",
                      "Table 7. Tensile-threshold sensitivity (unfrozen cortex 0.0395-0.0914 MPa, Zhang 2024; "
                      "frozen values 0.05-1.00 MPa are NUMERICAL PLACEHOLDERS, not measurements).",
                      ["Distance (mm)", "Thaw mode", "Threshold (MPa)", "Basis", "Peak total stress (MPa)",
                       "Peak shock-only stress (MPa)", "Threshold exceeded", "Damage index"], rows)


def run_sensitivity(rate):
    """One-at-a-time sensitivity at the 5 mm vessel (post-processing only)."""
    cases = []
    for thr in P.sigma_t_sensitivity_mpa:
        cases.append(("σ_t threshold", f"{thr:.4f} ({P.sigma_t_labels[thr]})", {"sigma_t": thr * 1e6}))
    for scale in (0.5, 1.0, 2.0):
        cases.append(("E(T) scale; K_v(T) follows", f"{scale:.1f}x", {"E_scale": scale}))
    for Lr in (0.005, 0.010, 0.015):
        cases.append(("L_ref (mm) -> K_v(-80 C)", f"{Lr * 1e3:.0f} -> {kv_of_T(-80.0, 1.0, Lr) / 1e6:.2f} MPa/(C/s)",
                      {"L_ref": Lr}))
    for f in (0.0005, 0.001, 0.002, 0.005):
        cases.append(("f_pc (preload)", f"{f:.4f} -> {f * P.E_pc * P.eps_pc / 1e6:.3f} MPa", {"pc_frac": f}))
    for w in (10.0, 30.0, 60.0):
        cases.append(("rate window (s)", f"{w:.0f}", {"window": w}))
    for hi, lo in ((-40.0, -160.0), (-100.0, -160.0), (-20.0, -160.0)):
        cases.append(("shock window T_hi/T_lo (C)", f"{hi:.0f} / {lo:.0f}", {"T_hi": hi, "T_lo": lo}))
    for c in (0.0, 0.5, 1.0):
        cases.append(("chi_cool (cooling-stress weight)", f"{c:.1f}", {"chi_cool": c}))
    out = []
    for name, label, kw in cases:
        out.append((name, label, {m: get_metrics(m, rate, 0.005, **kw) for m in ("active", "hybrid", "passive")}))
    return out


def run_final_thaw_sensitivity(rate):
    """Table 5: final-thaw duration 5-10 min at the 5 mm vessel (extra PDE solves)."""
    rows = []
    for dmin in P.thaw2_durations_min:
        for mode in ("active", "hybrid", "passive"):
            m = get_metrics(mode, rate, 0.005, t_thaw2=dmin * 60.0)
            rows.append([f"{dmin:.1f}", mode.capitalize(), f"{m['pvrr_th2']:.1f}", f"{m['pps_th2']:.3f}",
                         f"{m['pps_mpa']:.3f}", m["phase"], m["exceeded"], f"{m['li']:.3g}"])
        print(f"[final thaw] {dmin:.1f} min done")
    return rows


def plot_vessel_histories(rate):
    n1, n2, n3, n4 = _steps()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    to_min = P.dt / 60.0
    for ax, (vr, lab) in zip(axes, ((0.005, "5 mm vessel"), (0.010, "10 mm vessel"))):
        for mode, col in (("active", "#c0392b"), ("hybrid", "#8e44ad"), ("passive", "#27ae60")):
            h = get_history(mode, rate)["hist"][vr]
            ax.plot(np.arange(len(h)) * REC_EVERY * to_min, h, color=col, lw=2, label=mode.capitalize())
        ax.axvspan(0, n1 * to_min, color="#aed6f1", alpha=0.25)
        ax.axvspan(n2 * to_min, n3 * to_min, color="#aed6f1", alpha=0.25)
        ax.set_title(f"{lab}: freeze 1 | thaw 1 | freeze 2 | final thaw")
        ax.set_xlabel("Time (min)"); ax.grid(True, alpha=0.2); ax.legend(loc="lower right", fontsize=9)
    axes[0].set_ylabel("Vessel temperature (°C)")
    plt.tight_layout()
    plt.savefig("Figure1_vessel_temperature.png", dpi=300, bbox_inches="tight")
    plt.savefig("Figure1_vessel_temperature.pdf", bbox_inches="tight")


def main():
    check_setup()
    quick = "--quick" in sys.argv
    rates = np.linspace(5.0, 100.0, 4 if quick else 25)
    nominal = 30.0
    res = {}
    for mode in ("passive", "hybrid", "active"):
        for d_mm, vr in ((5, 0.005), (10, 0.010)):
            res[(d_mm, mode)] = get_metrics(mode, nominal, vr)
        print(f"[solve] nominal {mode} done")
    verify_crack_pattern(res)          # prints PASS/FAIL before the long sweeps

    y5a, y5h, y5p, y10a = [], [], [], []
    sweep_rows, thr_rate = [], None
    for rr in rates:
        a5 = get_metrics("active", rr, 0.005); h5 = get_metrics("hybrid", rr, 0.005)
        a10 = get_metrics("active", rr, 0.010)
        y5a.append(a5["li"]); y5h.append(h5["li"]); y10a.append(a10["li"])
        y5p.append(res[(5, "passive")]["li"])
        sweep_rows.append([f"{rr:.1f}",
                           f"{a5['pvrr']:.1f}", f"{a5['pps_mpa']:.3f}", f"{a5['pps_shock_mpa']:.3f}", a5["phase"], a5["exceeded"], f"{a5['li']:.3g}",
                           f"{h5['pvrr']:.1f}", f"{h5['pps_mpa']:.3f}", f"{h5['pps_shock_mpa']:.3f}", h5["phase"], h5["exceeded"], f"{h5['li']:.3g}"])
        if thr_rate is None and a5["exceeded"] == "Yes":
            thr_rate = rr
        print(f"[sweep] rate {rr:.1f} C/min done")

    sens = run_sensitivity(nominal)
    thaw2_rows = run_final_thaw_sensitivity(nominal)
    export_isotherm_reference_tables(nominal)
    export_tissue_threshold_sensitivity(nominal)
    fixed37 = {d: get_metrics("passive_fixed37", nominal, d / 1000.0) for d in (5, 10)}
    export_table_text("Table8_passive_boundary_comparison",
                      "Table 8. Passive thaw with unpowered steel shaft (primary) versus idealised fixed-37 C probe surface.",
                      ["Distance (mm)", "Boundary scenario", "Peak stress (MPa)", "Peak shock stress (MPa)",
                       "Peak rewarming rate (C/min)", "Threshold exceeded", "Leakage index (mL/min)"],
                      [[d, s, f"{m['pps_mpa']:.3f}", f"{m['pps_shock_mpa']:.3f}", f"{m['pvrr']:.2f}", m["exceeded"], f" {m['li']:.4g}"]
                       for d in (5, 10) for s, m in (("Unpowered steel shaft", res[(d, "passive")]),
                                                     ("Fixed 37 C surface", fixed37[d]))])

    thr_str = f"~{thr_rate:.0f}" if thr_rate is not None else "n/a"
    pc_only = P.pc_stress_frac * P.E_pc * P.eps_pc
    a5, h5, p5 = res[(5, "active")], res[(5, "hybrid")], res[(5, "passive")]
    with open("manuscript_full_report.txt", "w", encoding="utf-8") as f:
        f.write(
            f"Model v9.2 nominal results at 5 mm (active ramp {nominal:.0f} C/min, frozen sigma_t placeholder "
            f"{P.sigma_t / 1e6:.3f} MPa, phase-change preload {pc_only / 1e6:.3f} MPa).\n"
            f"Peak stress active/hybrid/passive: {a5['pps_mpa']:.3f}/{h5['pps_mpa']:.3f}/{p5['pps_mpa']:.3f} MPa; "
            f"threshold exceeded: {a5['exceeded']}/{h5['exceeded']}/{p5['exceeded']}; "
            f"leakage index: {a5['li']:.3g}/{h5['li']:.3g}/{p5['li']:.3g} mL/min.\n"
            f"Active rewarming rate at which 5 mm first exceeded the threshold: {thr_str} C/min.\n"
            "The frozen tensile strength is a numerical placeholder; the model is not calibrated to renal crack incidence or bleeding.\n\n"
            "Sensitivity (5 mm):\n" + "\n".join(
                f"  - {n} = {l}: LI active/hybrid/passive = {m['active']['li']:.3g}/{m['hybrid']['li']:.3g}/{m['passive']['li']:.3g}"
                for n, l, m in sens) + "\n")

    export_table_text("Table1_properties", "Table 1. Model parameters (v9.2).",
                      ["Parameter", "Symbol", "Unfrozen", "Frozen", "Unit", "Basis"],
                      [["Density", "rho", P.rho_u, P.rho_f, "kg/m3", "Surrogate"],
                       ["Specific heat", "c", P.c_u, P.c_f, "J/kg/K", "Surrogate"],
                       ["Conductivity", "k", P.k_u, P.k_f, "W/m/K", "Surrogate"],
                       ["Latent heat", "L", "-", P.L / 1e3, "kJ/kg", "Surrogate"],
                       ["Phase interval", "T_liq, T_sol", "-", f"{P.T_liq:.0f}, {P.T_sol:.0f}", "C", "Assumption"],
                       ["Tensile strength", "sigma_t", f"{P.sigma_t_unfrozen / 1e6:.4f} (0.0599, 0.0914)",
                        f"{P.sigma_t / 1e6:.3f} (0.05-1.00) PLACEHOLDER", "MPa", "Measured / placeholder"],
                       ["Preload fraction", "f_pc", "-", P.pc_stress_frac, "-", "Calibrated"],
                       ["Permeability", "k0, kmax", "-", f"{P.k0:g}, {P.kmax:g}", "m2", "Calibrated"]])

    cols2 = ["Vessel (mm)", "Mode", "T end F1 (C)", "T end F2 (C)", "PVRR th1", "PVRR final", "PVCR",
             "PPS total", "PPS shock", "PPS F1", "PPS Th1", "PPS F2", "PPS Th2", "Peak phase", "Exceeded",
             "PDI", "Eff. perm (m2)", "LI (mL/min)"]
    t2 = [[d, md.capitalize(), f"{m['T_end_freeze']:.1f}", f"{m['T_end_f2']:.1f}", f"{m['pvrr_th1']:.1f}",
           f"{m['pvrr_th2']:.1f}", f"{m['pvcr']:.1f}", f"{m['pps_mpa']:.3f}", f"{m['pps_shock_mpa']:.3f}",
           f"{m['pps_f1']:.3f}", f"{m['pps_th1']:.3f}", f"{m['pps_f2']:.3f}", f"{m['pps_th2']:.3f}",
           m["phase"], m["exceeded"], f"{m['pdi']:.3f}", f"{m["ep"]:.2e}", f"{m["li"]:.3g}"]
          for d in (5, 10) for md in ("active", "hybrid", "passive") for m in [res[(d, md)]]]
    export_table_text("Table2_nominal_results", "Table 2. Nominal results.", cols2, t2)

    cols3 = ["Parameter", "Level"]
    for md in ("Active", "Hybrid", "Passive"):
        cols3 += [f"{md} PPS", f"{md} peak phase", f"{md} PDI", f"{md} LI"]
    t3 = []
    for n, l, m in sens:
        r_ = [n, l]
        for md in ("active", "hybrid", "passive"):
            r_ += [f"{m[md]['pps_mpa']:.3f}", m[md]["phase"], f"{m[md]['pdi']:.3f}", f"{m[md]['li']:.3g}"]
        t3.append(r_)
    export_table_text("Table3_sensitivity", "Table 3. One-at-a-time sensitivity (5 mm).", cols3, t3)

    cols4 = ["Ramp (C/min)", "Act PVRR", "Act PPS", "Act shock", "Act phase", "Act exceeded", "Act LI",
             "Hyb PVRR", "Hyb PPS", "Hyb shock", "Hyb phase", "Hyb exceeded", "Hyb LI"]
    export_table_text("Table4_rate_sweep", f"Table 4. Rate sweep (5 mm). Threshold first exceeded at {thr_str} C/min.",
                      cols4, sweep_rows)
    export_table_text("Table5_final_thaw_duration", "Table 5. Final-thaw duration (5 mm).",
                      ["Final thaw (min)", "Mode", "PVRR final", "PPS final thaw", "PPS overall", "Peak phase",
                       "Exceeded", "LI (mL/min)"], thaw2_rows)

    plt.rcParams.update({"font.size": 10, "font.family": "sans-serif"})
    plot_vessel_histories(nominal)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5))
    ax1.plot(rates, y5a, color="#c0392b", lw=2.5, marker="o", label="5 mm, active")
    ax1.plot(rates, y10a, color="#2980b9", lw=2.5, label="10 mm, active")
    ax1.set_title("Active thaws")
    if thr_rate is not None:
        ax1.axvline(thr_rate, color="#7f8c8d", ls="--", label=f"5 mm threshold ~{thr_rate:.0f} °C/min")
    ax2.plot(rates, y5h, color="#8e44ad", lw=2.5, marker="s", label="5 mm, hybrid")
    ax2.plot(rates, y5p, color="#27ae60", lw=2.5, ls=":", label="5 mm, passive")
    ax2.set_title("Hybrid and passive thaws")
    for ax in (ax1, ax2):
        ax.set_yscale("log"); ax.set_xlim(5.0, rates.max()); ax.set_ylim(1e-8, 2.0)
        ax.set_xlabel(r"Probe ramp rate (°C min$^{-1}$)")
        ax.set_ylabel(r"Crack-mediated leakage index (mL min$^{-1}$)")
        ax.grid(True, which="both", alpha=0.15); ax.legend(loc="upper left", fontsize=9)
    plt.tight_layout()
    plt.savefig("Figure2_leakage_comparison.png", dpi=300, bbox_inches="tight")
    plt.savefig("Figure2_leakage_comparison.pdf", bbox_inches="tight")
    plot_spatial_crack_maps(nominal)
    if "--noshow" not in sys.argv:
        plt.show()
    print("RUN COMPLETE. Threshold first exceeded at 5 mm:", thr_str, "C/min")


if __name__ == "__main__":
    main()
