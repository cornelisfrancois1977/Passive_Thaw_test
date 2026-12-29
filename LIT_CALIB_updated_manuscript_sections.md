**NON-DEFAULT OPTIONS: the Methods wording below describes the default model. Edit before use.**

# Updated Manuscript Sections (Auto-Generated from Simulation Outputs)

## Abstract
**Purpose:** To explore in silico whether rapid active probe rewarming changes estimated thermal stress and model-estimated Darcy leakage during renal cryoablation.

**Materials and Methods:** A 2D axisymmetric finite-difference model coupled the Pennes bioheat equation with smooth enthalpy-based phase change, temperature-gated renal perfusion (restored above 0 °C only in tissue that never froze; permanently abolished by microvascular stasis in tissue that reached 8 °C below zero), an empirical scalar thermal-shock stress estimate (not a mechanically solved principal stress), a stress-driven damage index, and damage-dependent Darcy flow. A vessel was placed 5 or 10 mm from a 1.5-mm-radius cryoprobe. After freezing at −140 °C, three rewarming strategies were compared: (1) active rewarming (convective probe-surface heating from an internal gas at +60 °C, h = 5000 W m⁻² K⁻¹), (2) passive thaw with no probe heating and residual probe cooling dissipating with a time constant of 120 s, and (3) hybrid thaw with conductive warming followed by active probe heating during the final 300 s of each thaw. Peak vessel rewarming rate (backward-secant mean over a window of up to 5 s) and peak estimated thermal-shock stress (ETSS) were recorded against a assumed small-vessel (<3 mm) vascular tensile threshold of 3.20 MPa and a assumed frozen parenchymal threshold of 1.50 MPa.

**Results:** At 5 mm, full active thaw reached an ETSS of 14.377 MPa (shock component 14.359 MPa) during Final thaw (t = 1803.9 s; T = -40.02 °C; rewarming rate at peak ETSS 227.61 °C min⁻¹), yielding an effective permeability of 1.00e-12 m² and a leakage index of 8.078e-02 mL min⁻¹. By contrast, passive and hybrid thaw at 5 mm produced lower peak stresses of 2.708 MPa and 2.707 MPa (rates at peak ETSS 42.64 and 42.63 °C min⁻¹); passive thaw exceeded the 1.50 MPa assumed parenchymal threshold but not the 3.20 MPa assumed vascular threshold, and hybrid thaw exceeded the 1.50 MPa assumed parenchymal threshold but not the 3.20 MPa assumed vascular threshold, with leakage indices of 8.078e-08 and 8.078e-08 mL min⁻¹ (all at the physiological seepage floor). At 10 mm, all three protocols remained well below both thresholds (active ETSS 0.018 MPa; passive ETSS 0.018 MPa; hybrid ETSS 0.018 MPa), maintaining baseline permeability (1.00e-18 m²) and the physiological seepage floor (8.08e-08 mL min⁻¹).

**Conclusion:** In this model, rapid active probe-surface rewarming increased the estimated thermal-shock stress, the parenchymal damage index, and the model-estimated Darcy leakage index at the 5-mm vessel relative to passive and terminal-hybrid rewarming.

---

## Materials and Methods — Thermal & Mechanical Thresholds (Updated Paragraphs)
Heat transfer followed the Pennes bioheat equation with a smooth cosine enthalpy formulation capturing latent heat across an effective freezing range of −8 to −1 °C. Blood perfusion was set strictly to zero at or below 0 °C. Tissue that cooled to −8 °C or below at any time was assumed to undergo irreversible microvascular stasis: its perfusion was permanently abolished for the rest of the simulation, including after rewarming above 0 °C. Only tissue that had never frozen was restored to physiological renal cortical perfusion (w_b = 0.02 s⁻¹) once it was above 0 °C. Stasis was tracked with a per-node flag set when the local temperature first reached the solidus temperature. The protocol simulated a double freeze–thaw cycle: freeze 1 (10 min), thaw 1 (10 min), freeze 2 (10 min), and a final thaw (7.5 min). During freezing phases, the probe surface was held at −140 °C. Three rewarming strategies were compared: (1) active rewarming, in which the probe surface exchanged heat convectively with an internal gas at +60 °C from thaw onset (h = 5000 W m⁻² K⁻¹); (2) passive thaw, in which cryogen flow stopped at thaw onset and the probe surface stayed convectively coupled (h = 5000 W m⁻² K⁻¹) to an internal gas relaxing from −140 °C toward 37 °C with an assumed time constant of 120 s, so that residual probe cooling dissipated gradually instead of being switched off instantaneously; and (3) hybrid thaw, in which conductive warming was followed by the same convective probe-surface heating during the final 300 s of each thaw. The steel probe retained its density, heat capacity and conductivity; the probe-surface temperature was imposed (−140 °C) during freezing only; during active and hybrid heating its tissue-contacting surface exchanged heat convectively with an internal gas at +60 °C (h = 5000 W m⁻² K⁻¹, an assumed value varied in a sensitivity analysis), and passive thaw kept the surface convectively coupled to the relaxing internal gas (tau_probe = 120 s). Cryogen and heater energy input and internal gas dynamics were not simulated. Local rewarming rates were defined as backward-secant mean rates within each thaw phase (not instantaneous rates), taken over the time elapsed since thaw onset once at least 1 s had elapsed and over a 5-s window thereafter; they were therefore undefined during the first 1 s of each thaw and were not used in the stress calculation. The maximum short-window (≥1 s) rate in that interval is reported separately in Table 2 so that the excluded early transient remains visible. Vessel quantities were sampled at the nearest grid node (r = 5.04 and 10.08 mm; z = 2.52 mm).

The frozen parenchymal (1.50 MPa) and small-vessel (3.20 MPa) thresholds are assumed values, not measurements in frozen human kidney; results across 0.05–2.00 MPa are reported in the sensitivity analysis.

---

## Model interpretation and limitations

The reported ETSS is an empirical scalar stress estimate assembled from a
phase-change preload and a temperature/rate-dependent shock term. It is not a
stress tensor solution and does not represent a mechanically solved maximum
principal stress. The damage and permeability relationships are phenomenological
model assumptions; the resulting Darcy leakage is an index, not a direct
prediction of measured hemorrhage or crack flow. The probe surface was held at −140 °C during freezing and heated through an assumed convective coefficient (h = 5000 W m⁻² K⁻¹) during active and hybrid thaw; no cryogen flow, heater power limit or gas dynamics was modeled. The temperature-dependent modulus table, the 1.50 and 3.20 MPa thresholds, and the damage–permeability mapping are assumed assumptions rather than measured renal properties, and the Littrup phantom data support only qualitative comparison of thaw trajectories. Because cooling is a prescribed temperature and heating a fixed-coefficient boundary, the model does not estimate the energy required to rewarm the probe or the response of a real heating system. Permanent post-freeze stasis is a modeling assumption (no reperfusion over the simulated horizon); it removes the perfusion heat source from the thawing ice ball and therefore slows rewarming relative to a model in which perfusion returns above 0 °C. The passive probe time constant (120 s) and the heat-transfer coefficient are assumed values rather than measurements, and the ordering of the protocols may depend on them; both should be varied in a sensitivity analysis.

---

## Results (Updated Paragraphs)
As summarized in Table 2, at the 5-mm peri-lesional vessel, full active rewarming generated a peak estimated thermal-shock stress of 14.377 MPa (dominated by a thermal-shock component of 14.359 MPa) during Final thaw at t = 1803.9 s, as the vessel passed through -40.02 °C at a local rewarming rate of 227.61 °C min⁻¹. This modeled scalar stress estimate exceeded both the 1.50 MPa assumed parenchymal threshold and the 3.20 MPa assumed vascular threshold (parenchymal: Yes; vascular: Yes), with a vascular peak damage index of 1.000, an effective permeability of 1.00e-12 m², and a model-estimated Darcy leakage index of 8.078e-02 mL min⁻¹.

Passive conductive rewarming at 5 mm gave a peak estimated thermal-shock stress of 2.708 MPa (shock component 2.690 MPa; rate at peak ETSS 42.64 °C min⁻¹), and hybrid rewarming gave 2.707 MPa (shock component 2.689 MPa; rate at peak ETSS 42.63 °C min⁻¹). Passive thaw exceeded the 1.50 MPa assumed parenchymal threshold but not the 3.20 MPa assumed vascular threshold, and hybrid thaw exceeded the 1.50 MPa assumed parenchymal threshold but not the 3.20 MPa assumed vascular threshold. Vascular damage indices were 0.000 (passive) and 0.000 (hybrid), with leakage indices of 8.078e-08 and 8.078e-08 mL min⁻¹ (all at the physiological seepage floor).

At the 10-mm vessel, all three protocols remained well below both thresholds. Active thaw produced a peak estimated thermal-shock stress of 0.018 MPa (shock component 0.000 MPa; rate at peak ETSS 0.00 °C min⁻¹), whereas passive and hybrid thaw remained at the phase-change preload baseline (0.018 MPa). All 10-mm cases stayed at intact baseline permeability (1.00e-18 m²) and the physiological seepage floor (8.08e-08 mL min⁻¹).

---

## Updated Figure 2 Caption
**Figure 2:** Vessel temperature dynamics across double freeze–thaw cycles under Active, Hybrid, and Passive rewarming protocols. Temporal evolution of vessel temperature (°C) over two freeze–thaw cycles (shaded blue regions indicate freezing phases from 0–10 min and 20–30 min; unshaded regions indicate thawing phases) for vessels positioned at radial distances of 5 mm (left) and 10 mm (right). Active rewarming uses convective probe-surface heating from an internal gas at +60 °C (h = 5000 W m⁻² K⁻¹). In passive thaw the probe-side gas relaxes from −140 °C toward body temperature with a time constant of 120 s after cryogen flow stops, so residual probe cooling fades gradually while the tissue warms by conduction. Hybrid thaw follows passive conductive warming before active probe heating during the final 300 s of each thaw.

---

## Updated Table 2
**Table 2:** Computed thermal, estimated-stress, and model-estimated leakage outcomes at the peri-lesional vessel under passive, active, and hybrid thawing. Values represent nominal model outputs evaluated against the assumed frozen parenchymal threshold (1.50 MPa) and small-vessel vascular tensile threshold (3.20 MPa).

| Quantity | Unit | 5 mm Passive | 5 mm Active | 5 mm Hybrid | 10 mm Passive | 10 mm Active | 10 mm Hybrid |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Peak estimated thermal-shock stress (ETSS) | MPa | 2.708 | 14.377 | 2.707 | 0.018 | 0.018 | 0.018 |
| Shock peak component | MPa | 2.690 | 14.359 | 2.689 | 0.000 | 0.000 | 0.000 |
| Peak phase | – | Final thaw | Final thaw | Final thaw | phase-change only | phase-change only | phase-change only |
| Peak time | s | 1807.2 | 1803.9 | 1807.2 | 300.2 | 300.2 | 300.2 |
| Temperature at peak ETSS | °C | -50.57 | -40.02 | -50.55 | -8.00 | -8.00 | -8.00 |
| Maximum vessel temperature | °C | 37.00 | 42.88 | 37.00 | 37.00 | 37.91 | 37.00 |
| Maximum vessel temperature during thaw | °C | 26.37 | 42.81 | 36.42 | 30.39 | 37.63 | 33.49 |
| Vessel below 0 °C throughout thaw | – | No | No | No | No | No | No |
| Vessel node frozen (perfusion abolished) | – | Yes | Yes | Yes | Yes | Yes | Yes |
| Mean rewarming rate at peak ETSS (window ≤30 s) | °C min⁻¹ | 42.64 | 227.61 | 42.63 | 0.00 | 0.00 | 0.00 |
| Maximum mean rewarming rate (window ≤30 s) | °C min⁻¹ | 42.67 | 277.16 | 42.63 | 13.70 | 34.98 | 13.70 |
| Max short-window rate in first 5 s of thaw (excluded from ETSS) | °C min⁻¹ | 31.86 | 237.34 | 31.85 | 0.46 | 5.53 | 0.45 |
| Parenchymal threshold exceeded (1.50 MPa) | – | Yes | Yes | Yes | No | No | No |
| Vascular threshold exceeded (3.20 MPa) | – | No | Yes | No | No | No | No |
| Vascular peak damage index (PDI) | – | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Effective permeability (EP) | m² | 1.00e-18 | 1.00e-12 | 1.00e-18 | 1.00e-18 | 1.00e-18 | 1.00e-18 |
| Model-estimated Darcy leakage index (LI) | mL min⁻¹ | 8.078e-08 | 8.078e-02 | 8.078e-08 | 8.078e-08 | 8.078e-08 | 8.078e-08 |
