# v0.15.3 — Experiment to Material / 실험 데이터 → 물성

## Start here

Extract to `PROJECT 3/Interface_Research_Studio_v0.15.3`, double-click `START_STUDIO_WINDOWS.bat`, or from that directory use:

```powershell
& "..\Interface_Research_Studio_v0.12\.venv312\Scripts\python.exe" -m streamlit run streamlit_app.py
```

No new dependency is required beyond the v0.15.2 requirements; Streamlit must already be installed in that environment. If missing: use the same interpreter with `-m pip install -r requirements.txt`. Use local mode for unpublished data. The real Streamlit browser is not tested in the development environment.

## Workflow

1. Home → **Import experimental data** (or Experimental data → Import & register).
2. Choose EIS or Time series. Upload a text export (CSV/TXT/TSV/MPT) or first worksheet of XLSX. Binary MPR/IDF, vendor-specific binary data and arbitrary multi-step export parsing are not supported. Select a single sweep or strictly increasing time segment. Header recognition is limited to known explicit unit labels. Bare names such as `Zreal` require explicit units. If automatic delimiter/header fails, choose delimiter and rows manually. The imported file is limited to 5 MB/150,000 rows; only the first XLSX worksheet is read; formula values are not calculated. Confirm column mappings and units before Normalize. No silent dropping of malformed numeric rows. Duplicate frequencies and time resets are rejected. `negative ohm` means that the source stores −Im(Z) and is converted back to Im(Z).
3. Inspect normalized CSV and import metadata, then Open EIS analysis or Open CA / Pulse analysis. These use the existing numerical modules. The last submitted normalized snapshot is retained until replaced or cleared; changing a widget does not silently change that snapshot. Export the normalized CSV and metadata for reproducibility. CA data are not separated into capacitive and Faradaic currents. Full-cell calibration is not automatically populated by time-series import.
4. Optional blocking TLM in Import & analyze: only for an identical two-electrode blocking symmetric cell. The fit returns *single-electrode* Rion, not cell-total Rion; do not divide by two again. Inspect frequency limits, fit residual and flags. The optional HF arc is cell-level. An unflagged fit does not establish model identifiability. Flagged fit is blocked from direct transfer; independent analysis is necessary.
5. Derive & register: select a material template, choose a conversion, review derived values, document sample, conditions, units, method and uncertainty, and confirm explicitly. Synthetic checkbox defaults to checked. The new profile contains an evidence record with inputs, method, patch, inherited fields and source notes. Direct blocking-fit transfer also includes import hash/mapping and fit diagnostics/settings. Other resistance inputs are manual, not automatically assigned from EEC/DRT. Original profiles/scenarios/runs are not modified.
6. Research workspace → Material library → Derived property evidence to inspect/download evidence; Build & simulate to select the new profile. Save the project JSON before closing. Raw file bytes and normalized datasets are not automatically embedded in projects; preserve them separately. The project snapshot contains evidence metadata and derived inputs, not every intermediate fit series. Restore a saved project JSON using the previous workspace controls. General-purpose manual profile editing is not a field-level provenance reconciliation tool: use the derivation workflow when retaining quantitative evidence is important.

## Conversions (cm, ohm, V, A)

- Bulk conductivity: κ [mS/cm] = 1000 Kcell [cm⁻¹] / Rbulk [Ω]. Rbulk must be independently isolated from a calibrated conductivity cell, never blindly use full-cell Rs.
- Blocking tortuosity factor: κeff [mS/cm] = 1000 L [cm] /(A Rion_single), τ = κε/κeff. Same electrode geometry, wetting, blocking electrolyte κ and porosity. This is the tortuosity **factor** in κeff = κε/τ, not geometric path-length ratio. Transfer assumes relevant structure remains applicable in the operating electrolyte.
- Equilibrium exchange current: j0,v [mA/cm³] = 1000 RT/(F Rct_single A L), assuming one-electron differential charge transfer, negligible transport and film contributions, identical electrodes for symmetric pair. Rct_single = Rct_total/2 for identical symmetric cell, otherwise independently isolated single-electrode Rct. This is effective volumetric j0 at specified θ, T and electrolyte, not a fundamental heterogeneous rate constant or desolvation energy. Only matched normalization supports direct j0 patch; reference scale requires separate calibration.
- Electrode geometry: coating density = total dry coating loading [g/cm²]/L [cm]; ε = 1 − coating density / true dry-solid mixture density. Window areal capacity = active loading [g/cm²] × measured window specific capacity [mAh/g]. Only thickness and porosity are transferred. Window capacity is NOT automatically assigned to the engine's volumetric capacity for θ=0→1. Exclude the current collector. Use solid mixture true density, not tap density. Changing geometry does not automatically adjust kinetics or volumetric capacity; revisit inherited properties.

All results are screening estimates. No uncertainty propagation, automatic kinetic assignment, inferred absolute θ, transference number extraction or automatic full-cell calibration is introduced in this version. Existing numerical engine files are unchanged. A derived profile can contain mixed provenance; source category is `Derived / mixed provenance` unless synthetic, and the evidence specifies which fields changed. A mismatched reference temperature is not silently converted.

## Verification

```powershell
& "..\Interface_Research_Studio_v0.12\.venv312\Scripts\python.exe" test_experimental.py
```

23 offline tests cover import sign/unit conversion, row validation, analytic conversions, synthetic blocking fit, immutable template and project round-trip, and physical safeguards. Existing workspace and full-cell tests are rerun. See `verification/experiment_v0153/test_log.txt`. Previous experimental files were used locally to test parsing but are not bundled. No real browser or cloud deployment test was performed; scientific model validity is unchanged.
