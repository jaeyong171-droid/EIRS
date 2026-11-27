# EIRS v0.15.1 — usability release

A presentation-layer update to v0.15. The numerical engines and their prior verification files are unchanged. All 13 research modules remain accessible. No new physical model, no new empirical validation, no claim of production-readiness.

## First use (Windows)
Unzip beside `Interface_Research_Studio_v0.12`, close the previous Streamlit process (Ctrl+C), and double-click `START_STUDIO_WINDOWS.bat`. This finds the already installed Python 3.12 environment in v0.12 (or a local `.venv312`). If needed, install the base requirements in that environment first. Alternatively:

```powershell
& "..\Interface_Research_Studio_v0.12\.venv312\Scripts\python.exe" -m streamlit run streamlit_app.py
```

Open http://localhost:8501. Start at Home. Try a synthetic EIS or CA example, or Full-cell simulation with synthetic defaults. The left navigation is grouped by research task rather than version. Guided form is default; Advanced JSON restores direct config editing. The two editors maintain separate widget values: switching modes does NOT synchronize values. To transfer a guided full-cell run to Advanced JSON, download its exact submitted configuration and paste it into the JSON editor. The input fields retain their original engine units. Results are from the last submitted run; rerun after editing values. Configurations are not automatically shared between research modules.

## Guided fields
Full-cell, calibration, dimensionless groups and sensitivity use five tabs for operation, electrolyte, positive, negative and separator/solver. The electrode advanced panels expose particle, capacity, OCP and kinetic parameters. Reference scale is available for ECIT/ICET only; matched j0 intentionally removes initial kinetic magnitude changes. Some fields are inactive in a given law. Sensitivity uses a table with independent factor ranges; the original validation and compute limits still apply. CSV examples are synthetic. A common result viewer separates plots, diagnostic tables and export. Full-cell additionally shows voltage versus transferred capacity and the exact run configuration (including any uploaded OCP). This can contain private data: handle downloaded configs locally.

## Online
Same Streamlit entry point and base requirements as v0.15. The package contains synthetic examples, not the user's experimental data. PyBaMM remains optional; use the existing benchmark requirements locally. No live cloud deployment or browser runtime verification has been completed for this release.
