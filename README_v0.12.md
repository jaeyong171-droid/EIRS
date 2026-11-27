# v0.12: Independent BV–DFN Benchmark (experimental adapter)

This is the Streamlit v0.11 cloud-safe source plus a new benchmark module. Original fullcell.py, transient.py, ciet.py and calibration.py are unchanged. Only synthetic inputs are included. Do not use the benchmark as evidence that CIET or a real electrolyte is validated.

## Run locally on Windows (Python 3.12 recommended)

```
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements-benchmark.txt
.venv\Scripts\python.exe benchmark.py --case all --convergence
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Or run START_BENCHMARK_WINDOWS.bat for CLI verification. `--local-only` skips PyBaMM. Existing base requirements remain unchanged to avoid forcing a heavy optional dependency on Community Cloud. To enable PyBaMM on a test deployment, add `pybamm==25.10.1` to requirements.txt and select Python 3.12. Cloud runtime/resource limits remain untested.

## Matching model definitions

- Both electrodes symmetric BV (alpha=0.5), isothermal, no degradation, constant transport coefficients, linear OCP, one electrode pair, area 1 cm2. No Chen2020 kinetic or OCP functions used: overrides match EIRS. Chen2020 is only the parameter container; unused thermal/collector properties remain.
- EIRS positive current is charging; PyBaMM positive current is discharging. I_PyBaMM[A]=-J_EIRS[mA/cm2]*0.001 for the chosen area.
- Transport efficiency eps/tau maps to eps^b, b=log(eps/tau)/log(eps). Solid conductivity treated as effective (electrode Bruggeman exponent 0).
- kappa[mS/cm]*0.1 -> S/m; D[cm2/s]*1e-4 -> m2/s; j0[mA/cm3]*1000 -> A/m3.
- EIRS has volumetric capacity and j0, not measured active fraction or surface area. Choose eps_AM=0.95*(1-eps) solely for numerical mapping; cmax=3.6e6*Q_v/(F*eps_AM) and a_s=3*eps_AM/R, surface j0=volumetric j0/a_s. This preserves capacity and volumetric reaction exactly; it does not identify a real electrode's active fraction. The chosen active fraction is arbitrary and explicitly recorded.
- Same initial filling fractions, OCP slopes and reference values, salt concentration and voltage bounds. The exchange-current law matches EIRS's theta/c dependence rather than conventional Chen2020 j0. Comparison is only of the same restricted model, not a physical validation of that law.
- Compare voltage on common times; t=0 error separately because EIRS uses a different surface reconstruction at initialization. Spatial profiles only if both complete the same requested duration. No extrapolation beyond common time. Reaction relative RMSE undefined at zero current; no relative gate there. Raw differences retained.
- Provisional screening criteria: voltage RMSE 2 mV, max 5 mV (post-onset), salt max 0.02 M, surface theta max 0.01, reaction relative RMSE 5%. These are chosen engineering screens, not published universal tolerances. A screen pass is not formal certification. Repeat at finer meshes and tighter solver tolerances, inspect all profiles and terminal event behavior before scientific use.

## Status

Actual EIRS BV conservation and separate mesh/time refinement performed (see verification/). PyBaMM package unavailable in build environment (pip no matching distributions from configured index), so adapter execution, variable name resolution and real external comparison are NOT verified. Streamlit GUI not executed. No external benchmark numbers are fabricated. CLI returns nonzero on missing/failed/incomplete external benchmark. Code rejects non-BV inputs. The external solver may require adapter adjustments after first real run; preserve the log.

Output files in results/benchmark: local_checks.csv, convergence.csv, per-case summary.json, mapping.csv, history.csv, profile.csv, curve.csv (only if external voltage comparison succeeded). summary includes exact config, versions and external status. Use fresh output folders for repeated runs.

Reference API: https://docs.pybamm.org/en/v25.10.1/source/examples/notebooks/getting_started/tutorial-4-setting-parameter-values.html
