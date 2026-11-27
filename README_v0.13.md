# v0.13 — CIET Equation Verification Lab

Builds on v0.12 Streamlit edition. Previous BV–DFN and CIET cell/fitting engines are unchanged. New verification module `ciet_verify.py` and Streamlit page. No experimental data included. This is a research verification tool, not validated electrolyte design software.

## Run (Windows PowerShell, from extracted folder)
Use the existing working Python 3.12 venv (replace the example path if yours differs):
```
& "..\Interface_Research_Studio_v0.12\.venv312\Scripts\python.exe" ciet_verify.py
& "..\Interface_Research_Studio_v0.12\.venv312\Scripts\python.exe" -m streamlit run streamlit_app.py
```
No new dependency beyond existing requirements.txt. PyBaMM is optional for the old BV benchmark. For a fresh environment use `py -3.12 -m venv .venv312` and `.\.venv312\Scripts\python.exe -m pip install -r requirements-benchmark.txt` (PowerShell path starts `.\`). For cloud deploy use requirements.txt; PyBaMM remains optional. Cloud and Streamlit GUI not tested here.

## Theory and scope
Bazant, Faraday Discussions 246 (2023), DOI 10.1039/D3FD00108C, equations 66–72 and 158–162 (see https://web.mit.edu/bazant/www/papers/pdf/Bazant_2023_Faraday_Discussion_unified_theory_CIET.pdf). Zhang et al., preprint v2 DOI 10.26434/chemrxiv-2024-d00cp-v2, Eqs. 3–9; published Science DOI 10.1126/science.adq2541. The published paper metadata and preprint equations were consulted; the final Science SI was not independently reproduced.

Let t=kBT [eV], L=lambda/t, f=eta/t+ln(c_ads/theta), c_ads=logistic(ln(a_Li)-w/t). K(f,L)=integral exp(-y^2)/sqrt(pi) * logistic(f-L-2sqrt(L)y) dy. Exact here means converged numerical quadrature of this normalized flat-DOS symmetric Marcus Gaussian/Fermi integral, not the general CIET energy landscape. K(-f,L)=exp(-f)K(f,L). Independent energy-coordinate integration checks the quadrature. The existing approximation is K_approx=0.5*erfc((L-sqrt(1+sqrt(L)+f^2))/(2sqrt(L)))*logistic(f). Positive current is oxidation (opposite to the reduction-positive current in cited theory). The common amplitude is scale_ref*(1-theta)*exp[-B(1/t-1/t_ref)], with T_ref=298.15 K (different reference T from preprint; convert scale consistently). I_ox=amp*theta*K(f), I_red=amp*c_ads*K(-f), I=I_ox-I_red, computed stably via expm1. G=dI/deta at frozen state using differentiation under the integral; G_eq=I0/t (single-electron transfer). Independent partial rates and net identity are checked. The IT term is supported in normal ECIT; it is not necessarily a measured desolvation barrier. Do not double count an already total barrier. ICET tests check the existing BV limit only; beta_red/ox, microscopic coupling and crossover are not solved.

Normal ECIT assumes lambda much larger than beta_red/ox, |e eta_f|, electronic coupling scale and kBT. Two eta screens |e eta_f|<lambda and <0.1 lambda are diagnostics, not sufficient conditions. Numerically evaluating the integral at larger formal eta is useful for checking approximation error, not for predicting actual high-overpotential CIET saturation. Inverted ECIT is not included.

## Results (synthetic numerical grid)
440 kernel points: T=-40,0,25,45,80 C; lambda=.03,.06,.12,.14,.25,.6,1,2 eV; f from -20 to 20. 135 local ECIT state points. All 14 internal checks passed. Max relative partial kernel error 68.432% (lambda=2 eV, -40 C, f=0; exact 1.3497e-12, approximate 2.2733e-12). This is a relative error at tiny rate; max absolute kernel error over grid 0.08993, a different metric. A 60-digit mpmath independent energy integral confirms the extreme result; optional check record included. Max local state relative partial error 15.806% on the smaller grid. These results do not imply all predicted currents or fits have that error. Noiseless synthetic lambda+scale fit with w and B fixed: lambda biases -1.274, +3.436, +1.236 meV for true .12,.25,.6 eV. Not a general fit-identifiability demonstration. No measurement data used.

## Temperature normalization
Matched mode calculates scale from j0 at the operating T each time, cancelling multiplicative barrier effects at fixed T, theta and activity. Reference mode holds scale fixed. New reference anchor tool computes existing approximate-law scale from j0 measured at 25 C and specified theta/activity, emits JSON patch for existing electrode config. Does not replace geometry, OCP or initial theta. Keep the same scale across temperatures; change only T and independently known physical parameters. For default synthetic j0=100 mA/cm3, lambda=.14 eV, B=.05 eV, theta=.5, activity=1, w=0, fixed scale=5.87304 A/cm3; j0(-20 C)=53.3153, j0(45 C)=125.129. Matched mode remains 100 by construction. The anchor is a measured j0 reference, not an intrinsic coupling or unactivated prefactor. Existing v0.11 calibration does not optimize reference-scale j0. The exact quadrature is not integrated into DFN or full CIET fitting in this release.

## Files
- ciet_verify.py: CLI, exact kernel, audit, normalization, synthetic approximation bias demo.
- verification/ciet_v013/: raw audit CSV, JSON, test logs and high precision crosscheck.
- streamlit_app.py: new menu with curves, reference-scale mapping, reproducible audit.
- v0.12 benchmark is unchanged; user reported successful four synthetic screens with PyBaMM. This build environment has neither Streamlit nor PyBaMM installed; actual UI and external solver regression not executed here.
