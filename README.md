# Electrochemical Interface Research Studio v0.15.3

This cloud package includes source code and synthetic numerical examples only. No prior uploaded experimental files or legacy test data are bundled. Research prototype, not a calibrated battery predictor. See README_v0.15.md for sensitivity analysis, README_v0.14.md for dimensionless analysis, README_v0.13.md for CIET verification, README_v0.12.md for BV–DFN benchmark, and README_v0.11.md for earlier equations and input formats.

See README_v0.15.3.md for the experiment importer and traceable property transfer. README_v0.15.2.md covers the project workspace, material library, A/B comparison, and portable project/report export. README_v0.15.1.md describes the earlier guided UI.

## Streamlit Community Cloud
1. Unzip the archive; create a GitHub repository (private recommended while doing unpublished research). Upload contents of `Interface_Research_Studio_v0.15.3` to the repository root, including `.streamlit/config.toml` if possible, `streamlit_app.py`, `requirements.txt` and all Python modules. Do not upload the local legacy package or experimental data.
2. Sign in at https://share.streamlit.io/ with GitHub, choose Create app / Deploy a public app from GitHub (or private app if account supports it), pick repo and branch, set main file path to `streamlit_app.py`, choose Python 3.12 in advanced settings where available. Click Deploy. If app access is public, no unpublished data should be uploaded. Check sharing settings before use.
3. Run the synthetic calibration demo first, then full-cell simulation. Expected j0 multiplier ~1.49993; holdout RMSE ~0.249 mV (synthetic). Test cloud resource limits, browser file handling and numerical environment. No production or cloud runtime validation has been completed here.

Local: `py -m pip install -r requirements.txt`, then `py -m streamlit run streamlit_app.py`. For numerical self-test: `py test_v011.py`.
