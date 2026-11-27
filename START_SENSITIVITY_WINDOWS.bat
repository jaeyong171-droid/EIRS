@echo off
cd /d "%~dp0"
set "PY=%~dp0.venv312\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\Interface_Research_Studio_v0.12\.venv312\Scripts\python.exe"
if not exist "%PY%" (
 echo Python 3.12 environment not found. See README_v0.15.md.
 pause
 exit /b 1
)
set OPENBLAS_NUM_THREADS=1
"%PY%" sensitivity.py --scenario horizon --power 5 --replicates 3 --out results/sensitivity_horizon
if errorlevel 1 echo Verification failed; inspect output.
pause
