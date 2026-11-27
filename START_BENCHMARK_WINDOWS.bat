@echo off
cd /d "%~dp0"
py -3.12 -m venv .venv
if errorlevel 1 goto error
.venv\Scripts\python.exe -m pip install -r requirements-benchmark.txt
if errorlevel 1 goto error
.venv\Scripts\python.exe benchmark.py --case all --convergence
if errorlevel 1 echo Benchmark incomplete or screening failed. Inspect results\benchmark.
pause
exit /b
:error
echo Installation failed. Install Python 3.12 and inspect the pip output.
pause
