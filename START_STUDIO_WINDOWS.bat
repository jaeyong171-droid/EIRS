@echo off
cd /d "%~dp0"
set "PY=%~dp0.venv312\Scripts\python.exe"
if not exist "%PY%" set "PY=%~dp0..\Interface_Research_Studio_v0.12\.venv312\Scripts\python.exe"
if not exist "%PY%" (
 echo Python 3.12 environment not found. See README.md.
 pause
 exit /b 1
)
"%PY%" -m streamlit run streamlit_app.py
pause
