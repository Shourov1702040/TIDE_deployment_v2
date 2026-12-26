@echo off
cd /d "%~dp0"
set "PY="
py -3 --version >nul 2>&1 && set "PY=py -3"
if not defined PY python --version >nul 2>&1 && set "PY=python"
if not defined PY (
  echo Python was not found. Install it from https://www.python.org/downloads/
  echo Tick "Add python.exe to PATH" during setup, then double-click this file again.
  pause
  exit /b 1
)
if not exist venv\Scripts\python.exe (
  echo First start: installing numpy and scipy. This needs internet and takes a minute or two.
  %PY% -m venv venv
  venv\Scripts\python.exe -m pip install --quiet --disable-pip-version-check -r requirements.txt
)
venv\Scripts\python.exe -c "import numpy, scipy" >nul 2>&1 || venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements.txt
venv\Scripts\python.exe cloud_server.py
pause
