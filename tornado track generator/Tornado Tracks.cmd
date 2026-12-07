@echo off
rem Tornado track generator: the newest OARHT run's UH tracks as estimated tornado tracks on a map.
rem Drop a run folder (output\runs\...) on this file for another run.
cd /d "%~dp0"
if not exist "..\runtime\venv\Scripts\python.exe" (
  echo OARHT's runtime is not set up: run ..\Setup.cmd first.
  pause
  exit /b 1
)
"..\runtime\venv\Scripts\python.exe" tornado_tracks.py %*
if errorlevel 1 pause
