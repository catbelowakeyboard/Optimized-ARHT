@echo off
rem OARHT: storm simulation, synthetic radar and GR2Analyst polling.
rem The feed is shared on the LAN/VPN at http://<this PC's address>:8830/poll/.
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "arhtmodelviewer\__init__.py" goto :notunpacked
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0runtime-link.ps1" -Project "%~dp0." >nul
if not exist "runtime\venv\Scripts\python.exe" call Setup.cmd /auto || exit /b 1
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0runtime-link.ps1" -Project "%~dp0." -Check
if errorlevel 1 call Setup.cmd /auto || exit /b 1
"runtime\venv\Scripts\python.exe" -m oarht serve 8830 --lan %*
pause
exit /b 0

:notunpacked
echo OARHT has to be unpacked first: right-click the zip, "Extract All...", then run
echo "OARHT.cmd" from the extracted folder.
pause
exit /b 1
