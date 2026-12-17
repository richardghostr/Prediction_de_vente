@echo off
rem Lanceur Windows natif d'Horizon (sans Docker). Arguments transmis tels quels.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\windows\start-horizon.ps1" %*
exit /b %ERRORLEVEL%
