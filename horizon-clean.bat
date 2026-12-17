@echo off
rem Nettoyage prudent des caches Horizon. Par defaut : inventaire seul. Voir docs\MAINTENANCE_PROJET.md
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\maintenance\clean-horizon.ps1" %*
exit /b %ERRORLEVEL%
