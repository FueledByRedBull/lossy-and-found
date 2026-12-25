@echo off
rem Opens the smart-compress control panel in its own window.
rem Prefers a prebuilt dist\ copy, then target\release\; builds only if neither exists.
cd /d "%~dp0"
if exist "dist\smart-compress-app.exe" (
  start "" "dist\smart-compress-app.exe" %*
  exit /b 0
)
if not exist "target\release\smart-compress-app.exe" (
  cargo build --release --bins || exit /b 1
)
start "" "target\release\smart-compress-app.exe" %*
