@echo off
setlocal EnableExtensions
chcp 65001 >nul
cd /d "%~dp0"
title Hikrobot Steel Pipe Console

set "PYTHON_EXE="
if exist "%~dp0.venv\Scripts\python.exe" (
  set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
) else (
  for /f "delims=" %%P in ('where python 2^>nul') do (
    echo %%P | findstr /i /c:"WindowsApps" >nul
    if errorlevel 1 (
      if not defined PYTHON_EXE set "PYTHON_EXE=%%P"
    )
  )
)

if not defined PYTHON_EXE (
  echo [ERROR] Python environment was not found. Expected: "%~dp0.venv\Scripts\python.exe"
  pause
  exit /b 1
)

"%PYTHON_EXE%" -u "%~dp0launcher.py" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo.
  echo [ERROR] Launcher exited with code %EXIT_CODE%.
  pause
)
exit /b %EXIT_CODE%
