@echo off
setlocal
cd /d "%~dp0"
set "PY="

if exist ".venv\Scripts\python.exe" (
  set "PY=.venv\Scripts\python.exe"
  goto :run
)
if exist "venv\Scripts\python.exe" (
  set "PY=venv\Scripts\python.exe"
  goto :run
)

where python >nul 2>&1
if %ERRORLEVEL%==0 (
  set "PY=python"
  goto :run
)

where conda >nul 2>&1
if %ERRORLEVEL%==0 (
  for /f "delims=" %%i in ('conda env list ^| findstr /r /c:"^[^*]*\*"') do (
    for /f "tokens=1" %%j in ("%%i") do set "CONDA_BASE=%%j"
  )
  if defined CONDA_BASE (
    if exist "%CONDA_BASE%\python.exe" (
      set "PY=%CONDA_BASE%\python.exe"
      goto :run
    )
  )
)

echo [ERROR] Python not found. Install Python 3.10+ or create .venv, then retry.
pause
exit /b 1

:run
echo Using Python: %PY%
"%PY%" -X utf8 app\desktop_app.py %*
if %ERRORLEVEL% NEQ 0 (
  echo.
  echo [ERROR] Application exited with code %ERRORLEVEL%.
  pause
)
endlocal
