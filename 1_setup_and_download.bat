@echo off
rem ================================================================
rem  STEP 1 - set up Python and download the competition videos.
rem  Double-click this file. It runs unattended (roughly 1 hour,
rem  depending on your connection) and you can keep using the PC.
rem
rem  Big files go to %USERPROFILE%\plj_data (outside OneDrive).
rem  Logs and small samples go to ..\plj_shared (next to Code).
rem ================================================================
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"

if not defined PLJ_DATA set "PLJ_DATA=%USERPROFILE%\plj_data"
set "SHARED=%~dp0..\plj_shared"
if not exist "%PLJ_DATA%" mkdir "%PLJ_DATA%"
if not exist "%SHARED%\logs" mkdir "%SHARED%\logs"
set "LOG=%SHARED%\logs\1_setup.log"
echo [%date% %time%] setup started >> "%LOG%"

set "VENV=%PLJ_DATA%\venv"
set "VPY=%VENV%\Scripts\python.exe"
if exist "%VPY%" goto have_venv

echo Creating the Python environment in %VENV% ...
set "PY="
py -3 --version >nul 2>&1
if not errorlevel 1 set "PY=py -3"
if defined PY goto make_venv
python --version >nul 2>&1
if not errorlevel 1 set "PY=python"
if defined PY goto make_venv
echo Python 3.11 or newer was not found. Install it from python.org and run this file again.
echo [%date% %time%] python not found >> "%LOG%"
pause
exit /b 1

:make_venv
%PY% -m venv "%VENV%" >> "%LOG%" 2>&1
if exist "%VPY%" goto have_venv
echo Could not create the Python environment. Details: %LOG%
pause
exit /b 1

:have_venv
call "%VENV%\Scripts\activate.bat"
echo Installing the download tools (1-2 minutes) ...
python -m pip install --upgrade pip >> "%LOG%" 2>&1
python -m pip install -r requirements-base.txt >> "%LOG%" 2>&1
if errorlevel 1 goto pip_failed

echo.
echo Downloading the competition videos (progress below, also in plj_shared\logs) ...
python -m plj.download
echo [%date% %time%] download step finished with code %errorlevel% >> "%LOG%"

echo.
echo Installing the pose and machine-learning packages (5-10 minutes) ...
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126 >> "%LOG%" 2>&1
if errorlevel 1 python -m pip install torch torchvision >> "%LOG%" 2>&1
python -m pip install -r requirements-ml.txt >> "%LOG%" 2>&1
python -m plj.check_env
echo [%date% %time%] setup finished >> "%LOG%"
echo.
echo Step 1 is done. You can close this window.
pause
exit /b 0

:pip_failed
echo Installing packages failed. Details: %LOG%
echo [%date% %time%] pip install failed >> "%LOG%"
pause
exit /b 1
