@echo off
rem ================================================================
rem  OPTIMISATION RUN - once the data is in (after 4_overnight.bat):
rem    measure every attempt again with the current code, CNN image
rem    features, a 7-hour hyper-parameter search of the skeleton
rem    transformer on the GPU, then train and evaluate every judge.
rem  Takes about 9 hours. Keep the laptop plugged in with the lid OPEN.
rem  Safe to re-run: finished search trials are kept and skipped.
rem ================================================================
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%~dp0"
if not defined PLJ_DATA set "PLJ_DATA=%USERPROFILE%\plj_data"
if exist "%PLJ_DATA%\venv\Scripts\activate.bat" goto run
echo The Python environment is missing. Run 1_setup_and_download.bat first.
pause
exit /b 1

:run
echo Optimisation run: about 9 hours. Keep the laptop plugged in and the lid open.
echo Windows is kept awake while this window is open (the screen may turn off).
echo Progress: ..\plj_shared\optimize.json and ..\plj_shared\logs\
echo.
call "%PLJ_DATA%\venv\Scripts\activate.bat"
python -m plj.optimize %*
echo.
echo Optimisation run finished. Results: ..\plj_shared\results\summary.md and tuning.md
pause
exit /b 0
