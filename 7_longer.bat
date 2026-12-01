@echo off
rem ================================================================
rem  LONGER TRAINING - confirms on the test competition what the
rem    experiments found on dev: the pose transformer trained 10x longer
rem    (squat and bench), inside the referee panel. Then one dev-only
rem    point at 30x. About 3 hours on the GPU (main result after ~2 h).
rem  Keep the laptop plugged in with the lid OPEN.
rem  Safe to re-run: finished splits are kept and skipped.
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
echo Longer training: about 3 hours (main result after about 2). Keep the laptop plugged in and the lid open.
echo Windows is kept awake while this window is open (the screen may turn off).
echo Progress: ..\plj_shared\longer.json and ..\plj_shared\logs\7_longer.log
echo.
call "%PLJ_DATA%\venv\Scripts\activate.bat"
python -m plj.longer %*
echo.
if errorlevel 1 (
    echo STOPPED WITH AN ERROR - see the message above and ..\plj_shared\logs\. Re-run this file when fixed: finished parts are kept.
) else (
    echo Finished. Results: ..\plj_shared\results\longer.md
)
pause
