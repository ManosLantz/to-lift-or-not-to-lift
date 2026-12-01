@echo off
rem ================================================================
rem  STEP 2 - find every attempt in the downloaded streams, read the
rem  referee lights and cards, run pose estimation on the GPU and
rem  measure each lift. Runs unattended (3-5 hours for 5 streams).
rem  Run it after step 1 has finished. Safe to re-run: finished
rem  work is kept and skipped.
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
echo Step 2 takes a few hours. Keep the laptop plugged in and do not let it go to sleep.
echo Progress: ..\plj_shared\logs\2_process.log
echo.
call "%PLJ_DATA%\venv\Scripts\activate.bat"
python -m plj.process %*
echo.
echo Step 2 is done. Results are in ..\plj_shared (attempts.csv and the qa folder).
pause
exit /b 0
