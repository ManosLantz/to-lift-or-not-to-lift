@echo off
rem ================================================================
rem  DEADLIFT TIMING FIX (9 Dec 2026) - check, re-measure, evaluate.
rem    The broadcast often cuts away while the lifter holds the deadlift
rem    lockout. Such pulls were never candidates, so 62 deadlifts were
rem    found 7-25 s before the lights. Now they count.
rem    1. check: old vs new timing of every deadlift + pictures
rem       (..\plj_shared\results\timing_check\, about 10 minutes, no GPU)
rem    2-4. steps 2 (--redo-analysis), 2b and 3, as in 11_remeasure_and_evaluate
rem    5. panel-3 before vs after (timing_check\before_after.md)
rem  Double-click; about 2 hours 15 minutes; Windows is kept awake. Do not
rem    run it while another step uses the GPU. The results from before the
rem    fix are kept in ..\plj_shared\results_before_dl_timing\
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
call "%PLJ_DATA%\venv\Scripts\activate.bat"
echo Deadlift timing fix: check, re-measure and evaluate (about 2 hours 15 minutes).
echo Log: ..\plj_shared\logs\12_timing_check.log
echo.
python -m plj.timing_check all
if errorlevel 1 goto failed
echo.
echo Finished: ..\plj_shared\results\timing_check\before_after.md and ..\plj_shared\results\summary.md
pause
exit /b 0

:failed
echo.
echo STOPPED WITH AN ERROR - see the lines above and the logs in ..\plj_shared\logs
pause
exit /b 1
