@echo off
rem ================================================================
rem  RE-MEASURE AND EVALUATE - after a change to how the lifts are found
rem    or measured (3 Dec 2026: the bench press nearest the decision
rem    lights). Keeps the clips and the pose (no pose run): finds and
rem    measures every lift again (step 2 with --redo-analysis), new image
rem    features of the lifter (step 2b), then trains and evaluates every
rem    judge (step 3).
rem  Double-click; about 2 hours. Do not run it while another step uses
rem    the GPU (e.g. 10_sam3d_deadlift.bat).
rem  Output: ..\plj_shared\attempts.csv, ..\plj_shared\results\summary.md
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
echo 1/3 finding and measuring every lift again (about 20 minutes; log: ..\plj_shared\logs\2_process.log) ...
python -m plj.process --redo-analysis
if errorlevel 1 goto failed
echo 2/3 image features of the lifter (a few minutes) ...
python -m plj.appearance
if errorlevel 1 goto failed
echo 3/3 training and evaluating every judge (about 1.5 hours) ...
python -m plj.train_eval
if errorlevel 1 goto failed
echo.
echo Finished: ..\plj_shared\results\summary.md
pause
exit /b 0

:failed
echo.
echo STOPPED WITH AN ERROR - see the lines above and the logs in ..\plj_shared\logs
pause
exit /b 1
