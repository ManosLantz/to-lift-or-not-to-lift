@echo off
rem ================================================================
rem  DEADLIFT LOCKOUT WITH A 3D BODY MODEL - SAM 3D Body on the frames
rem    of the hold at the top of every deadlift (meet camera). Do 3D
rem    knee and hip angles tell the red cards (knees not locked, not
rem    standing erect) from good lifts better than the 2D skeleton?
rem  Needs 9_sam3d_depth.bat to have run once (model code and weights).
rem  Double-click; about 1 hour; resumes if stopped. Do not run it
rem  while another step uses the GPU (e.g. 3_train_evaluate.bat).
rem  Output: ..\plj_shared\results\sam3d_deadlift\deadlift_lockout.md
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
set "OUT=..\plj_shared\results\sam3d_deadlift"
set "LOG=..\plj_shared\logs\10_sam3d_deadlift.log"
set "S3D=%PLJ_DATA%\sam3d"
if exist "%S3D%\sam-3d-body-vith\model.ckpt" goto ready
echo SAM 3D Body is not set up yet: run 9_sam3d_depth.bat first.
pause
exit /b 1

:ready
if not exist "%OUT%" mkdir "%OUT%"
echo [%date% %time%] start %* >> "%LOG%"

echo 1/3 the frames at the top of every deadlift (10-20 minutes the first time) ...
if not exist "%OUT%\jobs.json" python app\test\meet_depth_jobs.py ..\plj_shared\attempts.csv "%PLJ_DATA%" "%OUT%\jobs.json" --deadlifts >> "%LOG%" 2>&1
if errorlevel 1 goto failed

echo 2/3 SAM 3D Body on each deadlift (resumes if stopped) ...
python app\test\meet_sam3d.py --jobs "%OUT%\jobs.json" --ckpt "%S3D%\sam-3d-body-vith" --repo "%S3D%\sam-3d-body" --out "%OUT%" --all
if errorlevel 1 goto failed

echo 3/3 3D vs 2D angles at the top ...
python app\test\meet_sam3d_deadlift_eval.py "%OUT%" "%OUT%\jobs.json" > "%OUT%\deadlift_lockout.md"
if errorlevel 1 goto failed
type "%OUT%\deadlift_lockout.md"
echo.
echo Finished: %OUT%\deadlift_lockout.md
echo [%date% %time%] finished >> "%LOG%"
pause
exit /b 0

:failed
echo.
echo STOPPED WITH AN ERROR - see the lines above and %LOG%
echo [%date% %time%] failed >> "%LOG%"
pause
exit /b 1
