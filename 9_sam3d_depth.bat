@echo off
rem ================================================================
rem  SQUAT DEPTH WITH A 3D BODY MODEL - SAM 3D Body (Meta) on the
rem    frames around the bottom of each squat, from the meet camera.
rem    Does a 3D body tell depth red cards from good squats better
rem    than the 2D skeleton (AUC 0.63)?
rem  Before the first run (once):
rem    1. a Hugging Face account; open
rem       https://huggingface.co/facebook/sam-3d-body-vith
rem       and request access (wait for the e-mail)
rem    2. a "read" token: https://huggingface.co/settings/tokens
rem       (this script asks for it the first time)
rem  9_sam3d_depth.bat       the 292 squats of the depth test (~30 min)
rem  9_sam3d_depth.bat all   every squat (~1-2 hours; resumes if stopped);
rem    then 3_train_evaluate.bat uses the 3D depth in the judges
rem  Output: ..\plj_shared\results\sam3d\sam3d_depth.md (+ sheet.jpg,
rem    tuning.md, features.jsonl, one .npz per squat)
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
set "OUT=..\plj_shared\results\sam3d"
set "LOG=..\plj_shared\logs\9_sam3d_depth.log"
set "S3D=%PLJ_DATA%\sam3d"
if not exist "%S3D%" mkdir "%S3D%"
if not exist "%OUT%" mkdir "%OUT%"
echo [%date% %time%] start %* >> "%LOG%"

echo 1/5 packages for SAM 3D Body ...
python -m pip install roma yacs einops timm pytorch-lightning braceexpand omegaconf huggingface_hub >> "%LOG%" 2>&1
if errorlevel 1 goto failed

echo 2/5 SAM 3D Body code ...
if not exist "%S3D%\sam-3d-body\.git" git clone https://github.com/facebookresearch/sam-3d-body.git "%S3D%\sam-3d-body" >> "%LOG%" 2>&1
git -C "%S3D%\sam-3d-body" checkout -q b5c765a0d89d789985e186d396315e7590887b94 >> "%LOG%" 2>&1
if errorlevel 1 goto failed

echo 3/5 model weights, about 2.5 GB (asks for your Hugging Face token the first time) ...
python app\test\meet_sam3d.py --download "%S3D%\sam-3d-body-vith"
if errorlevel 1 goto failed

if /i "%~1"=="all" goto jobs_all
echo 4/5 the bottom frames of the depth test's 292 squats ...
if not exist "%OUT%\jobs.json" python app\test\meet_depth_jobs.py ..\plj_shared\attempts.csv "%PLJ_DATA%" "%OUT%\jobs.json" app\test\meet_depth_ids.json >> "%LOG%" 2>&1
if errorlevel 1 goto failed
set "JOBS=%OUT%\jobs.json"
set "MODE="
goto model

:jobs_all
echo 4/5 the bottom frames of every squat (15-25 minutes the first time) ...
if not exist "%OUT%\jobs_all.json" python app\test\meet_depth_jobs.py ..\plj_shared\attempts.csv "%PLJ_DATA%" "%OUT%\jobs_all.json" --squats >> "%LOG%" 2>&1
if errorlevel 1 goto failed
set "JOBS=%OUT%\jobs_all.json"
set "MODE=--all"

:model
echo 5/5 SAM 3D Body on each squat (resumes if stopped) ...
python app\test\meet_sam3d.py --jobs "%JOBS%" --ckpt "%S3D%\sam-3d-body-vith" --repo "%S3D%\sam-3d-body" --out "%OUT%" --first app\test\meet_depth_ids.json %MODE%
if errorlevel 1 goto failed
python app\test\meet_sam3d_eval.py "%OUT%" --ids app\test\meet_depth_ids.json --jobs "%JOBS%" --sheet 12 > "%OUT%\sam3d_depth.md"
if errorlevel 1 goto failed
echo tuning on the dev competitions (a few minutes) ...
python app\test\meet_sam3d_tune.py "%OUT%" > "%OUT%\tuning.md"
if errorlevel 1 goto failed
type "%OUT%\sam3d_depth.md"
echo.
echo Finished: %OUT%\sam3d_depth.md, tuning.md and sheet.jpg
echo [%date% %time%] finished >> "%LOG%"
pause
exit /b 0

:failed
echo.
echo STOPPED WITH AN ERROR - see the lines above and %LOG%
echo [%date% %time%] failed >> "%LOG%"
pause
exit /b 1
