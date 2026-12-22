@echo off
rem ================================================================
rem  SQUAT DEPTH WITH D-PoSE (Vasilikopoulos, Drosakis and Argyros,
rem    FORTH, 2024) next to SAM 3D Body. Same squats, same frames,
rem    same box around the lifter. Compared on the dev competitions
rem    only (Worlds 2024 and Juniors 2025), never the test meet.
rem  Before the first run (once):
rem    1. free account on https://smpl-x.is.tue.mpg.de (Register),
rem       then Download, the SMPL-X model (NPZ)
rem    2. put the zip (or SMPLX_NEUTRAL.npz from it) into
rem       %USERPROFILE%\plj_data\dpose\smplx\
rem    9_sam3d_depth.bat all must have run before (it is the
rem    comparison, and it made the list of squats and frames).
rem  13_dpose_depth.bat   every squat, about 30-60 min, resumes if
rem    stopped. The GPU must be free (no thesis job at the same time).
rem  Output: ..\plj_shared\results\dpose\dpose_vs_sam3d.md and
rem    sheet.jpg. The judges are not changed by this run.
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
set "OUT=..\plj_shared\results\dpose"
set "SAM=..\plj_shared\results\sam3d"
set "LOG=..\plj_shared\logs\13_dpose_depth.log"
set "DP=%PLJ_DATA%\dpose"
if not exist "%DP%\smplx" mkdir "%DP%\smplx"
if not exist "%OUT%" mkdir "%OUT%"
echo [%date% %time%] start %* >> "%LOG%"

if not exist "%DP%\smplx\SMPLX_NEUTRAL.npz" python app\test\meet_dpose.py --unzip-smplx "%DP%\smplx"
if exist "%DP%\smplx\SMPLX_NEUTRAL.npz" goto have_smplx
echo.
echo The SMPL-X body model is missing. Once only:
echo   1. sign up for free on https://smpl-x.is.tue.mpg.de and log in
echo   2. Download, the SMPL-X model (NPZ)
echo   3. put the zip (or SMPLX_NEUTRAL.npz from it) into
echo      %DP%\smplx\
echo Then run this again.
start "" "%DP%\smplx"
pause
exit /b 1

:have_smplx
if exist "%SAM%\jobs_all.json" goto have_jobs
echo The SAM 3D Body run on every squat is missing. Run 9_sam3d_depth.bat all first.
pause
exit /b 1

:have_jobs
echo 1/5 packages for D-PoSE ...
python -m pip install smplx yacs flatten-dict loguru gdown scikit-image >> "%LOG%" 2>&1
if errorlevel 1 goto failed

echo 2/5 D-PoSE code ...
if not exist "%DP%\D-PoSE\.git" git clone https://github.com/nvasilik/D-PoSE.git "%DP%\D-PoSE" >> "%LOG%" 2>&1
git -C "%DP%\D-PoSE" checkout -q 7cedf7435f8e4b07f6ea03afcbde8cd37ac2e5d4 >> "%LOG%" 2>&1
if errorlevel 1 goto failed

echo 3/5 model weights from the authors' Google Drive ...
python app\test\meet_dpose.py --download "%DP%\paper_arxiv.ckpt"
if errorlevel 1 goto failed

echo 4/5 D-PoSE on each squat (the 292 of the depth test first; resumes if stopped) ...
python app\test\meet_dpose.py --jobs "%SAM%\jobs_all.json" --repo "%DP%\D-PoSE" --ckpt "%DP%\paper_arxiv.ckpt" --smplx "%DP%\smplx" --out "%OUT%" --first app\test\meet_depth_ids.json --all
if errorlevel 1 goto failed

echo 5/5 comparison with SAM 3D Body on the dev competitions ...
python app\test\meet_dpose_eval.py "%OUT%" "%SAM%" --jobs "%SAM%\jobs_all.json" --sheet 12 > "%OUT%\dpose_vs_sam3d.md"
if errorlevel 1 goto failed
type "%OUT%\dpose_vs_sam3d.md"
echo.
echo Finished: %OUT%\dpose_vs_sam3d.md and sheet.jpg
echo [%date% %time%] finished >> "%LOG%"
pause
exit /b 0

:failed
echo.
echo STOPPED WITH AN ERROR - see the lines above and %LOG%
echo [%date% %time%] failed >> "%LOG%"
pause
exit /b 1
