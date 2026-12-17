# Lift or no lift? — automatic judging of powerlifting attempts

CS472 Computer Vision project (University of Crete, autumn 2026), Emmanouil Lantzourakis.

From competition video, decide whether a squat, bench press or deadlift attempt is a
good lift and, for a no-lift, predict the referee card (red / blue / yellow).

## Results so far (11 Dec 2026, interim)

The final judge is a referee panel. Three models, a learned IPF rule book, a 1D CNN and a pose
transformer, each give a white or red light, and the majority decides, like the three referees on
the platform. Data: 2,524 attempts from 3 competitions. Balanced accuracy is the mean of the share
of good lifts called good and the share of no-lifts called no-lift, so always saying "good lift"
scores 0.50.

| Balanced accuracy | Squat | Bench | Deadlift | Mean |
|---|---|---|---|---|
| EPF European Open Classic 2025, held out (never used for training or for choosing models) | 0.67 | 0.59 | 0.80 | 0.69 |
| All three competitions, each judged by models trained on the other two | 0.71 | 0.64 | 0.79 | 0.71 |

EPF has only 35 to 63 no-lifts per lift, so the EPF number for a single lift moves by up to about
0.1 between training runs. This is a course project. The table will be updated with the final run
before the report, due 15 Jan 2027.

## Try it on your phone

**https://manoslantz.github.io/to-lift-or-not-to-lift/**: film one squat, bench press or deadlift (or
choose a video). The page finds the lifter's skeleton (MoveNet, TensorFlow.js) and three referees
trained on the competitions below (learned rule book, 1D CNN, pose transformer) each give a light; it
shows the card and the measurements behind them, and replays the video with the skeleton drawn over the
lifter. Squats filmed from the side also get a depth check (BlazePose: hip below the top of the knee).
"Live judge" judges reps straight from the camera and keeps each rep's video for a replay.
Everything runs on the phone, the video is not uploaded (the page downloads about 16 MB). It is a
demo: the referees learned from competition broadcasts, and their accuracy on phone video is not
known yet. Details: [`app/README.md`](app/README.md).

## How it works

```
YouTube session stream (IPF / EPF official channel)
  │  1 download (yt-dlp, ≤720p, video only)
  ▼
referee-light graphic  ──►  one decision event per attempt: 3 lights + 3 cards  (labels)
  │  warm-up breaks + the lifter's posture ──►  lift type (squat / bench / deadlift)
  ▼
25 s clip before each decision
  │  2 YOLO26 pose on the upright and the 180°-rotated frame (GPU), IoU tracking,
  │    camera-cut detection
  ▼
the lifter in every camera shot (central, moving, present)  ──►  the lift (start / bottom
  │  or top / end), followed across camera cuts
  │  measured features: depth margin, elbow depth, pause, lockout angles,
  │  downward bar movement, hitching, hold at the top ...
  │  squats: SAM 3D Body (3D body mesh, step 9) ──► depth and knee angle in 3D
  ▼
  │  lifter crop at 64 moments of the lift ──► ResNet-18 (ImageNet) image features
  ▼
judges: IPF rules (default and tuned thresholds) · learned rule book (thresholds, softness and
  reliability of each rule fitted by gradient descent) · gradient boosting · 1D CNN on the pose ·
  skeleton transformer (limbs as tokens, attention over the body and over time) ·
  CNN-transformer hybrid (skeleton tokens + one image token per frame) · image-only transformer ·
  ensemble (learned rule book + skeleton transformer) · referee panel, the final judge (learned
  rules, 1D CNN and pose transformer each give a white or red light with a card, majority decides);
  results per referee card and on technical faults only
  ▼
held-out competition: balanced accuracy, no-lift precision / recall, card confusion
```

## Running it (Windows, double-click in this folder)

| Step | File | What it does | Time |
|---|---|---|---|
| 1 | `1_setup_and_download.bat` | Python environment, downloads the streams in `configs/streams.yaml`, installs PyTorch (CUDA) and the pose model | ~1 h |
| 2 | `2_process.bat` | decisions, clips, pose, lift detection, features → `plj_shared/attempts.csv` | 3–5 h |
| 3 | `3_train_evaluate.bat` | trains and evaluates the judges → `plj_shared/results/` | ~1 h on the GPU |
| all | `4_overnight.bat` | everything after step 1 unattended: new downloads, step 2 (lift finder re-run on every attempt), CNN image features, step 3; keeps Windows awake | 7–8 h |
| opt | `5_optimize.bat` | step 2 again (all attempts, + 12 s decision-window sequences), CNN features for both windows, hyper-parameter search of the skeleton transformer (chosen on the IPF/Junior competitions only), step 3 with the winner | ~9 h |
| exp | `6_experiments.bat`, `7_longer.bat` | longer / bigger transformer training and less data (6), confirmed on the step-3 splits (7) | overnight |
| app | `8_app_export.bat` | trains the phone page's judges on every competition → `plj_shared/results/app/`; `python app/build.py --standalone ...` builds the page (`docs/`) | ~5 min on the GPU |
| 3D | `9_sam3d_depth.bat` [`all`] | squat depth from the meet camera with a 3D body model (SAM 3D Body; Hugging Face access needed) vs the 2D skeleton → `plj_shared/results/sam3d/sam3d_depth.md`, `tuning.md`; after `all`, step 3 gives the judges the 3D depth and knee angle (`plj/depth3d.py`) | ~30 min (292 squats), 1–2 h (`all`) |
| 3D | `10_sam3d_deadlift.bat` | the same 3D body model on the hold at the top of every deadlift: 3D knee and hip angles and torso lean vs the 2D ones, for red cards (soft knees, not erect) → `plj_shared/results/sam3d_deadlift/deadlift_lockout.md` | ~1 h |
| Re-measure | `11_remeasure_and_evaluate.bat` | after a change to how lifts are found or measured: steps 2 (`--redo-analysis`, keeps clips and pose), 2b and 3 in one go | ~2 h |
| Fix | `12_deadlift_timing.bat` | deadlift timing fix (9 Dec 2026): checks old vs new deadlift timing with pictures (`plj_shared/results/timing_check/`), then steps 2 (`--redo-analysis`), 2b and 3, then panel-3 before vs after (`before_after.md`); keeps Windows awake | ~2 h 15 min |

Every step can be re-run; finished work is kept.

Command line equivalent (after `call %USERPROFILE%\plj_data\venv\Scripts\activate.bat`):

```
python -m plj.download            # step 1 (downloads only)
python -m plj.process [stream]    # step 2 (--redo-analysis: measure again, reuse clips and pose)
python -m plj.appearance          # step 2b: ResNet-18 features of the lifter crops
python -m plj.train_eval          # step 3
python -m plj.tune --hours 7      # step 3b: transformer hyper-parameter search -> results/tuning.md
python -m plj.overnight           # all of it
python -m plj.optimize            # 2 + 2b + 3b + 3
python -m pytest                  # unit tests (synthetic videos and stick-figure lifts)
```

## Where files go

- `%USERPROFILE%\plj_data\` (outside OneDrive): `venv`, `raw` streams, `clips`, `pose`, `work`
  (per-stream caches and `appearance.npz`, the CNN features), `models`.
- `..\plj_shared\` (small, next to this folder): logs, status JSON, sample clips, `decisions\`
  (referee decisions per stream, written early), `attempts.csv`, `sequences.npz`, `qa\` contact
  sheets (key frame of each lift with the skeleton), `results\`.

## Adding a stream

1. Add it to `configs/streams.yaml` (id, url, competition, session).
2. Run step 1, then step 2. If the broadcast graphics are new, step 2 writes sample clips and an
   automatic proposal for the light positions to `plj_shared/calib/`. Check it and save it as
   `configs/overlays/<name>.yaml` (see `ipf_wc24.yaml`), then set `overlay: <name>` on the stream.

## Code

| Module | Role |
|---|---|
| `plj/download.py` | yt-dlp download, sample clips |
| `plj/overlay.py` | reads the referee lights and cards; finds decision events; proposes light positions |
| `plj/video.py` | ffmpeg frame reader, clip cutting |
| `plj/pose.py` | YOLO26 pose on the upright and the 180°-rotated frame (merged version used for the bench), IoU tracking |
| `plj/shots.py` | camera-cut detection |
| `plj/lifter.py` | picks the lifter among spotters / referees |
| `plj/kinematics.py` | cleaned joint signals per camera shot, body units, lift type, lift interval |
| `plj/features.py` | per-attempt measurements and fixed-length sequences |
| `plj/rules.py` | rule-based judge and threshold tuning |
| `plj/process.py` | step 2 driver |
| `plj/train_eval.py` | step 3: judges, held-out evaluation, figures |
| `plj/align.py` | broadcast alignment: per session, shift each measured feature so its median matches the training median (removes camera offsets; uses no labels) |
| `plj/tune.py` | random search over the transformer's settings (size, depth, dropout, learning rate, augmentation, pooling, inputs, lift window vs. 12 s decision window); dev = leave-one-competition-out without the test competition |
| `plj/rulebook.py` | learned rule book: the IPF rules as a differentiable noisy-OR (any broken rule = no-lift), thresholds pulled towards the rule book; prints as a table in `results/rules_learned.md` |
| `plj/appearance.py` | lifter crops at the 64 time steps of the pose sequence → ResNet-18 (ImageNet) features, plain and mirrored |
| `plj/transformer.py` | skeleton transformer judge: 12 limb tokens + 1 frame token per frame (+ 1 image token in the CNN-transformer hybrid), space-time attention with a skeleton-distance bias, shared by the three lifts |
| `plj/overnight.py` | the unattended overnight run (downloads in the background, each stream processed as soon as it is on disk) |
| `plj/viz.py` | demo videos with the skeleton, bar path, referee lights and predictions |
| `plj/app_export.py` | the phone page's judges (learned rule book, 1D CNN, pose transformer) as JSON |
| `app/` | the phone page: the pipeline and judges in JavaScript, MoveNet lifter tracking, build and tests ([`app/README.md`](app/README.md)) |
| `docs/` | the built page, served by GitHub Pages |

Third-party models in `docs/`: MoveNet Lightning, MultiPose Lightning and BlazePose Full (Google, Apache 2.0) in the
TensorFlow.js conversions of [@vladmandic/human-models](https://github.com/vladmandic/human-models);
TensorFlow.js (Apache 2.0) is loaded from jsDelivr.

## Licence

The code in this repository is under the GNU AGPL 3.0 ([`LICENSE`](LICENSE)), the licence of the
Ultralytics YOLO pose code the pipeline runs on. The third-party models above keep their own licences.
