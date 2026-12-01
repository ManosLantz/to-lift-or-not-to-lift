# Lift or No Lift: the phone judge

A single web page: film one rep on the phone, and the page finds the skeleton (MoveNet, TensorFlow.js),
runs the same pipeline as `plj` (signals, lift segment, features, 64-step sequence) and shows the three
panel referees' lights: the learned rule book, the 1D CNN and the pose transformer, trained on all 2,447
competition lifts. Everything runs in the page; the video never leaves the phone.

Two passes over the video, like `plj.pose` + `plj.lifter`:
1. MoveNet MultiPose Lightning, 5 frames a second: everyone in the frame, tracked by box overlap and
   joint distance (with linear motion prediction; fragments of one person joined). The lifter is the
   track `plj.lifter.score_tracks` would pick (present, central, big, moving vertically; the one lying
   down for bench) without its squat hand cue, which MultiPose's hand positions next to the plates made
   pick spotters. Runner-up at least 0.6 x the best: the page asks "who is lifting?". A tap on the
   replay re-runs following the person tapped.
2. MoveNet Thunder, every frame (15 per second), on a square crop that follows the lifter's joints; when
   it drifts off the pass-1 lifter it is aimed at them again. Thunder's joints are always the ones kept
   (pass 1's are coarser: 0.07 vs 0.04 body units from YOLO on a deadlift clip).

On 22 broadcast clips (trimmed to the lift; YOLO + plj.lifter as the reference): deadlifts always found;
squats are crowded with spotters, so the page asks (the lifter among the choices in 8/8); MultiPose misses
some lying bench lifters. Phone videos of one lifter are the easy case.

Live mode (the "Live judge" button, only where the page may use the camera, e.g. GitHub Pages; not inside
the Claude app): the same two models one frame at a time (pose-core `liveTracker`: MultiPose every 4th
frame, Thunder every frame), a 40 s buffer resampled to 15 frames a second, and a rep is judged once it
has ended for a second. Tap the picture to switch to another person.

MoveNet's joints are corrected towards the YOLO-pose convention the judges learned from
(`test/movenet_cal.json`, judge-core `adapt_keypoints`): shoulders pulled together (MoveNet's sit ~16 %
wider, which made the body unit too big), hips slightly, and each joint shifted along the body axis.
Fitted on 18 broadcast clips (fit_calibration.js; joint distance to YOLO 0.068 -> 0.059 body units,
bar travel bias -0.07 -> 0.00, knee angle at the bottom +4.6 -> +0.7 deg).

## Files

| | |
|---|---|
| `src/judge-core.js` | the Python pipeline and the three judges in plain JavaScript (browser and Node) |
| `src/pose-core.js` | MoveNet passes, lifter tracking and choice, live tracker (browser and Node) |
| `src/page.html` | the page (judge-core.js and pose-core.js are inlined by the build) |
| `build.py` | writes `dist/`: `index.html`, `judges/*.json`, `movenet/` (model + weights as base64 text), `example.json` |
| `test/make_parity.py` | Python reference outputs (phone mode: one camera shot) for 12 competition attempts |
| `test/parity.js` | the JavaScript pipeline against them (signals, segment, features, sequence) |
| `test/make_rand_judges.py`, `test/judge_parity.js` | the transformer and CNN forward passes against PyTorch |
| `test/e2e.js` | the built page in headless Chromium on video clips |
| `test/compare_pose.js` | MoveNet (page) against YOLO (training data) on the same frames |
| `test/run_pose.js` | the page's pose passes in Node (WebAssembly) on clips decoded by ffmpeg |
| `test/eval_select.js` | does the first pass pick the lifter plj.lifter picked? |
| `test/fit_calibration.js` | fits `movenet_cal.json` and reports features / judges before and after |
| `test/e2e_live.js` | live mode with a fake camera (slowed clip + scaled clock) |

## Build

```
python -m plj.app_export                       # judges -> plj_shared/results/app (8_app_export.bat)
python app/build.py --judges ../plj_shared/results/app --movenet <dir with movenet-thunder/-multipose .json+.bin> \
    --parity <make_parity.py output holding the example> --example wc24_m93b_053 --attempts <attempts.csv> --out app/dist
node app/test/parity.js && node app/test/judge_parity.js ../plj_shared/results/app
```

`--standalone` writes a complete HTML document for any web server (the repository's `docs/`, served by
GitHub Pages, where "Live judge" can use the camera); without it the page body for a claude.ai artifact. 
Checks on 1 Dec: judge parity with the
trained judges 1e-6 (transformer), 3e-6 (CNN); the example (wc24_m93b_053, squat no-lift 2 red / 1 white,
red card) is judged no-lift 2-1 with a red card; a held-out deadlift clip through the whole page (WebGL,
headless Chromium) good 3-0 like the referees; live mode with a fake camera judged the clip's reps.
Where the lifter is tracked well, the MoveNet correction brings the judges' probabilities closer to what
they give on YOLO joints (mean |p - p_YOLO| 0.145 -> 0.096 over 9 clips).

MoveNet Thunder (`movenet-thunder.json` + `.bin`: int32 input 1 x 256 x 256 x 3, output 1 x 1 x 17 x 3
as y, x, score) and MultiPose Lightning (`movenet-multipose.json`: same input, output 1 x 6 x 56 = 17 x
(y, x, score) + box y0, x0, y1, x1, score) are TF.js graph models (the @vladmandic/human-models
conversions). Their weights ship as base64 text because the artifact host serves only web media types.

## Differences from the broadcast pipeline

* One camera shot (no cuts), so no shot splitting; the lifter is chosen from MoveNet MultiPose tracks
  (asked when unsure; tap the replay to pick someone else).
* Rule features are used as measured: one phone video is one "session", so there is nothing to
  align against (the rule book was fitted on broadcast-aligned features).
* MoveNet instead of YOLO-pose: same 17 COCO keypoints, different model.
