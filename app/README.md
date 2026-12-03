# Lift or No Lift: the phone judge

A single web page: film one rep on the phone, and the page finds the skeleton (MoveNet, TensorFlow.js),
runs the same pipeline as `plj` (signals, lift segment, features, 64-step sequence) and shows the three
panel referees' lights: the learned rule book, the 1D CNN and the pose transformer, trained on all 2,447
competition lifts with the phone settings (`plj.app_export`; below). Everything runs in the page; the video
never leaves the phone.

Phone settings (1 Dec): the CNN and the transformer learn half of the squats and deadlifts re-seen from a random
camera angle, and ignore the arms on the squat. The check in `8_app_export.bat` (trained without EPF 2025,
balanced accuracy on it; `plj_shared/results/app/check.md`):

| judge | meet settings | phone settings |
|---|---|---|
| CNN squat / bench / deadlift | 0.586 / 0.682 / 0.805 | 0.644 / 0.608 / 0.806 |
| transformer squat / bench / deadlift | 0.670 / 0.661 / 0.803 | 0.560 / 0.583 / 0.784 |
| side-view phone squats called no-lift: CNN / transformer | 80 % / 70 % | 20 % / 20 % |

The bench CNN has the same settings in both columns and still moved by 0.07, so EPF differences under about
0.1 are training noise (35-62 no-lifts per lift). The page uses the phone-settings judges, because on phone
squats the meet ones are red most of the time; the report's judges keep the meet settings. Manos's two
diagonal squats (both to depth): CNN 0.76 / 0.52 -> 0.40 / 0.29, transformer 0.34 / 0.53 -> 0.29 / 0.51.

Two passes over the video, like `plj.pose` + `plj.lifter`:
1. MoveNet MultiPose Lightning, 5 frames a second: everyone in the frame, tracked by box overlap and
   joint distance (with linear motion prediction; fragments of one person joined). The lifter is the
   track `plj.lifter.score_tracks` would pick (present, central, big, moving vertically; the one lying
   down for bench) without its squat hand cue, which MultiPose's hand positions next to the plates made
   pick spotters. Runner-up at least 0.6 x the best: the page asks "who is lifting?". A tap on the
   replay re-runs following the person tapped.
2. MoveNet Lightning, every frame (15 per second), on a square crop that follows the lifter's joints;
   when it drifts off the pass-1 lifter it is aimed at them again. Its joints are always the ones kept
   (pass 1's are coarser). Lightning rather than Thunder: on 22 broadcast clips (after the correction
   below) its joints are a little further from YOLO's (0.067 vs 0.059 body units), but the panel's
   verdict matched the verdict on YOLO joints as often or more (17/21 vs 14/20), and it is 3.6x faster
   and 8 MB smaller.

The replay plays the video with the skeleton the referees saw (smoothed, corrected joints) drawn over it,
between two pose frames interpolated, so it follows the person at the video's own frame rate.

On 22 broadcast clips (trimmed to the lift; YOLO + plj.lifter as the reference): deadlifts always found;
squats are crowded with spotters, so the page asks (the lifter among the choices in 8/8); MultiPose misses
some lying bench lifters. Phone videos of one lifter are the easy case.

Live mode (the "Live judge" button, only where the page may use the camera, e.g. GitHub Pages; not inside
the Claude app): the camera plays in the page by itself and the skeleton is drawn over it as fast as the
models run (at most 20 frames a second; pose-core `liveTracker`: MultiPose every 8th frame, Lightning
every frame, frames read at 480 px through a GPU canvas). A 40 s buffer is resampled to 15 frames a
second, and a rep is judged once it has ended for a second: its three lights show over the camera for
6 s and it gets a chip below the lights. Each rep keeps its own recording (MediaRecorder, restarted after
every judged rep; the last 12 are kept), so after Stop, or a tap on a chip, the rep replays as video with
the skeleton over it. Tap the picture to switch to another person.

Camera guide. The referees only saw the meet cameras: for the standing lifter, shoulder width 0.59-0.72 and
hip width 0.39-0.48 of the torso length (in front, 20-35 degrees to one side), head to feet 56-78 % of the
picture's height (30 broadcast lifts, YOLO joints). Side-on phone squats are far outside that in almost
every input of the CNN (hips overlap, knees far forward, true joint angles; at home also the arms: hands at
the chin instead of on a bar, elbow 5-54 vs 72-119 degrees): on 11 side-view phone squats (rishic3/DepthCheck,
RanGlad12/ATG.AI) the CNN said no-lift on 9 and the rule book stayed at its floor (0.36) on all. The page
shows how to film (a top view and the example lifter as the camera should see him), in live mode the same
figure over the camera with one instruction at a time (whole body, distance, middle; squats: sideways for
the depth check; bench and deadlift: not side-on; never from behind), and after a video a camera check
(side-on, from behind, cut off, small, hands at the chin in a squat).

Squat depth from the side. The learned rule book gives its depth rule a reliability of about 0, so the
three referees cannot flag a high squat. From the meet camera depth is hardly visible, whatever the pose
model: on 292 squats (73 with a depth red card; EPF 2025, Worlds 2024, Juniors 2025) the deepest
hip-below-knee margin around the bottom separates depth red cards from good squats with AUC 0.63 with the
pipeline's YOLO joints and 0.58 with BlazePose Full on the page's crop (difference +0.05, 95 % bootstrap CI
-0.03 to +0.12; correlation of the two margins 0.65), and BlazePose puts 56 % of the good squats above the
IPF line. The camera sees the lifter from the front at an angle, so the thighs point at the lens
(`test/meet_depth_*`). The body outline (BlazePose's segmentation; Manos's idea, 3 Dec) does no better: the
bottom of the trunk seen in the gap between the legs, below the knees, gives AUC 0.66 against 0.64 for YOLO on
the same 238 squats (difference +0.02, CI -0.07 to +0.11; both together 0.68; `test/meet_outline*`). A 3D body
does (3 Dec, `9_sam3d_depth.bat`): SAM 3D Body's hip below the knee in 3D gives AUC 0.74-0.75 on the same 292
squats (vs 0.63, difference +0.11 to +0.13, 95 % CI from +0.05 to +0.19; better at every meet), and only 9-10 %
of good squats measure above the IPF line instead of 62 %; flagging half of the depth red cards flags 17 % of
good squats instead of 34 %. "Up" from the camera, the feet plane or the session's feet planes (camera tilt 4-11
degrees) all agree. Tuned on the dev competitions only (Worlds and Juniors, never EPF; `test/meet_sam3d_tune.py`):
225 variants ("up", the IPF hip crease and top of the knee on the mesh surface instead of the joints, legs,
frames) all score within noise of the measure fixed before the run (dev AUC 0.68-0.76 vs 0.74), so it is kept;
the smallest 3D knee angle at the bottom is as good (0.76) and both together a little better (0.77, +0.04, CI
+0.01 to +0.07). The meet judges get both as rules of the learned rule book (`plj/depth3d.py`, after
`9_sam3d_depth.bat all`); the phone page cannot run a 631M-parameter 3D model, so its rule book leaves them out.
For a squat filmed side-on, the page runs BlazePose Full (MediaPipe's
pose model in the TF.js conversion, 6.3 MB, loaded only then) on the frames around MoveNet's lowest hip, on
a crop turned so the torso is upright as in MediaPipe's own pipeline (unturned, it misplaced the legs of a
forward-leaning squatter). BlazePose's hips and knees are joint centres; MoveNet (Lightning and Thunder)
puts the hip at the top back of the pelvis in a deep squat. IPF: the hip crease below the top of the knee,
about the hip joint 0.07 thigh lengths below the knee joint: DEPTH ✓ from 0.12, ≈ between 0 and 0.12, ✗ at
0 or above, which makes the lift a no-lift (red card) whatever the panel says. The replay draws the knee's
height and the hip at the deepest frame (KEY jumps there). Only side-on views are measured (view < 0.5,
the camera within about 25 degrees of the lifter's side; side-view phone squats measure 0.04-0.36, the meet
camera 1.0): from a diagonal the near thigh points at the lens and the far hip hides, so the two legs
disagree. Manos's own squats from about 50 degrees (view 0.75 and 0.77, 1 Dec) read 43 % and 33 % of a thigh
above the knee, though both were to depth (Manos): two false red cards (the limit was 0.85 then; now 0.5).
From behind (recognised by the lifter's left joints on the picture's left), with the phone on the floor,
BlazePose read a parallel squat as 15 % of a thigh high. In live mode the depth is measured from the rep's
recording in the background and added to its chip. Not validated against judged side-on phone squats yet.

Video size: the page reads about 15 frames a second by seeking, and each seek decodes whole frames. 8K phone
video (7680x4320 HEVC, 36-123 MB for 4-12 s, Manos's phone) is refused with a message to film at 1080p or 4K:
phones run out of video memory on it (probably the "memory issue" Manos saw on upload, 1 Dec), and the pose
model needs 640 pixels.

MoveNet's joints are corrected towards the YOLO-pose convention the judges learned from
(`test/movenet_cal.json`, judge-core `adapt_keypoints`): shoulders pulled together (MoveNet's sit ~16 %
wider, which made the body unit too big), hips slightly, and each joint shifted along the body axis.
Fitted on 18 broadcast clips for each model (fit_calibration.js; Thunder: joint distance to YOLO
0.068 -> 0.059 body units, bar travel bias -0.07 -> 0.00, knee angle at the bottom +4.6 -> +0.7 deg;
Lightning, the model the page uses, has its own fit: 0.067 after it, `test/movenet_cal.json`).

## Files

| | |
|---|---|
| `src/judge-core.js` | the Python pipeline and the three judges in plain JavaScript (browser and Node) |
| `src/pose-core.js` | MoveNet passes, lifter tracking and choice, live tracker (browser and Node) |
| `src/page.html` | the page (judge-core.js and pose-core.js are inlined by the build) |
| `build.py` | writes `dist/`: `index.html`, `judges/*.json`, `movenet/` (model + `weights.bin`, or base64 text for an artifact), `example.json` |
| `pack_judges.py` | the transformer's and CNN's weights as float16 (3.5 -> 0.9 MB; outputs change by < 1e-3) |
| `test/make_parity.py` | Python reference outputs (phone mode: one camera shot) for 12 competition attempts |
| `test/parity.js` | the JavaScript pipeline against them (signals, segment, features, sequence) |
| `test/make_rand_judges.py`, `test/judge_parity.js` | the transformer and CNN forward passes against PyTorch |
| `test/e2e.js` | the built page in headless Chromium on video clips |
| `test/compare_pose.js` | MoveNet (page) against YOLO (training data) on the same frames |
| `test/run_pose.js` | the page's pose passes in Node (WebAssembly) on clips decoded by ffmpeg |
| `test/eval_select.js` | does the first pass pick the lifter plj.lifter picked? |
| `test/fit_calibration.js` | fits `movenet_cal.json` and reports features / judges before and after |
| `test/e2e_live.js` | live mode with a fake camera (slowed clip + scaled clock) |
| `test/hip_check.js`, `test/hip_viz.py` | Lightning vs Thunder hips and knees at squat bottoms on phone videos |
| `test/cnn_probe.js` | which sequence channels push the CNN to no-lift on phone squats; `DUMP=` writes their sequences (`phone_squats.json`) |
| `test/depth_check.js` | BlazePose depth at squat bottoms (the page's depth check, in Node) |
| `test/meet_depth_jobs.py`, `meet_depth.js`, `meet_depth_eval.py`, `meet_depth_figure.py` | BlazePose vs the pipeline's YOLO depth on meet squats with and without a depth red card (jobs, BlazePose in Node, AUCs, figure) |
| `test/meet_outline.js`, `meet_outline_eval.py` | the same squats with BlazePose's body outline: the trunk's bottom in the gap between the legs vs the knees |
| `test/meet_sam3d.py`, `meet_sam3d_eval.py`, `meet_depth_ids.json` | the same squats with a 3D body (SAM 3D Body, on the laptop's GPU: `9_sam3d_depth.bat`): hip below the knee in 3D, "up" from the camera, the feet plane or the session's feet planes; 3D knee angle |
| `test/meet_sam3d_tune.py` | the 3D depth's variants on the dev competitions only (up, mesh-surface hip crease and knee top, legs, frames) |
| `test/meet_sam3d_deadlift_eval.py` | deadlifts (`meet_depth_jobs.py --deadlifts`, `10_sam3d_deadlift.bat`): 3D knee and hip angles and torso lean at the top vs the pipeline's 2D angles, red cards vs good lifts |

## Build

```
python -m plj.app_export                       # judges -> plj_shared/results/app (8_app_export.bat)
python app/build.py --judges ../plj_shared/results/app --movenet <dir with movenet-lightning/-multipose .json+.bin> \
    --parity <make_parity.py output holding the example> --example wc24_m93b_053 --attempts <attempts.csv> --out app/dist
node app/test/parity.js && node app/test/judge_parity.js ../plj_shared/results/app
```

`--standalone` writes a complete HTML document for any web server (the repository's `docs/`, served by
GitHub Pages, where "Live judge" can use the camera); without it the page body for a claude.ai artifact. 
Checks on 1 Dec: judge parity with the
trained judges 1e-6 (transformer), 3e-6 (CNN); the example (wc24_m93b_053, squat no-lift 2 red / 1 white,
red card) is judged no-lift 2-1 with a red card (with the phone-settings judges, 22:09 export: no-lift 2-1,
yellow card; parity 1.3e-6 / 2.4e-6, float16 in the page < 1e-3); a held-out deadlift clip through the whole
page (WebGL, headless Chromium) good 3-0 like the referees; live mode with a fake camera judged the clip's
reps. Manos's five lifts (1 Dec, 720p copies of his 8K videos) with the phone judges: both squats good (3-0,
2-1), both benches good 2-1 (rules: arm lockout), the deadlift good 2-1; a side-view phone squat
(rclowangle1) good 2-1 with DEPTH ✓.
Where the lifter is tracked well, the MoveNet correction brings the judges' probabilities closer to what
they give on YOLO joints (mean |p - p_YOLO| 0.145 -> 0.096 over 9 clips).

MoveNet Lightning (`movenet-lightning.json` + `.bin`: int32 input 1 x 192 x 192 x 3, output 1 x 1 x 17 x 3
as y, x, score) and MultiPose Lightning (`movenet-multipose.json`: fed 1 x 256 x 256 x 3, output 1 x 6 x 56
= 17 x (y, x, score) + box y0, x0, y1, x1, score) are TF.js graph models (the @vladmandic/human-models
conversions). With `--standalone` the weights ship as `.bin`; for a claude.ai artifact as base64 text,
because that host serves only web media types. The standalone page downloads about 16 MB (MoveNet 14 MB,
judges 0.9 MB) plus TensorFlow.js from jsDelivr.

## Differences from the broadcast pipeline

* One camera shot (no cuts), so no shot splitting; the lifter is chosen from MoveNet MultiPose tracks
  (asked when unsure; tap the replay to pick someone else).
* Rule features are used as measured: one phone video is one "session", so there is nothing to
  align against (the rule book was fitted on broadcast-aligned features).
* MoveNet instead of YOLO-pose: same 17 COCO keypoints, different model.
