// MoveNet (the page) vs YOLO (the training data) on the same frames of a broadcast clip.
//   node compare_pose.js <page dump .json> <parity_pipeline.json> <attempt id> [first frame k0 of the trimmed clip] [judges dir]
// Both keypoint sets go through the same phone-mode pipeline over the same frames, so the
// differences come from the pose model alone.
const fs = require("fs");
const path = require("path");
const J = require("../src/judge-core.js");
const [dumpPath, parityPath, aid, k0s, judgesDir] = process.argv.slice(2);
const k0 = Number(k0s || 0);
const mv = JSON.parse(fs.readFileSync(dumpPath));
const yo = JSON.parse(fs.readFileSync(parityPath)).find((r) => r.attempt_id === aid);
const num = (v) => (v === null ? NaN : v);
const T = Math.min(mv.kps.length, yo.kps.length - k0);
const yk = yo.kps.slice(k0, k0 + T).map((row) => { const f = []; for (let j = 0; j < 17; j++) f.push([num(row[2 * j]), num(row[2 * j + 1])]); return f; });
const yc = yo.conf.slice(k0, k0 + T).map((r) => r.map(num));
const mk = mv.kps.slice(0, T).map((row) => { const f = []; for (let j = 0; j < 17; j++) f.push([row[2 * j], row[2 * j + 1]]); return f; });
const mc = mv.conf.slice(0, T);
const t = mv.t.slice(0, T);
// the page scales frames to at most 720 px; the YOLO keypoints are in 640 x 360 pixels
const sx = 640 / mv.W;
for (const f of mk) for (const p of f) { p[0] *= sx; p[1] *= sx; }
const sigY = J.make_signals(t, yk, yc), sigM = J.make_signals(t, mk, mc);
const L = sigY.L;
const names = Object.keys(J.KP);
const med = (a) => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : NaN; };
console.log(`${aid}: ${T} frames from frame ${k0}; body unit ${L.toFixed(1)} px (YOLO), ${sigM.L.toFixed(1)} px (MoveNet)`);
const rows = [];
const offsets = {};
for (let j = 5; j < 17; j++) {
  const d = [], ax = [], ay = [];
  for (let i = 0; i < T; i++) {
    if (!(yc[i][j] >= 0.3 && mc[i][j] >= 0.3)) continue;
    // offset in the body frame: "along" = from the hips towards the shoulders, "across" = perpendicular
    const sh = [(yk[i][5][0] + yk[i][6][0]) / 2, (yk[i][5][1] + yk[i][6][1]) / 2], hp = [(yk[i][11][0] + yk[i][12][0]) / 2, (yk[i][11][1] + yk[i][12][1]) / 2];
    const ux = sh[0] - hp[0], uy = sh[1] - hp[1], un = Math.hypot(ux, uy);
    const dx = mk[i][j][0] - yk[i][j][0], dy = mk[i][j][1] - yk[i][j][1];
    d.push(Math.hypot(dx, dy) / L);
    if (un > 1) { ax.push((dx * ux + dy * uy) / un / L); ay.push((dx * -uy + dy * ux) / un / L); }
  }
  offsets[names[j]] = { along: med(ax), across: med(ay), n: d.length };
  rows.push(`${names[j].padEnd(10)} dist ${med(d).toFixed(3)}  along ${med(ax) >= 0 ? "+" : ""}${med(ax).toFixed(3)}  (${d.length}/${T}, conf ${med(mc.map((r) => r[j])).toFixed(2)}/${med(yc.map((r) => r[j])).toFixed(2)})`);
}
console.log("MoveNet - YOLO in body units: median distance, median offset along the torso (+ = towards the head)\n  (frames both confident, median conf MoveNet/YOLO):\n  " + rows.join("\n  "));
if (mv.people && mv.boxes) {                       // the first pass (MultiPose) keypoints of the chosen lifter
  const iou = (a, b) => { const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1])); const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h; return u > 0 ? w * h / u : 0; };
  const dM = [], dT = [];
  for (const fr of mv.people) {
    const i = fr.i; if (i >= T || !mv.boxes[i] || !fr.people.length) continue;
    const q = fr.people.reduce((b, p) => (iou(p.box, mv.boxes[i]) > iou(b.box, mv.boxes[i]) ? p : b));
    for (let j = 5; j < 17; j++) {
      if (!(yc[i][j] >= 0.3 && q.kp[j][2] >= 0.3 && mc[i][j] >= 0.3)) continue;
      dM.push(Math.hypot(q.kp[j][0] * sx - yk[i][j][0], q.kp[j][1] * sx - yk[i][j][1]) / L);
      dT.push(Math.hypot(mk[i][j][0] - yk[i][j][0], mk[i][j][1] - yk[i][j][1]) / L);
    }
  }
  console.log(`same frames and joints: median distance to YOLO, MultiPose ${med(dM).toFixed(3)}, Thunder ${med(dT).toFixed(3)} body units (${dM.length} joint readings)`);
}
if (process.env.OFFSETS_OUT) fs.writeFileSync(process.env.OFFSETS_OUT, JSON.stringify(offsets));
let judges = null;
if (judgesDir) judges = Object.fromEntries(["rules", "transformer", "cnn"].map((n) => [n, JSON.parse(fs.readFileSync(path.join(judgesDir, n + ".json")))]));
for (const [name, sig] of [["YOLO", sigY], ["MoveNet", sigM]]) {
  const g = J.classify_lift(sig), seg = J.find_lift(sig, yo.lift);
  const f = seg ? J.compute(sig, yo.lift, seg) : {};
  const keys = yo.lift === "squat" ? ["depth_margin", "knee_angle_bottom", "knee_angle_end", "ascent_redip", "descent_s", "ascent_s"]
    : yo.lift === "bench" ? ["pause_s", "press_redip", "elbow_angle_end", "elbow_angle_bottom", "wrist_asym_end"]
      : ["knee_angle_top", "hip_angle_top", "hitch_deg", "top_hold_s", "lowered_frac", "amplitude"];
  console.log(`${name.padEnd(8)} guess ${g[0]} (wrist ${g[1].wrist_below_shoulder_at_low_point}, lying ${g[1].lying_s}) seg ${seg ? [seg.start, seg.key, seg.top, seg.end].map((v) => v + k0).join("/") : "none"}`);
  console.log(`         ${keys.map((k) => k + " " + (Number.isFinite(f[k]) ? f[k].toFixed(2) : f[k])).join(", ")}`);
  if (judges && seg) {
    const X = J.sequence(sig, yo.lift, seg);
    const r = J.ruleBook(judges.rules, f), c = J.cnn(judges.cnn, X, yo.lift), tr = J.transformer(judges.transformer, X, yo.lift);
    const p = J.panel(r, c, tr);
    console.log(`         rules ${r.p_no.toFixed(2)} cnn ${c.p_no.toFixed(2)} transformer ${tr.p_no.toFixed(2)} -> ${p.no ? "NO LIFT" : "good"} (${p.red} red${p.card ? ", " + p.card : ""})`);
  }
}
console.log(`real: ${yo.decision}`);
