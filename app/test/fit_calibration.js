// Fit the MoveNet -> YOLO keypoint correction on calibration clips, then report it on held-out clips.
//   node fit_calibration.js <calib dumps dir> <calib_pipeline.json> <calib trim.json> <out cal.json>
//                           [<test dumps dir> <parity_pipeline.json> <test trim.json> [judges dir]]
// Correction (judge-core adapt_keypoints): shoulders and hips pulled towards their midpoints (width
// ratios), then each joint shifted along the body axis (mid-hip -> mid-shoulder) by a constant in body units.
const fs = require("fs");
const path = require("path");
const J = require("../src/judge-core.js");
const [cdir, cpipe, ctrim, outCal, tdir, tpipe, ttrim, judgesDir] = process.argv.slice(2);
const num = (v) => (v === null || v === undefined ? NaN : v);
const med = (a) => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); return s.length ? (s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2) : NaN; };
const NAMES = Object.keys(J.KP);

function load(dir, pipe, trimPath) {
  const ys = Object.fromEntries(JSON.parse(fs.readFileSync(pipe)).map((r) => [r.attempt_id, r]));
  const trim = JSON.parse(fs.readFileSync(trimPath));
  const out = [];
  for (const aid of Object.keys(trim)) {
    const f = path.join(dir, aid + ".json"), f2 = path.join(dir, aid + "_trim.json");
    const p = fs.existsSync(f) ? f : fs.existsSync(f2) ? f2 : null;
    if (!p || !ys[aid]) continue;
    const mv = JSON.parse(fs.readFileSync(p)), yo = ys[aid], k0 = trim[aid].k0;
    const T = Math.min(mv.kps.length, yo.kps.length - k0), sx = 640 / mv.W;
    const yk = yo.kps.slice(k0, k0 + T).map((row) => { const fr = []; for (let j = 0; j < 17; j++) fr.push([num(row[2 * j]), num(row[2 * j + 1])]); return fr; });
    const yc = yo.conf.slice(k0, k0 + T).map((r) => r.map(num));
    const mk = mv.kps.slice(0, T).map((row) => { const fr = []; for (let j = 0; j < 17; j++) fr.push([row[2 * j] * sx, row[2 * j + 1] * sx]); return fr; });
    out.push({ aid, lift: yo.lift, decision: yo.decision, k0, t: mv.t.slice(0, T), yk, yc, mk, mc: mv.conf.slice(0, T) });
  }
  return out;
}
const mid = (f, a, b) => [(f[a][0] + f[b][0]) / 2, (f[a][1] + f[b][1]) / 2];
function axis(f) { const h = mid(f, 11, 12), s = mid(f, 5, 6), ux = s[0] - h[0], uy = s[1] - h[1], n = Math.hypot(ux, uy); return n > 1 ? [ux / n, uy / n] : null; }

// is the MoveNet person the same as the YOLO lifter? (mid-hip within one torso length)
function sameFrames(c) {
  const ok = [];
  for (let i = 0; i < c.mk.length; i++) {
    const y = c.yk[i], m = c.mk[i];
    if (!(c.yc[i][11] >= 0.3 && c.yc[i][12] >= 0.3 && c.yc[i][5] >= 0.3 && c.yc[i][6] >= 0.3)) { ok.push(false); continue; }
    const torso = Math.hypot(mid(y, 5, 6)[0] - mid(y, 11, 12)[0], mid(y, 5, 6)[1] - mid(y, 11, 12)[1]);
    ok.push(Math.hypot(mid(y, 11, 12)[0] - mid(m, 11, 12)[0], mid(y, 11, 12)[1] - mid(m, 11, 12)[1]) < torso);
  }
  return ok;
}

function fit(clips) {
  const rs = [], rh = [], along = {};
  for (const c of clips) {
    const ok = sameFrames(c), sig = J.make_signals(c.t, c.yk, c.yc), L = sig.L;
    if (!Number.isFinite(L)) continue;
    for (let i = 0; i < c.mk.length; i++) {
      if (!ok[i]) continue;
      const y = c.yk[i], m = c.mk[i], cy = c.yc[i], cm = c.mc[i];
      if (cy[5] >= 0.3 && cy[6] >= 0.3 && cm[5] >= 0.3 && cm[6] >= 0.3) rs.push(Math.hypot(y[5][0] - y[6][0], y[5][1] - y[6][1]) / Math.hypot(m[5][0] - m[6][0], m[5][1] - m[6][1]));
      if (cy[11] >= 0.3 && cy[12] >= 0.3 && cm[11] >= 0.3 && cm[12] >= 0.3) rh.push(Math.hypot(y[11][0] - y[12][0], y[11][1] - y[12][1]) / Math.hypot(m[11][0] - m[12][0], m[11][1] - m[12][1]));
    }
  }
  const cal = { shoulder_width: med(rs), hip_width: med(rh), along: {} };
  // along-axis offsets after the width correction
  for (const c of clips) {
    const ok = sameFrames(c), L = J.make_signals(c.t, c.yk, c.yc).L;
    if (!Number.isFinite(L)) continue;
    const mk = J.adapt_keypoints(c.mk, c.mc, Object.assign({}, cal, { along: {} }), L);
    for (let i = 0; i < mk.length; i++) {
      if (!ok[i]) continue;
      const u = axis(c.yk[i]); if (!u) continue;
      for (let j = 5; j < 17; j++) {
        if (!(c.yc[i][j] >= 0.3 && c.mc[i][j] >= 0.3)) continue;
        (along[NAMES[j]] = along[NAMES[j]] || []).push(((c.yk[i][j][0] - mk[i][j][0]) * u[0] + (c.yk[i][j][1] - mk[i][j][1]) * u[1]) / L);
      }
    }
  }
  for (const [k, v] of Object.entries(along)) cal.along[k] = med(v);
  // a convention difference between the two models is the same on both sides; left / right differences
  // come from the camera angle, so each pair gets its mean
  for (const j of ["shoulder", "elbow", "wrist", "hip", "knee", "ankle"]) {
    const m = (cal.along["l_" + j] + cal.along["r_" + j]) / 2;
    cal.along["l_" + j] = cal.along["r_" + j] = Math.round(m * 1000) / 1000;
  }
  cal.shoulder_width = Math.round(cal.shoulder_width * 1000) / 1000;
  cal.hip_width = Math.round(cal.hip_width * 1000) / 1000;
  return cal;
}

function report(clips, cal, judges, title) {
  console.log(`\n== ${title}: ${clips.length} clips`);
  const errs = { raw: [], cal: [] }, featDiff = { raw: {}, cal: {} };
  const verdicts = [];
  for (const c of clips) {
    const ok = sameFrames(c), share = ok.filter(Boolean).length / ok.length;
    const sigY = J.make_signals(c.t, c.yk, c.yc), L = sigY.L;
    const variants = { raw: c.mk, cal: J.adapt_keypoints(c.mk, c.mc, cal, null) };
    const row = [`${c.aid} ${c.lift.padEnd(8)} real ${c.decision.padEnd(4)} same person ${(100 * share).toFixed(0)}%`];
    const segY = J.find_lift(sigY, c.lift), fY = segY ? J.compute(sigY, c.lift, segY) : null;
    const judge = (sig, seg, f) => {
      if (!judges || !seg) return "";
      const X = J.sequence(sig, c.lift, seg), r = J.ruleBook(judges.rules, f), cn = J.cnn(judges.cnn, X, c.lift), tr = J.transformer(judges.transformer, X, c.lift), p = J.panel(r, cn, tr);
      return ` [${r.p_no.toFixed(2)} ${cn.p_no.toFixed(2)} ${tr.p_no.toFixed(2)} -> ${p.no ? "NO" : "ok"}]`;
    };
    row.push(`YOLO L ${L.toFixed(0)}${judge(sigY, segY, fY)}`);
    const v = { aid: c.aid, real: c.decision, yolo: null };
    for (const [name, mk] of Object.entries(variants)) {
      for (let i = 0; i < mk.length; i++) {
        if (!ok[i]) continue;
        for (let j = 5; j < 17; j++) if (c.yc[i][j] >= 0.3 && c.mc[i][j] >= 0.3) errs[name].push(Math.hypot(mk[i][j][0] - c.yk[i][j][0], mk[i][j][1] - c.yk[i][j][1]) / L);
      }
      const sig = J.make_signals(c.t, mk, c.mc), seg = J.find_lift(sig, c.lift), f = seg ? J.compute(sig, c.lift, seg) : null;
      if (f && fY) for (const k of Object.keys(fY)) if (typeof fY[k] === "number" && Number.isFinite(fY[k]) && Number.isFinite(f[k])) (featDiff[name][k] = featDiff[name][k] || []).push(f[k] - fY[k]);
      row.push(`${name} L ${sig.L.toFixed(0)}${judge(sig, seg, f)}`);
    }
    console.log("  " + row.join(" | "));
    verdicts.push(v);
  }
  console.log(`  joint distance to YOLO (median, body units): raw ${med(errs.raw).toFixed(3)}, calibrated ${med(errs.cal).toFixed(3)}`);
  const keys = Object.keys(featDiff.raw).filter((k) => featDiff.raw[k].length >= 3 && !/conf|torso_px|duration|_shots|zoom/.test(k));
  console.log("  feature difference to YOLO, median (raw -> calibrated):");
  for (const k of keys) console.log(`    ${k.padEnd(20)} ${med(featDiff.raw[k]).toFixed(3).padStart(8)} -> ${med(featDiff.cal[k] || []).toFixed(3).padStart(8)}   (n ${featDiff.raw[k].length})`);
}

const calib = load(cdir, cpipe, ctrim);
const cal = fit(calib);
console.log("calibration from", calib.length, "clips:", JSON.stringify(cal));
fs.writeFileSync(outCal, JSON.stringify(cal, null, 1));
let judges = null;
if (judgesDir) judges = Object.fromEntries(["rules", "transformer", "cnn"].map((n) => [n, JSON.parse(fs.readFileSync(path.join(judgesDir, n + ".json")))]));
report(calib, cal, judges, "calibration clips (fitted on these)");
if (tdir) report(load(tdir, tpipe, ttrim), cal, judges, "held-out clips");
