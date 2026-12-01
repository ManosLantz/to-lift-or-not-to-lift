// Parity of the JavaScript pipeline with the Python one (make_parity.py output).
const J = require("../src/judge-core.js");
const recs = require("./parity_pipeline.json");
const num = (v) => (v === null || v === undefined ? NaN : v);
let worst = { kps: 0, unit: 0, feat: 0, X: 0 }, fails = 0;
function maxDiff(a, b) { let m = 0; for (let i = 0; i < a.length; i++) { const x = num(a[i]), y = num(b[i]);
  if (Number.isNaN(x) !== Number.isNaN(y)) return Infinity; if (!Number.isNaN(x)) m = Math.max(m, Math.abs(x - y)); } return m; }
for (const r of recs) {
  const T = r.t.length;
  const kps = r.kps.map((row) => { const f = []; for (let j = 0; j < 17; j++) f.push([num(row[2 * j]), num(row[2 * j + 1])]); return f; });
  const conf = r.conf.map((row) => row.map(num));
  const sig = J.make_signals(r.t, kps, conf);
  const dk = maxDiff(sig.kps.flatMap((f) => f.flatMap((p) => p)), r.sig_kps.flat());
  const du = maxDiff(sig.unit, r.unit), ds = maxDiff(sig.s, r.s);
  const [guess] = J.classify_lift(sig);
  const seg = J.find_lift(sig, r.lift);
  let msg = `${r.attempt_id.padEnd(18)} ${r.lift.padEnd(8)} kps ${dk.toExponential(1)} unit ${du.toExponential(1)} s ${ds.toExponential(1)} guess ${guess === r.guess ? "ok" : guess + "!=" + r.guess}`;
  worst.kps = Math.max(worst.kps, dk); worst.unit = Math.max(worst.unit, du, ds);
  if (guess !== r.guess) fails++;
  const pseg = r.seg;
  if (!pseg || !seg) { msg += ` seg ${seg ? "js only" : "-"}/${pseg ? "py only" : "-"}`; if (!!pseg !== !!seg) fails++; console.log(msg); continue; }
  const same = ["start", "key", "top", "end"].every((k) => seg[k] === pseg[k]) && Math.abs(seg.amplitude - pseg.amplitude) < 1e-6;
  msg += ` seg ${same ? "ok" : JSON.stringify([seg.start, seg.key, seg.top, seg.end]) + "!=" + JSON.stringify([pseg.start, pseg.key, pseg.top, pseg.end])}`;
  if (!same) { fails++; console.log(msg); continue; }
  const f = J.compute(sig, r.lift, seg);
  let fd = 0, bad = [];
  for (const [k, v] of Object.entries(r.features)) {
    if (k === "lift") continue;
    const a = typeof f[k] === "boolean" ? +f[k] : f[k], b = typeof v === "boolean" ? +v : num(v);
    const d = Number.isNaN(a) && Number.isNaN(b) ? 0 : Math.abs(a - b) / Math.max(1, Math.abs(b));
    if (!(d < 1e-6)) bad.push(`${k}: ${a} vs ${b}`);
    if (Number.isFinite(d)) fd = Math.max(fd, d);
  }
  worst.feat = Math.max(worst.feat, fd);
  const X = J.sequence(sig, r.lift, seg);
  const dx = Math.max(...X.map((row, c) => maxDiff(row, r.X[c])));
  worst.X = Math.max(worst.X, dx);
  msg += ` features ${bad.length ? "MISMATCH " + bad.join("; ") : "ok (" + fd.toExponential(1) + ")"} X ${dx.toExponential(1)}`;
  if (bad.length || !(dx < 1e-4)) fails++;
  console.log(msg);
}
console.log("worst:", JSON.stringify(worst), "failures:", fails);
process.exit(fails ? 1 : 0);
