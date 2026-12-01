// Does the first pass pick the same lifter as the Python pipeline (YOLO + plj.lifter)? Variants of the score.
//   node eval_select.js <people dir> <pipeline.json>,<trim.json> [<pipeline.json>,<trim.json> ...]
const fs = require("fs");
const path = require("path");
const PoseCore = require("../src/pose-core.js");
const P = PoseCore.create(null, {}, 15);
const [pdir, ...sets] = process.argv.slice(2);
const num = (v) => (v === null || v === undefined ? NaN : v);
const med = (a) => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); return s.length ? s[Math.floor((s.length - 1) / 2)] : NaN; };

const clips = [];
for (const set of sets) {
  const [pipe, trimPath] = set.split(",");
  const ys = Object.fromEntries(JSON.parse(fs.readFileSync(pipe)).map((r) => [r.attempt_id, r]));
  const trim = JSON.parse(fs.readFileSync(trimPath));
  for (const [aid, tr] of Object.entries(trim)) {
    const f = [path.join(pdir, aid + ".json"), path.join(pdir, aid + "_trim.json")].find((p) => fs.existsSync(p));
    if (f && ys[aid]) clips.push({ aid, yo: ys[aid], k0: tr.k0, d: JSON.parse(fs.readFileSync(f)) });
  }
}
// distance of a track to the YOLO lifter (median over shared frames, in YOLO torso lengths)
function matchYolo(tk, c, sx) {
  const d = [];
  for (const q of tk.members) {
    const row = c.yo.kps[c.k0 + q.i], cf = c.yo.conf[c.k0 + q.i];
    if (!row || !(cf[5] >= 0.3 && cf[6] >= 0.3 && cf[11] >= 0.3 && cf[12] >= 0.3)) continue;
    const ys = [(row[10] + row[12]) / 2, (row[11] + row[13]) / 2], yh = [(row[22] + row[24]) / 2, (row[23] + row[25]) / 2];
    const torso = Math.hypot(ys[0] - yh[0], ys[1] - yh[1]);
    if (!(q.kp[11][2] >= 0.2 && q.kp[12][2] >= 0.2)) continue;
    const mh = [(q.kp[11][0] + q.kp[12][0]) / 2 * sx, (q.kp[11][1] + q.kp[12][1]) / 2 * sx];
    d.push(Math.hypot(mh[0] - yh[0], mh[1] - yh[1]) / torso);
  }
  return d.length >= 3 ? med(d) : Infinity;
}
const stats = {};
let reachable = 0;
for (const c of clips) {
  const sx = 640 / c.d.W;
  const row = [`${c.aid.padEnd(15)} ${c.yo.lift.padEnd(8)}`];
  for (const lift of [c.yo.lift, "auto"]) {
    const key = lift === "auto" ? "auto" : "lift known";
    const st = stats[key] = stats[key] || { right: 0, asked: 0, askedFound: 0, sure: 0, sureRight: 0 };
    const ranked = P.rank(c.d.people, c.d.W, c.d.H, lift);
    const dist = ranked.map((r) => matchYolo(r.tk, c, sx)), any = dist.some((v) => v < 0.5);
    if (lift !== "auto" && any) reachable++;
    const right = dist[0] < 0.5, amb = P.ambiguous(ranked);
    if (right) st.right++;
    if (amb) { st.asked++; if (dist.slice(0, 4).some((v) => v < 0.5)) st.askedFound++; }
    else { st.sure++; if (right) st.sureRight++; }
    row.push(`${key}: ${String(ranked.length).padStart(2)} tracks, top ${right ? "lifter" : "OTHER "} ${amb ? "(ask)" : "     "} 2nd/1st ${ranked.length > 1 ? (ranked[1].score / ranked[0].score).toFixed(2) : "-   "}`);
  }
  console.log(row.join(" | "));
}
console.log(`\n${clips.length} clips; the lifter is one of the tracks in ${reachable}`);
for (const [k, st] of Object.entries(stats))
  console.log(`  ${k.padEnd(10)} top pick right ${st.right}/${clips.length}; sure in ${st.sure} (right ${st.sureRight}); asks in ${st.asked} (lifter among the choices ${st.askedFound})`);
