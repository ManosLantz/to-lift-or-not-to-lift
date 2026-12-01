// Candidate example lifts for the page: the page's own pipeline on YOLO keypoints (phone mode), next to the
// real referees.   node pick_example.js <judges dir> <attempts.csv> <pipeline.json> [<pipeline.json> ...]
const fs = require("fs");
const path = require("path");
const J = require("../src/judge-core.js");
const [jdir, attemptsCsv, ...pipes] = process.argv.slice(2);
const judges = Object.fromEntries(["rules", "transformer", "cnn"].map((n) => [n, JSON.parse(fs.readFileSync(path.join(jdir, n + ".json")))]));
const lines = fs.readFileSync(attemptsCsv, "utf8").split(/\r?\n/), head = lines[0].split(",");
const col = (name) => head.indexOf(name);
const att = {};
for (const l of lines.slice(1)) { const c = l.split(","); if (c.length > 10) att[c[col("attempt_id")]] = { lights: [c[col("light_1")], c[col("light_2")], c[col("light_3")]], decision: c[col("decision")], card: c[col("card")] }; }
const num = (v) => (v === null || v === undefined ? NaN : v);
for (const pipe of pipes) for (const r of JSON.parse(fs.readFileSync(pipe))) {
  const kps = r.kps.map((row) => { const f = []; for (let j = 0; j < 17; j++) f.push([num(row[2 * j]), num(row[2 * j + 1])]); return f; });
  const sig = J.make_signals(r.t, kps, r.conf.map((x) => x.map((v) => (v === null ? 0 : v))));
  const seg = J.find_lift(sig, r.lift);
  const a = att[r.attempt_id] || {};
  if (!seg) { console.log(`${r.attempt_id.padEnd(18)} ${r.lift.padEnd(8)} no segment`); continue; }
  const f = J.compute(sig, r.lift, seg), X = J.sequence(sig, r.lift, seg);
  const ru = J.ruleBook(judges.rules, f), cn = J.cnn(judges.cnn, X, r.lift), tr = J.transformer(judges.transformer, X, r.lift), p = J.panel(ru, cn, tr);
  const agree = (p.no ? "no" : "good") === a.decision;
  console.log(`${r.attempt_id.padEnd(18)} ${r.lift.padEnd(8)} real ${String(a.decision).padEnd(4)} ${(a.lights || []).map((l) => (l === "red" ? "R" : "W")).join("")} card ${String(a.card).padEnd(6)}` +
    ` | page ${p.no ? "NO  " : "good"} ${p.lights.map((l) => (l ? "R" : "W")).join("")} card ${String(p.card).padEnd(6)} [rules ${ru.p_no.toFixed(2)} cnn ${cn.p_no.toFixed(2)} tf ${tr.p_no.toFixed(2)} ${tr.card}]` +
    (agree ? "  agrees" : "") + (agree && p.no && p.card === a.card ? "  + card" : ""));
}
