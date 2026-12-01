// Judge parity: the JavaScript transformer and CNN against PyTorch outputs (fixtures.json).
//   node judge_parity.js <dir with transformer.json, cnn.json, fixtures.json>
const fs = require("fs");
const path = require("path");
const J = require("../src/judge-core.js");

const dir = process.argv[2];
const tf = J.unpack(JSON.parse(fs.readFileSync(path.join(dir, "transformer.json"))));   // float16 or plain
const cnn = J.unpack(JSON.parse(fs.readFileSync(path.join(dir, "cnn.json"))));
const fx = JSON.parse(fs.readFileSync(path.join(dir, "fixtures.json")));
let worstTf = 0, worstCard = 0, worstCnn = 0, fails = 0;
const t0 = Date.now();
for (const f of fx) {
  const r = J.transformer(tf, f.X, f.lift);
  r.per_net.forEach((p, i) => { worstTf = Math.max(worstTf, Math.abs(p - f.transformer_p[i])); });
  if (f.transformer_cards) {
    tf.nets.forEach((P, i) => {
      const o = J.transformerNet(tf, P, f.X, f.lift);
      o.cards.forEach((c, k) => { worstCard = Math.max(worstCard, Math.abs(c - f.transformer_cards[i][k])); });
    });
  }
  const c = J.cnn(cnn, f.X, f.lift);
  c.per_net.forEach((p, i) => { worstCnn = Math.max(worstCnn, Math.abs(p - f.cnn_p[i])); });
  console.log(`${f.attempt_id.padEnd(20)} ${f.lift.padEnd(9)} tf ${r.p_no.toFixed(4)} (py ${(f.transformer_p.reduce((a, b) => a + b) / f.transformer_p.length).toFixed(4)}) card ${r.card}  cnn ${c.p_no.toFixed(4)} (py ${(f.cnn_p.reduce((a, b) => a + b) / f.cnn_p.length).toFixed(4)})`);
}
const TOL = Number(process.argv[3] || 2e-4);   // 2e-3 for float16-packed judges
for (const [k, v] of [["transformer p", worstTf], ["transformer cards", worstCard], ["cnn p", worstCnn]]) {
  const ok = v < TOL; if (!ok) fails++;
  console.log(`${ok ? "ok  " : "FAIL"} ${k}: worst difference ${v.toExponential(2)}`);
}
console.log(`${fx.length} fixtures in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
process.exit(fails ? 1 : 0);
