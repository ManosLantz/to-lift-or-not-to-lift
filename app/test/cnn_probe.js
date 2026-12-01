// Why the CNN says no-lift on phone squats: the sequence channels of phone clips vs broadcast clips, and how its
// p(no lift) moves when one group of channels is mirrored or swapped for a broadcast clip's.
//   NODE_PATH=... node cnn_probe.js <movenet dir> <judges dir> <pipeline.json,...> clip ...
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");
const tf = require("@tensorflow/tfjs");
require("@tensorflow/tfjs-backend-wasm");
const PoseCore = require("../src/pose-core.js");
const J = require("../src/judge-core.js");

const [mdir, jdir, pipes, ...clips] = process.argv.slice(2);
async function load(name) {
  const mj = JSON.parse(fs.readFileSync(path.join(mdir, name + ".json")));
  const bin = Buffer.concat(mj.weightsManifest.flatMap((g) => g.paths.map((p) => fs.readFileSync(path.join(mdir, p)))));
  return tf.loadGraphModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest.flatMap((g) => g.weights),
    weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length), format: mj.format }));
}
const judges = { rules: JSON.parse(fs.readFileSync(path.join(jdir, "rules.json"))),
  transformer: J.unpack(JSON.parse(fs.readFileSync(path.join(jdir, "transformer.json")))),
  cnn: J.unpack(JSON.parse(fs.readFileSync(path.join(jdir, "cnn.json")))) };
const cal = JSON.parse(fs.readFileSync(path.join(__dirname, "movenet_cal.json")));
const NJ = (X) => (X.length - 5) / 2;                     // joints in the sequence: 2 channels each, then bar, 3 angles, mask
const xch = (X) => Array.from({ length: NJ(X) }, (_, j) => 2 * j);
const ych = (X) => Array.from({ length: NJ(X) }, (_, j) => 2 * j + 1);
const p = (X) => [J.cnn(judges.cnn, X, "squat").p_no, J.transformer(judges.transformer, X, "squat").p_no];

// broadcast squats (YOLO, Python pipeline): their sequences
const bc = pipes.split(",").flatMap((f) => JSON.parse(fs.readFileSync(f))).filter((r) => r.lift === "squat" && r.X);
const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
function chanStats(X) { return X.map((c) => ({ mean: mean(c), min: Math.min(...c), max: Math.max(...c) })); }
const bStats = bc.map((r) => chanStats(r.X));
console.log(`broadcast squats: ${bc.length}, channels ${bc[0].X.length} x ${bc[0].X[0].length}`);
for (const r of bc) {
  const [c, t] = p(r.X), fl = r.X.map((ch, i) => (xch(r.X).includes(i) ? ch.map((v) => -v) : ch));
  const [cf, tff] = p(fl);
  console.log(`  ${r.attempt_id.padEnd(16)} ${r.decision.padEnd(5)} cnn ${c.toFixed(2)} tf ${t.toFixed(2)} | mirrored: cnn ${cf.toFixed(2)} tf ${tff.toFixed(2)} | knee x at bottom ${r.X[16][32].toFixed(2)}`);
}

const dumped = [];
(async () => {
  await tf.setBackend("wasm"); await tf.ready();
  const P = PoseCore.create(tf, { single: await load("movenet-lightning"), multi: await load("movenet-multipose") }, 15);
  for (const clip of clips) {
    const pr = JSON.parse(execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation", "-of", "json", clip]).toString()).streams[0];
    const rot = Math.abs(((pr.side_data_list || []).find((d) => d.rotation !== undefined) || {}).rotation || 0);
    let [w0, h0] = [pr.width, pr.height]; if (rot === 90 || rot === 270) [w0, h0] = [h0, w0];
    const s = Math.min(1, 640 / Math.max(w0, h0)), W = Math.round(w0 * s / 2) * 2, H = Math.round(h0 * s / 2) * 2;
    const raw = execFileSync("ffmpeg", ["-loglevel", "error", "-i", clip, "-vf", `fps=15,scale=${W}:${H}`, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 2 ** 31 });
    const fsz = W * H * 3, n = Math.min(Math.floor(raw.length / fsz), 40 * 15);
    const readFrame = async (i) => tf.tensor3d(new Int32Array(raw.subarray(i * fsz, (i + 1) * fsz)), [H, W, 3], "int32");
    const res = await P.analyse({ n, W, H, readFrame, lift: "squat", askLifter: async () => 0 });
    const sig = J.make_signals(res.t, J.adapt_keypoints(res.kps, res.conf, cal, null), res.conf);
    const seg = Number.isFinite(sig.L) && J.find_lift(sig, "squat");
    const name = path.basename(clip).replace(/\.[^.]+$/, "");
    if (!seg) { console.log(`${name}: no squat found`); continue; }
    const X = J.sequence(sig, "squat", seg), [c0, t0] = p(X);
    if (process.env.DUMP) dumped.push({ id: name, X: X.map((c) => c.map((v) => Math.round(v * 1e5) / 1e5)) });
    // which channel groups make the CNN say no: mirror x; swap groups for each broadcast clip's and average
    const mir = X.map((ch, i) => (xch(X).includes(i) ? ch.map((v) => -v) : ch));
    const groups = { "x offsets": xch(X), "y offsets": ych(X), bar: [X.length - 5], "knee angle": [X.length - 4], "hip angle": [X.length - 3],
      "elbow angle": [X.length - 2], angles: [X.length - 4, X.length - 3, X.length - 2] };
    const swap = {};
    for (const [g, idx] of Object.entries(groups)) {
      const ps = bc.map((r) => p(X.map((ch, i) => (idx.includes(i) ? r.X[i] : ch)))[0]);
      swap[g] = mean(ps);
    }
    const kneeX = X[16][32];
    console.log(`${name.padEnd(16)} cnn ${c0.toFixed(2)} tf ${t0.toFixed(2)} | mirrored cnn ${p(mir)[0].toFixed(2)} tf ${p(mir)[1].toFixed(2)} | knee x mid ${kneeX.toFixed(2)} | cnn with broadcast ` +
      Object.entries(swap).map(([g, v]) => `${g} ${v.toFixed(2)}`).join(", "));
    // channel ranges vs broadcast
    const st = chanStats(X), off = [];
    st.forEach((c, i) => {
      const bm = bStats.map((b) => b[i].mean), lo = Math.min(...bm), hi = Math.max(...bm);
      if (c.mean < lo - 0.1 * (hi - lo + 0.05) || c.mean > hi + 0.1 * (hi - lo + 0.05)) off.push(`${i}:${c.mean.toFixed(2)} [${lo.toFixed(2)},${hi.toFixed(2)}]`);
    });
    console.log(`   outside the broadcast range: ${off.join("  ")}`);
  }
  if (process.env.DUMP) fs.writeFileSync(process.env.DUMP, JSON.stringify(dumped));
})().catch((e) => { console.error(e); process.exit(1); });
