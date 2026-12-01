// Squat bottoms on phone videos: MoveNet Lightning vs Thunder (raw joints), the smoothed joints the judges use,
// and the three judges' outputs. Writes <out>/<clip>.json (joints at the bottom frame) and prints a table.
//   NODE_PATH=... node hip_check.js <movenet dir> <judges dir> <out dir> clip ...
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");
const tf = require("@tensorflow/tfjs");
require("@tensorflow/tfjs-backend-wasm");
const PoseCore = require("../src/pose-core.js");
const J = require("../src/judge-core.js");

const [mdir, jdir, outDir, ...clips] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
async function load(name) {
  const mj = JSON.parse(fs.readFileSync(path.join(mdir, name + ".json")));
  const bin = Buffer.concat(mj.weightsManifest.flatMap((g) => g.paths.map((p) => fs.readFileSync(path.join(mdir, p)))));
  return tf.loadGraphModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest.flatMap((g) => g.weights),
    weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length), format: mj.format }));
}
const judges = { rules: JSON.parse(fs.readFileSync(path.join(jdir, "rules.json"))),
  transformer: J.unpack(JSON.parse(fs.readFileSync(path.join(jdir, "transformer.json")))),
  cnn: J.unpack(JSON.parse(fs.readFileSync(path.join(jdir, "cnn.json")))) };
const cals = { lightning: JSON.parse(fs.readFileSync(path.join(__dirname, "movenet_cal.json"))),
  thunder: JSON.parse(fs.readFileSync(path.join(__dirname, "movenet_cal_thunder.json"))) };

function judge(t, kps, conf, cal, W, H) {
  const k = J.adapt_keypoints(kps, conf, cal, null);
  const sig = J.make_signals(t, k, conf);
  if (!Number.isFinite(sig.L)) return { error: "no person" };
  const seg = J.find_lift(sig, "squat");
  if (!seg) return { error: "no squat found", sig };
  const f = J.compute(sig, "squat", seg), X = J.sequence(sig, "squat", seg);
  const rules = J.ruleBook(judges.rules, f), cnn = J.cnn(judges.cnn, X, "squat"), tfr = J.transformer(judges.transformer, X, "squat");
  return { sig, seg, f, rules, cnn, tf: tfr, panel: J.panel(rules, cnn, tfr) };
}

(async () => {
  await tf.setBackend("wasm"); await tf.ready();
  const multi = await load("movenet-multipose");
  const models = { lightning: await load("movenet-lightning"), thunder: await load("movenet-thunder") };
  for (const clip of clips) {
    const pr = JSON.parse(execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation",
      "-of", "json", clip]).toString()).streams[0];
    const rot = Math.abs(((pr.side_data_list || []).find((d) => d.rotation !== undefined) || {}).rotation || 0);
    let [w0, h0] = [pr.width, pr.height]; if (rot === 90 || rot === 270) [w0, h0] = [h0, w0];   // ffmpeg turns the frames upright
    const s = Math.min(1, 640 / Math.max(w0, h0)), W = Math.round(w0 * s / 2) * 2, H = Math.round(h0 * s / 2) * 2;
    const raw = execFileSync("ffmpeg", ["-loglevel", "error", "-i", clip, "-vf", `fps=15,scale=${W}:${H}`, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 2 ** 31 });
    const fsz = W * H * 3, n = Math.min(Math.floor(raw.length / fsz), 40 * 15);
    const readFrame = async (i) => tf.tensor3d(new Int32Array(raw.subarray(i * fsz, (i + 1) * fsz)), [H, W, 3], "int32");
    const name = path.basename(clip).replace(/\.[^.]+$/, "");
    const out = { name, W, H, n, models: {} };
    let people = null;
    for (const [mname, single] of Object.entries(models)) {
      const P = PoseCore.create(tf, { single, multi }, 15);
      const res = await P.analyse({ n, W, H, readFrame, lift: "squat", people, askLifter: async () => 0 });
      people = res.people;
      const kps = res.kps, conf = res.conf;
      const r = judge(res.t, kps, conf, cals[mname], W, H);
      // the bottom: the lowest raw mid-hip in the found squat (or in the whole clip)
      const midHip = (f) => (kps[f][11][1] + kps[f][12][1]) / 2;
      let lo = 0, hi = n - 1; if (r.seg) { lo = r.seg.start; hi = r.seg.end; }
      let b = lo; for (let f = lo; f <= hi; f++) if (midHip(f) > midHip(b)) b = f;
      out.models[mname] = { bottom: b, key: r.seg ? r.seg.key : null, raw: kps[b].map((p, j) => [p[0], p[1], conf[b][j]]),
        smooth: r.sig ? r.sig.kps[b] : null, smoothKey: r.sig && r.seg ? r.sig.kps[r.seg.key] : null, rawKey: r.seg ? kps[r.seg.key] : null,
        lights: r.panel ? r.panel.lights : null, p: r.panel ? [r.rules.p_no, r.cnn.p_no, r.tf.p_no] : null, error: r.error || null,
        depth: r.f ? r.f.depth : undefined, f: r.f || null };
      const hk = (k) => k ? ((k[11][1] + k[12][1]) / 2 - (k[13][1] + k[14][1]) / 2) : NaN;   // + : hips below knees (image y down)
      const thigh = Math.hypot((kps[b][11][0] + kps[b][12][0]) / 2 - (kps[b][13][0] + kps[b][14][0]) / 2, midHip(b) - (kps[b][13][1] + kps[b][14][1]) / 2);
      console.log(`${name.padEnd(16)} ${mname.padEnd(9)} bottom f${b} hip-knee raw ${(hk(kps[b]) / thigh).toFixed(2)} smooth ${(hk(r.sig && r.sig.kps[b]) / thigh).toFixed(2)} thighs` +
        `  lights ${r.panel ? r.panel.lights.map((x) => (x ? "R" : "w")).join("") : r.error}  p ${r.panel ? [r.rules.p_no, r.cnn.p_no, r.tf.p_no].map((v) => v.toFixed(2)).join("/") : ""}`);
    }
    fs.writeFileSync(path.join(outDir, name + ".json"), JSON.stringify(out));
  }
})().catch((e) => { console.error(e); process.exit(1); });
