// The page's pose passes (pose-core.js) in Node on the WebAssembly backend: decode clips with ffmpeg at
// 15 frames a second and write the same dump as e2e.js (keypoints, lifter boxes, people).
//   node run_pose.js <movenet dir: movenet-lightning.json/.bin, movenet-multipose.json/.bin> <out dir> <lift|auto> clip.webm ...
//   (SINGLE=movenet-thunder for Thunder)
// Needs @tensorflow/tfjs and @tensorflow/tfjs-backend-wasm (NODE_PATH to their node_modules).
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");
const tf = require("@tensorflow/tfjs");
require("@tensorflow/tfjs-backend-wasm");
const PoseCore = require("../src/pose-core.js");

// --tap-yolo=<pipeline.json>,<trim.json>: tap the YOLO lifter (mid-hip at the key frame), as a viewer would
let args = process.argv.slice(2);
const peopleOnly = args.includes("--people-only");
const tapArg = args.find((a) => a.startsWith("--tap-yolo="));
args = args.filter((a) => a !== "--people-only" && a !== tapArg);
const [mdir, outDir, lift, ...clips] = args;
const yolo = tapArg ? (() => { const [pp, tp] = tapArg.slice(11).split(","); return {
  rows: Object.fromEntries(JSON.parse(fs.readFileSync(pp)).map((r) => [r.attempt_id, r])), trim: JSON.parse(fs.readFileSync(tp)) }; })() : null;
fs.mkdirSync(outDir, { recursive: true });
async function load(name) {
  const mj = JSON.parse(fs.readFileSync(path.join(mdir, name + ".json")));
  const bin = Buffer.concat(mj.weightsManifest.flatMap((g) => g.paths.map((p) => fs.readFileSync(path.join(mdir, p)))));
  return tf.loadGraphModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest.flatMap((g) => g.weights),
    weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length), format: mj.format }));
}
(async () => {
  await tf.setBackend("wasm"); await tf.ready();
  const singleName = process.env.SINGLE || "movenet-lightning";        // the page's model (or movenet-thunder)
  const models = { single: await load(singleName), multi: await load(process.env.MULTI || "movenet-multipose") };
  const P = PoseCore.create(tf, models, 15);
  for (const clip of clips) {
    const t0 = Date.now();
    const probe = execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", clip]).toString().trim().split(",").map(Number);
    const s = Math.min(1, 720 / Math.max(...probe)), W = Math.round(probe[0] * s), H = Math.round(probe[1] * s);
    const raw = execFileSync("ffmpeg", ["-loglevel", "error", "-i", clip, "-vf", `fps=15,scale=${W}:${H}`, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 2 ** 31 });
    const fsz = W * H * 3, n = Math.min(Math.floor(raw.length / fsz), 40 * 15);
    const readFrame = async (i) => tf.tensor3d(new Int32Array(raw.subarray(i * fsz, (i + 1) * fsz)), [H, W, 3], "int32");
    let at = null;
    const aid = path.basename(clip).replace(/\.[^.]+$/, "").replace(/_trim$/, "");
    if (yolo && yolo.rows[aid] && yolo.rows[aid].seg) {
      const r = yolo.rows[aid], k = r.seg.key, row = r.kps[k], sx = W / 640;
      if (row && row[22] !== null) at = { x: (row[22] + row[24]) / 2 * sx, y: (row[23] + row[25]) / 2 * sx, i: k - yolo.trim[aid].k0 };
    }
    const res = await P.analyse({ n, W, H, readFrame, lift, peopleOnly, at });
    if (peopleOnly) {
      const r1 = (v) => Math.round(v * 10) / 10, r3 = (v) => Math.round(v * 1000) / 1000;
      fs.writeFileSync(path.join(outDir, path.basename(clip).replace(/\.[^.]+$/, "") + ".json"), JSON.stringify({ W, H, n,
        people: res.people.map((f) => ({ i: f.i, people: f.people.map((q) => ({ box: q.box.map(r1), score: r3(q.score), kp: q.kp.map((k) => k.map(r3)) })) })) }));
      console.log(`${path.basename(clip)}: people in ${res.people.length} frames, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
      continue;
    }
    const r1 = (v) => Math.round(v * 10) / 10, r3 = (v) => Math.round(v * 1000) / 1000;
    const dump = { W, H, t: res.t, kps: res.kps.map((f) => f.flatMap((p) => p.map(r1))), conf: res.conf.map((f) => f.map(r3)),
      boxes: res.boxes && res.boxes.map((b) => b && b.map(r1)), swaps: res.swaps,
      people: res.people.map((f) => ({ i: f.i, people: f.people.map((q) => ({ box: q.box.map(r1), score: r3(q.score), kp: q.kp.map((k) => k.map(r3)) })) })) };
    const name = path.basename(clip).replace(/\.[^.]+$/, "");
    fs.writeFileSync(path.join(outDir, name + ".json"), JSON.stringify(dump));
    console.log(`${name}: ${n} frames ${W}x${H}, ${res.swaps} re-aimed${at ? ", tapped" : ""}, ${((Date.now() - t0) / 1000).toFixed(0)} s`);
  }
})().catch((e) => { console.error(e); process.exit(1); });
