// Squat depth from the side with BlazePose (joint-centre hips): MoveNet finds the lifter and the squat's bottom,
// BlazePose reads hips and knees on a crop around the lifter in the frames around it.
//   NODE_PATH=... node depth_check.js <models dir> <out dir> [--model=blazepose-full] clip ...
// Writes <out>/<clip>.json (bottom frame, both models' joints) and prints the depth margin
// (hip below knee, + = deeper, in thigh lengths and in cm from BlazePose's world coordinates).
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");
const tf = require("@tensorflow/tfjs");
require("@tensorflow/tfjs-backend-wasm");
const PoseCore = require("../src/pose-core.js");
const J = require("../src/judge-core.js");

let args = process.argv.slice(2);
const mArg = args.find((a) => a.startsWith("--model="));
args = args.filter((a) => a !== mArg);
const BP = mArg ? mArg.slice(8) : "blazepose-full";
const [mdir, outDir, ...clips] = args;
fs.mkdirSync(outDir, { recursive: true });
async function load(name) {
  const mj = JSON.parse(fs.readFileSync(path.join(mdir, name + ".json")));
  const bin = Buffer.concat(mj.weightsManifest.flatMap((g) => g.paths.map((p) => fs.readFileSync(path.join(mdir, p)))));
  return tf.loadGraphModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest.flatMap((g) => g.weights),
    weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length), format: mj.format }));
}
const cal = JSON.parse(fs.readFileSync(path.join(__dirname, "movenet_cal.json")));
const sig1 = (v) => 1 / (1 + Math.exp(-v));

/** BlazePose landmarks on a crop around MoveNet's joints kp (frame pixels), turned so the hip -> shoulder line points
    up (as MediaPipe's own region of interest), centred on the mid-hip, 1.25 x the circle around the body:
    39 x [x, y, z, visibility] in frame pixels, plus the world coordinates (metres, hip-centred). */
async function blaze(model, frame, kp, W, H) {
  const ok = (j) => kp[j][2] > 0.2;
  const mh = [(kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2], ms = [(kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2];
  const th = Math.atan2(ms[0] - mh[0], -(ms[1] - mh[1]));             // 0 when the torso is upright
  const torso = Math.hypot(ms[0] - mh[0], ms[1] - mh[1]);
  let r = 0.6 * torso;                                                // the head reaches past the joints we see
  for (let j = 0; j < 17; j++) if (ok(j)) r = Math.max(r, Math.hypot(kp[j][0] - mh[0], kp[j][1] - mh[1]));
  r += 0.25 * torso;
  const side = 2 * r * 1.25, sc = side / 256, c = Math.cos(th), s = Math.sin(th);
  // output pixel (u, v) -> frame (x, y) = centre + R(th) * sc * ((u, v) - 128)
  const A = [sc * c, -sc * s, mh[0] - 128 * sc * c + 128 * sc * s, sc * s, sc * c, mh[1] - 128 * sc * s - 128 * sc * c, 0, 0];
  const input = tf.tidy(() => tf.image.transform(frame.toFloat().div(255).expandDims(0), tf.tensor2d([A]), "bilinear", "constant", 0, [256, 256]));
  const outs = model.execute(input, ["Identity_2:0", "Identity_3:0", "Identity_4:0"]);
  const [ld, flag, world] = await Promise.all(outs.map((t) => t.data()));
  input.dispose(); outs.forEach((t) => t.dispose());
  const lm = [];
  for (let i = 0; i < 39; i++) {
    const u = ld[5 * i], v = ld[5 * i + 1];
    lm.push([A[0] * u + A[1] * v + A[2], A[3] * u + A[4] * v + A[5], ld[5 * i + 2], sig1(ld[5 * i + 3])]);
  }
  // world coordinates are in the crop's frame: turn them back so y is the picture's vertical
  const wl = []; for (let i = 0; i < 39; i++) { const x = world[3 * i], y = world[3 * i + 1]; wl.push([c * x - s * y, s * x + c * y, world[3 * i + 2]]); }
  return { lm, flag: flag[0], world: wl, box: [mh[0], mh[1], side, th] };
}

(async () => {
  await tf.setBackend("wasm"); await tf.ready();
  const P = PoseCore.create(tf, { single: await load("movenet-lightning"), multi: await load("movenet-multipose") }, 15);
  const bp = await load(BP);
  for (const clip of clips) {
    const pr = JSON.parse(execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height:stream_side_data=rotation", "-of", "json", clip]).toString()).streams[0];
    const rot = Math.abs(((pr.side_data_list || []).find((d) => d.rotation !== undefined) || {}).rotation || 0);
    let [w0, h0] = [pr.width, pr.height]; if (rot === 90 || rot === 270) [w0, h0] = [h0, w0];
    const s = Math.min(1, 640 / Math.max(w0, h0)), W = Math.round(w0 * s / 2) * 2, H = Math.round(h0 * s / 2) * 2;
    const raw = execFileSync("ffmpeg", ["-loglevel", "error", "-i", clip, "-vf", `fps=15,scale=${W}:${H}`, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 2 ** 31 });
    const fsz = W * H * 3, n = Math.min(Math.floor(raw.length / fsz), 40 * 15);
    const readFrame = async (i) => tf.tensor3d(new Int32Array(raw.subarray(i * fsz, (i + 1) * fsz)), [H, W, 3], "int32");
    const res = await P.analyse({ n, W, H, readFrame, lift: "squat", askLifter: async () => 0 });
    const name = path.basename(clip).replace(/\.[^.]+$/, "");
    const sig = J.make_signals(res.t, J.adapt_keypoints(res.kps, res.conf, cal, null), res.conf);
    const seg = Number.isFinite(sig.L) && J.find_lift(sig, "squat");
    // frames around the bottom: MoveNet's lowest mid-hip in the found squat (or the whole clip)
    const kpc = res.kps.map((f, i) => f.map((p, j) => [p[0], p[1], res.conf[i][j]]));
    const mid = (i) => (kpc[i][11][1] + kpc[i][12][1]) / 2;
    let lo = 0, hi = n - 1; if (seg) { lo = seg.start; hi = seg.end; }
    let b = lo; for (let i = lo; i <= hi; i++) if (mid(i) > mid(b)) b = i;
    const out = { name, W, H, bottom: b, frames: [] };
    let best = null;
    for (let i = Math.max(0, b - 4); i <= Math.min(n - 1, b + 4); i++) {
      const frame = await readFrame(i);
      const r = await blaze(bp, frame, kpc[i], W, H);
      frame.dispose();
      // the side facing the camera: the hip and knee BlazePose sees best
      const vis = (a, k) => Math.min(r.lm[a][3], r.lm[k][3]);
      const [h, k] = vis(23, 25) >= vis(24, 26) ? [23, 25] : [24, 26];
      const thigh = Math.hypot(r.lm[h][0] - r.lm[k][0], r.lm[h][1] - r.lm[k][1]);
      const margin = (r.lm[h][1] - r.lm[k][1]) / thigh;                   // + : hip below knee
      const cm = (r.world[h][1] - r.world[k][1]) * 100;                     // world y is down too
      const mn = (kpc[i][11][1] + kpc[i][12][1]) / 2 - (kpc[i][13][1] + kpc[i][14][1]) / 2;
      const mthigh = Math.hypot((kpc[i][11][0] + kpc[i][12][0]) / 2 - (kpc[i][13][0] + kpc[i][14][0]) / 2, (kpc[i][11][1] + kpc[i][12][1]) / 2 - (kpc[i][13][1] + kpc[i][14][1]) / 2);
      const fr = { i, flag: r.flag, side: h === 23 ? "left" : "right", vis: vis(h, k), margin, cm, movenet: mn / mthigh, lm: r.lm.map((p) => p.map((v) => Math.round(v * 100) / 100)), kp: kpc[i] };
      out.frames.push(fr);
      if (!best || margin > best.margin) best = fr;
    }
    fs.writeFileSync(path.join(outDir, name + ".json"), JSON.stringify(out));
    console.log(`${name.padEnd(16)} bottom f${best.i} (${best.side}, vis ${best.vis.toFixed(2)}, flag ${best.flag.toFixed(2)}): ` +
      `BlazePose hip ${best.margin >= 0 ? "below" : "above"} knee by ${Math.abs(best.margin).toFixed(2)} thighs = ${best.cm.toFixed(1)} cm | MoveNet ${best.movenet.toFixed(2)} thighs`);
  }
})().catch((e) => { console.error(e); process.exit(1); });
