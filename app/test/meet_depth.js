// Squat depth from the meet camera, step 2 of 3: BlazePose Full (the phone page's crop: turned so the torso is
// upright, centred on the mid-hip) on each job's frames (meet_depth_jobs.py), aimed by the project's YOLO lifter
// joints. Writes per frame the hip-below-knee margin of each side (thigh lengths, + = deeper) and BlazePose's
// visibilities. Resumes: attempts already in <out.json> are skipped. Needs ffmpeg on the PATH.
//   node app/test/meet_depth.js <models dir: blazepose-full.json + weights> <jobs.json> <out.json>
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");
const tf = require("@tensorflow/tfjs");
require("@tensorflow/tfjs-backend-wasm");

let args = process.argv.slice(2);
const mArg = args.find((a) => a.startsWith("--model="));
args = args.filter((a) => a !== mArg);
const [mdir, jobsPath, outPath] = args;
const BP = mArg ? mArg.slice(8) : "blazepose-full";
async function load(name) {
  const mj = JSON.parse(fs.readFileSync(path.join(mdir, name + ".json")));
  const bin = Buffer.concat(mj.weightsManifest.flatMap((g) => g.paths.map((p) => fs.readFileSync(path.join(mdir, p)))));
  return tf.loadGraphModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest.flatMap((g) => g.weights),
    weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length), format: mj.format }));
}
const sig = (v) => 1 / (1 + Math.exp(-v));
async function blaze(model, frame, kp) {
  const ok = (j) => kp[j][2] > 0.2 && kp[j][0] !== null;
  const mh = [(kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2], ms = [(kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2];
  const th = Math.atan2(ms[0] - mh[0], -(ms[1] - mh[1])), torso = Math.hypot(ms[0] - mh[0], ms[1] - mh[1]);
  let r = 0.6 * torso;
  for (let j = 0; j < 17; j++) if (ok(j)) r = Math.max(r, Math.hypot(kp[j][0] - mh[0], kp[j][1] - mh[1]));
  r += 0.25 * torso;
  const sc = 2 * r * 1.25 / 256, c = Math.cos(th), s = Math.sin(th);
  const A = [sc * c, -sc * s, mh[0] - 128 * sc * c + 128 * sc * s, sc * s, sc * c, mh[1] - 128 * sc * s - 128 * sc * c, 0, 0];
  const input = tf.tidy(() => tf.image.transform(frame.toFloat().div(255).expandDims(0), tf.tensor2d([A]), "bilinear", "constant", 0, [256, 256]));
  const outs = model.execute(input, ["Identity_2:0", "Identity_3:0"]);
  const [ld, flag] = await Promise.all(outs.map((t) => t.data()));
  input.dispose(); outs.forEach((t) => t.dispose());
  const lm = [];
  for (let i = 0; i < 33; i++) {
    const u = ld[5 * i], v = ld[5 * i + 1];
    lm.push([A[0] * u + A[1] * v + A[2], A[3] * u + A[4] * v + A[5], sig(ld[5 * i + 3])]);
  }
  return { lm, flag: flag[0] };
}
const side = (lm, h, k) => {
  const thigh = Math.hypot(lm[h][0] - lm[k][0], lm[h][1] - lm[k][1]);
  return thigh > 3 ? (lm[h][1] - lm[k][1]) / thigh : null;
};
(async () => {
  await tf.setBackend("wasm"); await tf.ready();
  const model = await load(BP);
  const jobs = JSON.parse(fs.readFileSync(jobsPath));
  const done = fs.existsSync(outPath) ? JSON.parse(fs.readFileSync(outPath)) : [];
  const have = new Set(done.map((d) => d.id));
  const t0 = Date.now();
  for (const [n, job] of jobs.entries()) {
    if (have.has(job.id)) continue;
    const res = { id: job.id, frames: [] };
    for (const f of job.frames) {
      let raw;
      try {
        raw = execFileSync("ffmpeg", ["-loglevel", "error", "-ss", f.t.toFixed(3), "-i", job.clip, "-frames:v", "1",
          "-vf", `scale=${job.W}:${job.H}`, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 1 << 26 });
      } catch (e) { continue; }
      if (raw.length !== job.W * job.H * 3) continue;
      const frame = tf.tensor3d(new Int32Array(raw), [job.H, job.W, 3], "int32");
      const b = await blaze(model, frame, f.kp);
      frame.dispose();
      res.frames.push({ i: f.i, t: f.t, flag: b.flag, l: side(b.lm, 23, 25), r: side(b.lm, 24, 26),
        vl: Math.min(b.lm[23][2], b.lm[25][2]), vr: Math.min(b.lm[24][2], b.lm[26][2]),
        legs: [23, 24, 25, 26, 27, 28].map((j) => b.lm[j].map((v) => Math.round(v * 10) / 10)) });
    }
    done.push(res);
    if (n % 10 === 9 || n === jobs.length - 1) {
      fs.writeFileSync(outPath, JSON.stringify(done));
      console.log(`${n + 1}/${jobs.length} (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
    }
  }
  fs.writeFileSync(outPath, JSON.stringify(done));
})().catch((e) => { console.error(e); process.exit(1); });
