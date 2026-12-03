// BlazePose Full with its outline (segmentation) mask on each job frame (meet_depth_jobs.py output), the page's crop
// (torso upright, centred on the mid-hip), aimed by the pipeline's YOLO joints. Per frame: the crop's affine (crop ->
// image), BlazePose's 33 landmarks in image pixels, and the 256 x 256 mask as deflated uint8 (base64).
//   node app/test/meet_outline.js <models dir> <jobs.json from meet_depth_jobs.py> <out.json>     (resumes)
const fs = require("fs"), path = require("path"), zlib = require("zlib"), { execFileSync } = require("child_process");
const tf = require("@tensorflow/tfjs"); require("@tensorflow/tfjs-backend-wasm");
const [mdir, jobsPath, outPath] = process.argv.slice(2);
async function load(name) {
  const mj = JSON.parse(fs.readFileSync(path.join(mdir, name + ".json")));
  const bin = Buffer.concat(mj.weightsManifest.flatMap((g) => g.paths.map((p) => fs.readFileSync(path.join(mdir, p)))));
  return tf.loadGraphModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest.flatMap((g) => g.weights),
    weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length), format: mj.format }));
}
const sig = (v) => 1 / (1 + Math.exp(-v));
(async () => {
  await tf.setBackend("wasm"); await tf.ready();
  const model = await load("blazepose-full");
  const jobs = JSON.parse(fs.readFileSync(jobsPath));
  const done = fs.existsSync(outPath) ? JSON.parse(fs.readFileSync(outPath)) : [];
  const have = new Set(done.map((d) => d.id));
  const t0 = Date.now();
  for (const [n, job] of jobs.entries()) {
    if (have.has(job.id)) continue;
    const res = { id: job.id, W: job.W, H: job.H, frames: [] };
    for (const f of job.frames) {
      let raw;
      try {
        raw = execFileSync("ffmpeg", ["-loglevel", "error", "-ss", f.t.toFixed(3), "-i", job.clip, "-frames:v", "1",
          "-vf", `scale=${job.W}:${job.H}`, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 1 << 26 });
      } catch (e) { continue; }
      if (raw.length !== job.W * job.H * 3) continue;
      const frame = tf.tensor3d(new Int32Array(raw), [job.H, job.W, 3], "int32");
      const kp = f.kp, ok = (j) => kp[j][2] > 0.2 && kp[j][0] !== null;
      const mh = [(kp[11][0] + kp[12][0]) / 2, (kp[11][1] + kp[12][1]) / 2], ms = [(kp[5][0] + kp[6][0]) / 2, (kp[5][1] + kp[6][1]) / 2];
      const th = Math.atan2(ms[0] - mh[0], -(ms[1] - mh[1])), torso = Math.hypot(ms[0] - mh[0], ms[1] - mh[1]);
      let r = 0.6 * torso;
      for (let j = 0; j < 17; j++) if (ok(j)) r = Math.max(r, Math.hypot(kp[j][0] - mh[0], kp[j][1] - mh[1]));
      r += 0.25 * torso;
      const sc = 2 * r * 1.25 / 256, c = Math.cos(th), s = Math.sin(th);
      const A = [sc * c, -sc * s, mh[0] - 128 * sc * c + 128 * sc * s, sc * s, sc * c, mh[1] - 128 * sc * s - 128 * sc * c, 0, 0];
      const input = tf.tidy(() => tf.image.transform(frame.toFloat().div(255).expandDims(0), tf.tensor2d([A]), "bilinear", "constant", 0, [256, 256]));
      const outs = model.execute(input, ["Identity_2:0", "Identity_1:0", "Identity_3:0"]);
      const [ld, mask, flag] = await Promise.all(outs.map((t) => t.data()));
      input.dispose(); outs.forEach((t) => t.dispose()); frame.dispose();
      const lm = [];
      for (let i = 0; i < 33; i++) {
        const u = ld[5 * i], v = ld[5 * i + 1];
        lm.push([A[0] * u + A[1] * v + A[2], A[3] * u + A[4] * v + A[5], sig(ld[5 * i + 3])].map((x) => Math.round(x * 100) / 100));
      }
      const m8 = Buffer.from(Uint8Array.from(mask, (v) => Math.round(v * 255)));
      res.frames.push({ i: f.i, t: f.t, flag: Math.round(flag[0] * 1000) / 1000, A: A.slice(0, 6), lm,
        mask: zlib.deflateSync(m8, { level: 9 }).toString("base64") });
    }
    done.push(res);
    if (n % 10 === 9 || n === jobs.length - 1) {
      fs.writeFileSync(outPath, JSON.stringify(done));
      console.log(`${n + 1}/${jobs.length} (${((Date.now() - t0) / 1000).toFixed(0)} s)`);
    }
  }
  fs.writeFileSync(outPath, JSON.stringify(done));
})().catch((e) => { console.error(e); process.exit(1); });
