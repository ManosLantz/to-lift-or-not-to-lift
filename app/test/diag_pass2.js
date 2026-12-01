// Who is right when Thunder and the MultiPose lifter track disagree? One clip, against the YOLO lifter.
//   node diag_pass2.js <movenet dir> <clip> <pipeline.json> <trim.json>
const fs = require("fs");
const path = require("path");
const { execFileSync } = require("child_process");
const tf = require("@tensorflow/tfjs");
require("@tensorflow/tfjs-backend-wasm");
const PoseCore = require("../src/pose-core.js");
const [mdir, pipe, trimPath, ...clipList] = process.argv.slice(2);
async function load(name) {
  const mj = JSON.parse(fs.readFileSync(path.join(mdir, name + ".json")));
  const bin = Buffer.concat(mj.weightsManifest.flatMap((g) => g.paths.map((p) => fs.readFileSync(path.join(mdir, p)))));
  return tf.loadGraphModel(tf.io.fromMemory({ modelTopology: mj.modelTopology, weightSpecs: mj.weightsManifest.flatMap((g) => g.weights),
    weightData: bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length), format: mj.format }));
}
(async () => {
  await tf.setBackend("wasm"); await tf.ready();
  const P = PoseCore.create(tf, { thunder: await load("movenet-thunder"), multi: await load("movenet-multipose") }, 15);
  for (const clip of clipList) {
  const aid = path.basename(clip).replace(/\.[^.]+$/, "").replace(/_trim$/, "");
  const yo = JSON.parse(fs.readFileSync(pipe)).find((r) => r.attempt_id === aid), k0 = JSON.parse(fs.readFileSync(trimPath))[aid].k0;
  const W = 640, H = 360;
  const raw = execFileSync("ffmpeg", ["-loglevel", "error", "-i", clip, "-vf", "fps=15", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], { maxBuffer: 2 ** 31 });
  const fsz = W * H * 3, n = Math.floor(raw.length / fsz);
  const readFrame = async (i) => tf.tensor3d(new Int32Array(raw.subarray(i * fsz, (i + 1) * fsz)), [H, W, 3], "int32");
  const row = yo.kps[yo.seg.key];
  const at = { x: (row[22] + row[24]) / 2, y: (row[23] + row[25]) / 2, i: yo.seg.key - k0 };
  const res = await P.analyse({ n, W, H, readFrame, at, keepRaw: true });
  const mid = (k, a, b) => [(k[a][0] + k[b][0]) / 2, (k[a][1] + k[b][1]) / 2];
  let both = 0, thunderRight = 0, multiRight = 0, neither = 0, disagree = 0;
  const rows = [];
  for (let i = 0; i < n; i++) {
    const y = yo.kps[k0 + i]; if (!y || y[22] === null || y[10] === null) continue;
    const yk = []; for (let j = 0; j < 17; j++) yk.push([y[2 * j], y[2 * j + 1]]);
    const torso = Math.hypot(mid(yk, 5, 6)[0] - mid(yk, 11, 12)[0], mid(yk, 5, 6)[1] - mid(yk, 11, 12)[1]);
    const d = (k) => (k ? Math.hypot(mid(k, 11, 12)[0] - mid(yk, 11, 12)[0], mid(k, 11, 12)[1] - mid(yk, 11, 12)[1]) / torso : Infinity);
    const dt = d(res.raw[i]), dm = d(res.lifterKp ? res.lifterKp[i] : null);
    const same = res.lifterKp && res.lifterKp[i] ? P.samePerson(res.raw[i], res.lifterKp[i]) : true;
    if (res.lifterKp && res.lifterKp[i]) {
      const L = res.lifterKp[i], T = res.raw[i], tl = Math.hypot(mid(L, 5, 6)[0] - mid(L, 11, 12)[0], mid(L, 5, 6)[1] - mid(L, 11, 12)[1]);
      rows.push({ dt, dm, hip: Math.hypot(mid(T, 11, 12)[0] - mid(L, 11, 12)[0], mid(T, 11, 12)[1] - mid(L, 11, 12)[1]) / tl,
        sh: Math.hypot(mid(T, 5, 6)[0] - mid(L, 5, 6)[0], mid(T, 5, 6)[1] - mid(L, 5, 6)[1]) / tl,
        tconf: (T[5][2] + T[6][2] + T[11][2] + T[12][2]) / 4, mconf: (L[5][2] + L[6][2] + L[11][2] + L[12][2]) / 4 });
    }
    if (!same) disagree++;
    if (!same) { if (dt < 0.4 && dm < 0.4) both++; else if (dt < 0.4) thunderRight++; else if (dm < 0.4) multiRight++; else neither++; }
  }
  fs.appendFileSync(process.env.DIAG_OUT || "/dev/null", rows.map((r) => JSON.stringify(Object.assign({ aid }, r))).join("\n") + "\n");
  console.log(`${aid}: ${n} frames, disagreements ${disagree}: both on the lifter ${both}, Thunder right ${thunderRight}, MultiPose right ${multiRight}, neither ${neither}`);
  }
})().catch((e) => { console.error(e); process.exit(1); });
