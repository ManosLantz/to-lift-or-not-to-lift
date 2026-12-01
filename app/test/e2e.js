// End-to-end check of the built page in headless Chromium.
//   node e2e.js <dist dir> <tf.min.js> <out dir> [clip.webm ...]
// The CDN script and Google Fonts are served locally (the container cannot reach them).
const { chromium } = require("playwright");
const http = require("http");
const fs = require("fs");
const path = require("path");

const [dist, tfPath, outDir, ...clips] = process.argv.slice(2);
const yolo = process.env.YOLO ? (() => { const [pp, tp] = process.env.YOLO.split(","); return {
  rows: Object.fromEntries(JSON.parse(fs.readFileSync(pp)).map((r) => [r.attempt_id, r])), trim: JSON.parse(fs.readFileSync(tp)) }; })() : null;
fs.mkdirSync(outDir, { recursive: true });
const TYPES = { ".html": "text/html", ".json": "application/json", ".txt": "text/plain", ".js": "text/javascript" };
const server = http.createServer((req, res) => {
  const p = path.join(dist, decodeURIComponent(req.url.split("?")[0]).replace(/^\/$/, "/index.html"));
  if (!p.startsWith(path.resolve(dist)) || !fs.existsSync(p)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "content-type": (TYPES[path.extname(p)] || "application/octet-stream") + "; charset=utf-8" });
  fs.createReadStream(p).pipe(res);
});

(async () => {
  await new Promise((r) => server.listen(Number(process.env.PORT || 8765), r));
  const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"] });
  const page = await browser.newPage({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 2 });
  const logs = [];
  page.on("console", (m) => logs.push(`[${m.type()}] ${m.text()}`));
  page.on("pageerror", (e) => logs.push(`[pageerror] ${e.message}`));
  await page.route("https://cdn.jsdelivr.net/**", (route) => route.fulfill({ path: tfPath, contentType: "text/javascript" }));
  await page.route("https://fonts.googleapis.com/**", (route) => route.fulfill({ body: "", contentType: "text/css" }));
  const t0 = Date.now();
  await page.goto(`http://localhost:${process.env.PORT || 8765}/index.html`);
  await page.waitForFunction(() => !/Judging/.test(document.getElementById("verdict").textContent), null, { timeout: 60000 });
  const grab = () => page.evaluate(() => ({
    tag: document.getElementById("h-board").textContent,
    verdict: document.getElementById("verdict").textContent,
    score: document.getElementById("score").textContent,
    reason: document.getElementById("reason").textContent,
    lights: [0, 1, 2].map((i) => document.getElementById("lamp-" + i).className + " " + document.getElementById("jp-" + i).textContent),
    ref: document.getElementById("ref").hidden ? null : document.getElementById("ref").textContent,
    meas: Array.from(document.querySelectorAll("#meas div")).map((d) => d.textContent).join(" | "),
    status: document.getElementById("status").hidden ? null : document.getElementById("status-text").textContent,
    camera: document.getElementById("camcheck").hidden ? null : document.getElementById("camcheck").textContent,
    depth: document.getElementById("depth").hidden ? null : document.getElementById("depth").textContent,
    tensors: window.tf ? tf.memory().numTensors : null,
  }));
  console.log(`example (${((Date.now() - t0) / 1000).toFixed(1)} s):`, JSON.stringify(await grab(), null, 1));
  await page.click("#play");
  await page.waitForTimeout(1500);
  await page.screenshot({ path: path.join(outDir, "example.png"), fullPage: true });
  for (const clip of clips) {
    const t1 = Date.now();
    await page.setInputFiles("#pick", clip);
    // answer "who is lifting?" with the box nearest the YOLO lifter (YOLO=<pipeline.json>,<trim.json>), else box 1
    const name = path.basename(clip, ".webm").replace(/_trim$/, "");
    let asked = null;
    for (let waited = 0; waited < 900000; waited += 2000) {
      const st = await page.evaluate(() => ({ done: (/^Your /.test(document.getElementById("h-board").textContent) && document.getElementById("status").hidden) ||
        document.querySelector("#status-text.err") !== null, ask: /Who is lifting/.test(document.getElementById("status-text").textContent) ? window.__asking : null }));
      if (st.done) break;
      if (st.ask) {
        let k = 0;
        if (yolo && yolo.rows[name]) {
          const fr = await page.evaluate(() => window.__askFrame), r = yolo.rows[name].kps[yolo.trim[name].k0 + (fr || 0)];
          if (r && r[22] !== null) {
            const hx = (r[22] + r[24]) / 2, hy = (r[23] + r[25]) / 2, W = await page.evaluate(() => (window.__frame || { W: 640 }).W), sx = W / 640;
            let bd = Infinity; st.ask.boxes.forEach((b, j) => { const d = Math.hypot((b[0] + b[2]) / 2 - hx * sx, (b[1] + b[3]) / 2 - hy * sx); if (d < bd) { bd = d; k = j; } });
          }
        }
        asked = { candidates: st.ask.boxes.length, chose: k + 1 };
        await page.evaluate((k) => { window.__asking = null; }, k);
        await page.click(`#lift-pick button:nth-child(${k + 1})`);
      }
      await page.waitForTimeout(2000);
    }
    const res = await grab();
    res.backend = await page.evaluate(() => (window.tf ? tf.getBackend() : null));
    res.asked = asked;
    console.log(`${path.basename(clip)} (${((Date.now() - t1) / 1000).toFixed(0)} s):`, JSON.stringify(res, null, 1));
    const dump = await page.evaluate(() => {
      const c = window.__lastJudged; if (!c) return null;
      return { lift: c.lift, auto: c.auto, seg: c.seg, W: c.pose.W, H: c.pose.H, t: c.pose.t,
        kps: c.pose.kps.map((f) => f.flatMap((p) => p.map((v) => Math.round(v * 10) / 10))),
        conf: c.pose.conf.map((f) => f.map((v) => Math.round(v * 1000) / 1000)),
        rules: c.rules, tf: { p_no: c.tf.p_no, card: c.tf.card, per_net: c.tf.per_net }, cnn: c.cnn, panel: c.panel,
        boxes: c.pose.boxes, swaps: c.pose.swaps, people: window.__lastPeople ? window.__lastPeople.frames.map((f) => ({ i: f.i,
          people: f.people.map((q) => ({ box: q.box.map((v) => Math.round(v * 10) / 10), score: q.score,
            kp: q.kp.map((k) => k.map((v) => Math.round(v * 1000) / 1000)) })) })) : null };
    });
    if (dump) fs.writeFileSync(path.join(outDir, path.basename(clip, ".webm") + ".json"), JSON.stringify(dump));
    await page.click("#key");
    await page.waitForTimeout(800);
    await page.screenshot({ path: path.join(outDir, path.basename(clip, ".webm") + ".png"), fullPage: true });
    // reset the heading so the next clip's result is detected
    await page.evaluate(() => { document.getElementById("h-board").textContent = "next"; });
  }
  console.log(logs.filter((l) => !/Download the React DevTools/.test(l)).slice(0, 40).join("\n"));
  await browser.close();
  server.close();
})().catch((e) => { console.error(e); process.exit(1); });
