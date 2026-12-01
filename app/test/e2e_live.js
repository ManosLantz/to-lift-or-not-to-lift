// Live mode in headless Chromium with a fake camera playing a (slowed-down) clip.
//   node e2e_live.js <dist dir> <tf.min.js> <out dir> <camera.mjpeg> <slow-down factor> [seconds to run]
// The page's clock is scaled by 1 / factor (window.__liveTimeScale), so the lift runs at its real speed
// for the pipeline although the software-rendered pose models only manage about one frame a second.
const { chromium } = require("playwright");
const http = require("http");
const fs = require("fs");
const path = require("path");

const [dist, tfPath, outDir, cam, factor, secs] = process.argv.slice(2);
fs.mkdirSync(outDir, { recursive: true });
const TYPES = { ".html": "text/html", ".json": "application/json", ".txt": "text/plain", ".js": "text/javascript" };
const server = http.createServer((req, res) => {
  const p = path.join(dist, decodeURIComponent(req.url.split("?")[0]).replace(/^\/$/, "/index.html"));
  if (!p.startsWith(path.resolve(dist)) || !fs.existsSync(p)) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, { "content-type": (TYPES[path.extname(p)] || "application/octet-stream") + "; charset=utf-8" });
  fs.createReadStream(p).pipe(res);
});
(async () => {
  const port = Number(process.env.PORT || 8790);
  await new Promise((r) => server.listen(port, r));
  const browser = await chromium.launch({ args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist",
    "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", `--use-file-for-fake-video-capture=${path.resolve(cam)}`] });
  const ctx = await browser.newContext({ viewport: { width: 390, height: 844 }, deviceScaleFactor: 1, permissions: ["camera"] });
  const page = await ctx.newPage();
  const logs = [];
  page.on("console", (m) => logs.push(`[${m.type()}] ${m.text()}`));
  page.on("pageerror", (e) => logs.push(`[pageerror] ${e.message}`));
  await page.addInitScript((f) => { window.__liveTimeScale = 1 / f; }, Number(factor));
  await page.route("https://cdn.jsdelivr.net/**", (route) => route.fulfill({ path: tfPath, contentType: "text/javascript" }));
  await page.route("https://fonts.googleapis.com/**", (route) => route.fulfill({ body: "", contentType: "text/css" }));
  await page.goto(`http://localhost:${port}/index.html`);
  await page.waitForFunction(() => !/Judging/.test(document.getElementById("verdict").textContent), null, { timeout: 60000 });
  const visible = await page.evaluate(() => !document.getElementById("live-btn").hidden);
  console.log("live button visible:", visible);
  await page.click("#live-btn");
  const t0 = Date.now(), until = t0 + 1000 * Number(secs || 600);
  let shot = 0;
  while (Date.now() < until) {
    await page.waitForTimeout(10000);
    const st = await page.evaluate(() => ({ status: document.getElementById("status-text").textContent, tag: document.getElementById("h-board").textContent,
      reps: Array.from(document.querySelectorAll("#reps .rep")).map((r) => r.textContent + ":" + Array.from(r.querySelectorAll("i")).map((i) => i.className).join("")),
      verdict: document.getElementById("verdict").textContent }));
    console.log(`${((Date.now() - t0) / 1000).toFixed(0)} s: ${st.status} | ${st.tag} | ${st.verdict} | reps ${st.reps.join(" ")}`);
    if (shot++ % 3 === 0) await page.screenshot({ path: path.join(outDir, `live_${shot}.png`) });
    if (st.reps.length >= 1 && process.env.STOP_AFTER_REP) break;
  }
  await page.screenshot({ path: path.join(outDir, "live_end.png"), fullPage: true });
  await page.click("#live-btn");
  // after stopping: the last rep replays from its own recording, with the skeleton over it
  await page.waitForTimeout(4000);
  const vstate = () => page.evaluate(() => { const v = document.getElementById("vid"), c = window.__lastJudged;
    return { hidden: v.hidden, src: (v.currentSrc || "").slice(0, 5), duration: v.duration, time: Number(v.currentTime.toFixed(2)), ready: v.readyState,
      size: [v.videoWidth, v.videoHeight], vt0: c && c.vt0, vs: c && c.vs, seg: c && c.seg, replay: document.getElementById("h-replay").textContent }; });
  console.log("after stop:", JSON.stringify(await vstate()));
  await page.screenshot({ path: path.join(outDir, "live_stopped.png"), fullPage: true });
  await page.click("#key");
  await page.waitForTimeout(2500);
  console.log("key:", JSON.stringify(await vstate()));
  await page.locator("#stage").screenshot({ path: path.join(outDir, "live_rep_key.png") });
  await page.click("#play");
  await page.waitForTimeout(3000);
  console.log("playing:", JSON.stringify(await vstate()));
  await page.locator("#stage").screenshot({ path: path.join(outDir, "live_rep_play.png") });
  console.log(logs.filter((l) => /error|warn/i.test(l)).slice(0, 20).join("\n"));
  await browser.close();
  server.close();
})().catch((e) => { console.error(e); process.exit(1); });
