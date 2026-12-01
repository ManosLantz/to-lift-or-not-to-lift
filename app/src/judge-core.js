/* Lift or no lift - the judging pipeline of plj (Python) in plain JavaScript.
   kinematics.make_signals / classify_lift / find_lift, features.compute / sequence,
   the learned rule book, the 1D CNN and the pose transformer. Checked against the
   Python outputs (test/parity.js). Image coordinates: x right, y DOWN. */
(function (root) {
  "use strict";
  const NaNv = Number.NaN;
  const isF = Number.isFinite;
  const KP = { nose: 0, l_eye: 1, r_eye: 2, l_ear: 3, r_ear: 4, l_shoulder: 5, r_shoulder: 6, l_elbow: 7,
    r_elbow: 8, l_wrist: 9, r_wrist: 10, l_hip: 11, r_hip: 12, l_knee: 13, r_knee: 14, l_ankle: 15, r_ankle: 16 };
  const LIFTS = ["squat", "bench", "deadlift"];
  const MIN_CONF = 0.3;
  const SCALE_GROUPS = [[["l_shoulder", "r_shoulder"]], [["l_hip", "r_hip"]],
    [["l_shoulder", "l_elbow"], ["r_shoulder", "r_elbow"], ["l_elbow", "l_wrist"], ["r_elbow", "r_wrist"]]];
  const ANCHOR_MIN_S = 2.5;
  const MIN_PROMINENCE = { squat: 0.12, bench: 0.12, deadlift: 0.3 };
  const PLAUSIBLE_AMPLITUDE = { squat: 1.3, bench: 0.8, deadlift: 1.2 };
  const MIN_DURATION = { squat: 1.0, bench: 1.2, deadlift: 0.6 };
  const SEQ_JOINTS = ["l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
    "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle"];

  // ------------------------------------------------------------------ numerics (numpy semantics)
  function pyRound(x) {                       // Python round(): halves go to the even neighbour
    const f = Math.floor(x), d = x - f;
    if (d > 0.5) return f + 1;
    if (d < 0.5) return f;
    return f % 2 === 0 ? f : f + 1;
  }
  const itrunc = Math.trunc;
  function fin(a) { const o = []; for (const v of a) if (isF(v)) o.push(v); return o; }
  function sorted(a) { return Float64Array.from(a).sort(); }
  function median(a) {                          // of finite values; NaN if none
    const s = sorted(fin(a)); const n = s.length;
    if (!n) return NaNv;
    return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
  }
  function percentile(a, q) {                   // np.percentile, linear, of finite values
    const s = sorted(fin(a)); const n = s.length;
    if (!n) return NaNv;
    const r = (q / 100) * (n - 1), lo = Math.floor(r), hi = Math.min(n - 1, lo + 1);
    return s[lo] + (s[hi] - s[lo]) * (r - lo);
  }
  function mean(a) { const f = fin(a); if (!f.length) return NaNv; let s = 0; for (const v of f) s += v; return s / f.length; }
  function maxF(a) { const f = fin(a); return f.length ? Math.max(...f) : NaNv; }
  function minF(a) { const f = fin(a); return f.length ? Math.min(...f) : NaNv; }
  function slice(a, i0, i1) { return Array.prototype.slice.call(a, Math.max(0, i0), i1); }
  function linspace(a, b, n) { const o = new Array(n); for (let i = 0; i < n; i++) o[i] = n === 1 ? a : a + (b - a) * i / (n - 1); return o; }
  function interp(x, xp, fp) {                 // np.interp
    const out = new Array(x.length);
    for (let i = 0; i < x.length; i++) {
      const v = x[i];
      if (v <= xp[0]) { out[i] = fp[0]; continue; }
      if (v >= xp[xp.length - 1]) { out[i] = fp[fp.length - 1]; continue; }
      let lo = 0, hi = xp.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xp[m] <= v) lo = m; else hi = m; }
      const w = (v - xp[lo]) / (xp[hi] - xp[lo]);
      out[i] = fp[lo] + (fp[hi] - fp[lo]) * w;
    }
    return out;
  }
  function gradient(f, x) {                     // np.gradient(f, x), edge_order 1
    const n = f.length, g = new Array(n);
    if (n < 2) return new Array(n).fill(NaNv);
    g[0] = (f[1] - f[0]) / (x[1] - x[0]);
    g[n - 1] = (f[n - 1] - f[n - 2]) / (x[n - 1] - x[n - 2]);
    for (let i = 1; i < n - 1; i++) {
      const d1 = x[i] - x[i - 1], d2 = x[i + 1] - x[i];
      const a = -d2 / (d1 * (d1 + d2)), b = (d2 - d1) / (d1 * d2), c = d1 / (d2 * (d1 + d2));
      g[i] = a * f[i - 1] + b * f[i] + c * f[i + 1];
    }
    return g;
  }

  // least squares polynomial fit (numpy polyfit / polyval) via normal equations in centred units
  function solve(A, b) {                         // Gaussian elimination with partial pivoting
    const n = b.length, M = A.map((r, i) => r.concat([b[i]]));
    for (let c = 0; c < n; c++) {
      let p = c;
      for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]];
      for (let r = 0; r < n; r++) {
        if (r === c) continue;
        const f = M[r][c] / M[c][c];
        for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k];
      }
    }
    return M.map((r, i) => r[n] / r[i]);
  }
  function polyfitEval(xs, ys, order, xe) {      // fit on (xs, ys), evaluate at xe
    const m = order + 1, A = [], b = new Array(m).fill(0);
    for (let i = 0; i < m; i++) A.push(new Array(m).fill(0));
    const cx = xs.reduce((s, v) => s + v, 0) / xs.length;
    for (let k = 0; k < xs.length; k++) {
      const z = xs[k] - cx, pw = [1];
      for (let i = 1; i < 2 * m; i++) pw.push(pw[i - 1] * z);
      for (let i = 0; i < m; i++) { b[i] += pw[i] * ys[k]; for (let j = 0; j < m; j++) A[i][j] += pw[i + j]; }
    }
    const c = solve(A, b);
    return xe.map((x) => { const z = x - cx; let v = 0, p = 1; for (let i = 0; i < m; i++) { v += c[i] * p; p *= z; } return v; });
  }
  const sgCache = {};
  function sgCoeffs(win, order) {                // smoothing weights of the centre point
    const key = win + "_" + order;
    if (sgCache[key]) return sgCache[key];
    const h = (win - 1) / 2, xs = [];
    for (let i = -h; i <= h; i++) xs.push(i);
    const w = [];
    for (let j = 0; j < win; j++) {               // response to a unit impulse at j
      const ys = xs.map((_, k) => (k === j ? 1 : 0));
      w.push(polyfitEval(xs, ys, order, [0])[0]);
    }
    return (sgCache[key] = w);
  }
  function savgol(x, win, order) {               // scipy.signal.savgol_filter, mode "interp"
    const n = x.length, h = (win - 1) / 2, c = sgCoeffs(win, order), y = new Array(n);
    for (let i = h; i < n - h; i++) { let s = 0; for (let j = 0; j < win; j++) s += c[j] * x[i - h + j]; y[i] = s; }
    const xs = []; for (let i = 0; i < win; i++) xs.push(i);
    const head = polyfitEval(xs, slice(x, 0, win), order, xs.slice(0, h));
    const tail = polyfitEval(xs, slice(x, n - win, n), order, xs.slice(win - h));
    for (let i = 0; i < h; i++) { y[i] = head[i]; y[n - h + i] = tail[i]; }
    return y;
  }

  // ------------------------------------------------------------------ kinematics helpers
  function fill_gaps(x, maxGap) {
    const n = x.length, out = Array.from(x);
    const idx = [], val = [];
    for (let i = 0; i < n; i++) if (!isNaN(x[i])) { idx.push(i); val.push(x[i]); }
    if (idx.length < 2) return out;
    const all = []; for (let i = 0; i < n; i++) all.push(i);
    const it = interp(all, idx, val);
    let i = 0;
    while (i < n) {
      if (isNaN(x[i])) {
        let j = i; while (j < n && isNaN(x[j])) j++;
        if (j - i <= maxGap) for (let k = i; k < j; k++) out[k] = it[k];
        i = j;
      } else i++;
    }
    return out;
  }
  function smooth(x, win, order = 2) {
    const out = Array.from(x);
    win = Math.max(order % 2 === 0 ? order + 3 : order + 2, win | 1);
    const n = x.length; let i = 0;
    while (i < n) {
      if (isNaN(x[i])) { i++; continue; }
      let j = i; while (j < n && !isNaN(x[j])) j++;
      if (j - i >= win) { const s = savgol(slice(x, i, j), win, order); for (let k = i; k < j; k++) out[k] = s[k - i]; }
      i = j;
    }
    return out;
  }
  function median3(x) {
    const n = x.length; if (n < 3) return Array.from(x);
    const out = Array.from(x);
    for (let i = 0; i < n; i++) {
      const a = x[Math.max(0, i - 1)], b = x[i], c = x[Math.min(n - 1, i + 1)];
      if (isF(a) && isF(b) && isF(c)) out[i] = a + b + c - Math.max(a, b, c) - Math.min(a, b, c);
    }
    return out;
  }
  function median_filter(x, k) {
    const n = x.length, h = Math.floor(k / 2), out = new Array(n).fill(NaNv);
    for (let i = 0; i < n; i++) {
      if (!isF(x[i])) continue;
      const w = [];
      for (let j = i - h; j <= i + h; j++) if (j >= 0 && j < n && isF(x[j])) w.push(x[j]);
      if (w.length) out[i] = median(w);
    }
    return out;
  }
  function angle(a, b, c) {                      // arrays of [x, y]
    return a.map((_, i) => {
      const v1x = a[i][0] - b[i][0], v1y = a[i][1] - b[i][1], v2x = c[i][0] - b[i][0], v2y = c[i][1] - b[i][1];
      const cos = (v1x * v2x + v1y * v2y) / (Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y) + 1e-9);
      return Math.acos(Math.min(1, Math.max(-1, cos))) * 180 / Math.PI;
    });
  }

  // Signals: kps[t][j] = [x, y]
  function Sig(o) { Object.assign(this, o); }
  Sig.prototype.p = function (name) { const j = KP[name]; return this.kps.map((f) => f[j]); };
  Sig.prototype.mid = function (a, b) {
    const pa = this.p(a), pb = this.p(b);
    return pa.map((u, i) => [0, 1].map((c) => {
      const m = (u[c] + pb[i][c]) / 2;
      return isNaN(m) ? (isNaN(u[c]) ? pb[i][c] : u[c]) : m;
    }));
  };
  Sig.prototype.dy = function (a, b) { return a.map((u, i) => (u[1] - b[i][1]) / this.unit[i]); };
  Sig.prototype.side_angle = function (a, b, c, how = "mean") {
    const L = angle(this.p("l_" + a), this.p("l_" + b), this.p("l_" + c));
    const R = angle(this.p("r_" + a), this.p("r_" + b), this.p("r_" + c));
    return L.map((l, i) => {
      const r = R[i], ok = [l, r].filter(isF);
      if (!ok.length) return NaNv;
      return how === "min" ? Math.min(...ok) : ok.reduce((s, v) => s + v, 0) / ok.length;
    });
  };

  function dist(k, a, b) { return k.map((f) => Math.hypot(f[KP[a]][0] - f[KP[b]][0], f[KP[a]][1] - f[KP[b]][1])); }

  function zoom_factor(k, fs) {
    const T = k.length, groups = [];
    for (const segs of SCALE_GROUPS) {
      const ratios = [];
      for (const [a, b] of segs) {
        const seg = dist(k, a, b);
        if (fin(seg).length < Math.max(5, 0.2 * T)) continue;
        const ref = median(seg);
        if (ref > 1) ratios.push(seg.map((v) => v / ref));
      }
      if (ratios.length) groups.push(ratios[0].map((_, i) => median(ratios.map((r) => r[i]))));
    }
    if (!groups.length) return new Array(T).fill(1);
    let s = groups[0].map((_, i) => median(groups.map((g) => g[i])));
    if (!fin(s).length) return new Array(T).fill(1);
    s = fill_gaps(s, T);
    const win = Math.max(5, pyRound(1.5 * fs) | 1);
    if (s.length >= win) s = savgol(s, win, 1);
    s = s.map((v) => Math.min(5, Math.max(0.2, v)));
    const m = median(s);
    return s.map((v) => v / m);
  }
  function body_size(k, s) {
    const torso = k.map((f, i) => {
      const sx = (f[5][0] + f[6][0]) / 2, sy = (f[5][1] + f[6][1]) / 2, hx = (f[11][0] + f[12][0]) / 2, hy = (f[11][1] + f[12][1]) / 2;
      return Math.hypot(sx - hx, sy - hy) / s[i];
    });
    const width = k.map((f, i) => Math.hypot(f[5][0] - f[6][0], f[5][1] - f[6][1]) / s[i]);
    const c = [];
    if (fin(torso).length >= 3) c.push(percentile(torso, 75));
    if (fin(width).length >= 3) c.push(1.4 * percentile(width, 75));
    return c.length ? Math.max(...c) : NaNv;
  }

  /** t: seconds (T); kps: T x 17 x [x, y] (NaN unknown); conf: T x 17. One camera shot. */
  function make_signals(t, kps, conf, smooth_s = 0.3, max_gap_s = 0.5) {
    const T = t.length;
    const dts = []; for (let i = 1; i < T; i++) dts.push(t[i] - t[i - 1]);
    const fs = T > 1 ? 1 / median(dts) : 15;
    const win = Math.max(5, pyRound(smooth_s * fs) | 1), gap = pyRound(max_gap_s * fs);
    let k = kps.map((f, i) => f.map((p, j) => (conf[i][j] < MIN_CONF ? [NaNv, NaNv] : [p[0], p[1]])));
    const unit = new Array(T).fill(NaNv), s = new Array(T).fill(NaNv), shot = new Array(T).fill(-1);
    let L = NaNv;
    if (k.some((f) => f.some((p) => isF(p[0]) || isF(p[1])))) {
      for (let j = 0; j < 17; j++) for (let c = 0; c < 2; c++) {
        const col = smooth(fill_gaps(median3(k.map((f) => f[j][c])), gap), win);
        for (let i = 0; i < T; i++) k[i][j][c] = col[i];
      }
      const ss = zoom_factor(k, fs), size = body_size(k, ss);
      if (isF(size) && size > 1) {
        for (let i = 0; i < T; i++) { s[i] = ss[i]; unit[i] = ss[i] * size; shot[i] = 0; }
        L = size;
      }
    } else {
      k = kps.map((f) => f.map(() => [NaNv, NaNv]));
    }
    return new Sig({ t: Array.from(t), kps: k, conf: conf.map((r) => Array.from(r)), unit, s, shot, L, fs });
  }

  /** Phone app: make MoveNet keypoints look like the YOLO-pose ones the judges learned from.
      cal = {shoulder_width, hip_width: YOLO / MoveNet width ratios, along: {joint: shift along the body axis
      (mid-hip -> mid-shoulder) in body units}}. L: body unit in pixels (estimated here when null). */
  function adapt_keypoints(kps, conf, cal, L) {
    const ok = (i, j) => conf[i][j] >= MIN_CONF && isF(kps[i][j][0]) && isF(kps[i][j][1]);
    const out = kps.map((f) => f.map((p) => [p[0], p[1]]));
    const pull = (i, a, b, r) => {
      if (!(ok(i, a) && ok(i, b)) || !isF(r)) return;
      const m = [(out[i][a][0] + out[i][b][0]) / 2, (out[i][a][1] + out[i][b][1]) / 2];
      for (const j of [a, b]) out[i][j] = [m[0] + (out[i][j][0] - m[0]) * r, m[1] + (out[i][j][1] - m[1]) * r];
    };
    for (let i = 0; i < out.length; i++) { pull(i, 5, 6, cal.shoulder_width); pull(i, 11, 12, cal.hip_width); }
    if (!isF(L)) {
      const torso = [], width = [];
      for (let i = 0; i < out.length; i++) {
        if (ok(i, 5) && ok(i, 6)) width.push(Math.hypot(out[i][5][0] - out[i][6][0], out[i][5][1] - out[i][6][1]));
        if (ok(i, 5) && ok(i, 6) && ok(i, 11) && ok(i, 12)) torso.push(Math.hypot((out[i][5][0] + out[i][6][0] - out[i][11][0] - out[i][12][0]) / 2,
          (out[i][5][1] + out[i][6][1] - out[i][11][1] - out[i][12][1]) / 2));
      }
      const c = [];
      if (torso.length >= 3) c.push(percentile(torso, 75));
      if (width.length >= 3) c.push(1.4 * percentile(width, 75));
      L = c.length ? Math.max(...c) : NaNv;
    }
    const along = cal.along || {};
    if (isF(L)) for (let i = 0; i < out.length; i++) {
      if (!(ok(i, 5) && ok(i, 6) && ok(i, 11) && ok(i, 12))) continue;
      const ux = (out[i][5][0] + out[i][6][0] - out[i][11][0] - out[i][12][0]) / 2, uy = (out[i][5][1] + out[i][6][1] - out[i][11][1] - out[i][12][1]) / 2;
      const n = Math.hypot(ux, uy); if (n < 1) continue;
      const shift = Object.keys(KP).map((name) => (isF(along[name]) ? along[name] * L : 0));
      for (let j = 0; j < 17; j++) if (shift[j]) { out[i][j][0] += shift[j] * ux / n; out[i][j][1] += shift[j] * uy / n; }
    }
    return out;
  }

  // ------------------------------------------------------------------ compact weights
  /** Judges' weight arrays may ship as float16 in base64 ({shape, f16}); unpack -> {shape, data: Float32Array}. */
  let H2F = null;
  function halfToFloat(h) {
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
    if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
    if (e === 31) return f ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  function b64bytes(str) {
    if (typeof Buffer !== "undefined" && typeof window === "undefined") return new Uint8Array(Buffer.from(str, "base64"));
    const bin = atob(str), out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  function unpack(o) {
    if (Array.isArray(o)) return o.map(unpack);
    if (o && typeof o === "object") {
      if (typeof o.f16 === "string") {
        if (!H2F) { H2F = new Float32Array(65536); for (let h = 0; h < 65536; h++) H2F[h] = halfToFloat(h); }
        const bytes = b64bytes(o.f16), n = bytes.length >> 1, data = new Float32Array(n);
        for (let i = 0; i < n; i++) data[i] = H2F[bytes[2 * i] | (bytes[2 * i + 1] << 8)];
        return { shape: o.shape, data };
      }
      const r = {};
      for (const k of Object.keys(o)) r[k] = unpack(o[k]);
      return r;
    }
    return o;
  }

  function torso_tilt(sig) {
    const h = sig.mid("l_hip", "r_hip"), sh = sig.mid("l_shoulder", "r_shoulder");
    return h.map((p, i) => Math.atan2(Math.abs(p[0] - sh[i][0]), p[1] - sh[i][1]) * 180 / Math.PI);
  }
  function longest_run(mask) { let best = 0, cur = 0; for (const m of mask) { cur = m ? cur + 1 : 0; best = Math.max(best, cur); } return best; }

  // scipy.signal.find_peaks(x, prominence=p): peaks, prominences, left / right bases
  function find_peaks(x, minProm) {
    const n = x.length, peaks = [];
    let i = 1;
    while (i < n - 1) {
      if (x[i - 1] < x[i]) {
        let ia = i + 1;
        while (ia < n - 1 && x[ia] === x[i]) ia++;
        if (x[ia] < x[i]) { peaks.push(Math.floor((i + ia - 1) / 2)); i = ia; continue; }
      }
      i++;
    }
    const out = { peaks: [], prominences: [], left_bases: [], right_bases: [] };
    for (const p of peaks) {
      let lmin = x[p], lb = p, j = p;
      while (j >= 0 && x[j] <= x[p]) { if (x[j] < lmin) { lmin = x[j]; lb = j; } j--; }
      let rmin = x[p], rb = p; j = p;
      while (j <= n - 1 && x[j] <= x[p]) { if (x[j] < rmin) { rmin = x[j]; rb = j; } j++; }
      const prom = x[p] - Math.max(lmin, rmin);
      if (prom >= minProm) { out.peaks.push(p); out.prominences.push(prom); out.left_bases.push(lb); out.right_bases.push(rb); }
    }
    return out;
  }
  function argsortDesc(a) { return a.map((v, i) => [v, i]).sort((p, q) => q[0] - p[0] || p[1] - q[1]).map((p) => p[1]); }

  function classify_lift(sig) {
    const tilt = torso_tilt(sig);
    const lying = longest_run(tilt.map((v) => (isF(v) ? v : 0) > 70)) / sig.fs;
    const info = { lying_s: Math.round(lying * 100) / 100 };
    if (lying >= 2.0) return ["bench", Object.assign(info, { confidence: Math.min(1, lying / 4) })];
    const sh = sig.mid("l_shoulder", "r_shoulder"), wr = sig.mid("l_wrist", "r_wrist"), an = sig.mid("l_ankle", "r_ankle");
    const anyAn = an.some((p) => isF(p[0]) || isF(p[1]));
    const h = anyAn ? sig.dy(an, sh) : sh.map((p, i) => -p[1] / sig.unit[i]);
    const hf = fill_gaps(h, h.length);
    if (!fin(hf).length || !isF(sig.L)) return ["unknown", Object.assign(info, { confidence: 0 })];
    const neg = hf.map((v) => -v), fillv = minF(neg);
    const pk = find_peaks(neg.map((v) => (isNaN(v) ? fillv : v)), 0.25);
    let k;
    if (pk.peaks.length) { let b = 0; for (let i = 1; i < pk.peaks.length; i++) if (pk.prominences[i] > pk.prominences[b]) b = i; k = pk.peaks[b]; }
    else { let b = -1; for (let i = 0; i < hf.length; i++) if (isF(hf[i]) && (b < 0 || hf[i] < hf[b])) b = i; k = b; }
    const lo = Math.max(0, k - itrunc(0.3 * sig.fs)), hi = Math.min(hf.length, k + itrunc(0.3 * sig.fs) + 1);
    const relA = slice(sig.dy(wr, sh), lo, hi), rel = fin(relA).length ? median(relA) : NaNv;
    info.wrist_below_shoulder_at_low_point = isF(rel) ? Math.round(rel * 1000) / 1000 : null;
    if (!isF(rel)) return ["unknown", Object.assign(info, { confidence: 0 })];
    return [rel < 0.6 ? "squat" : "deadlift", Object.assign(info, { confidence: Math.min(1, Math.abs(rel - 0.6) / 0.3) })];
  }

  function bar_signal(sig, lift) {
    const sh = sig.mid("l_shoulder", "r_shoulder");
    if (lift === "bench") return sig.dy(sig.mid("l_wrist", "r_wrist"), sh).map((v) => (v > 0.4 ? NaNv : v));
    const part = lift === "squat" ? sh : sig.mid("l_wrist", "r_wrist");
    const anchored = sig.dy(part, sig.mid("l_ankle", "r_ankle"));
    if (fin(anchored).length >= ANCHOR_MIN_S * sig.fs) return anchored;
    return part.map((p, i) => p[1] / sig.unit[i]);
  }
  function runs(valid, minLen = 1) {
    const out = []; let start = null;
    const v = Array.from(valid).concat([false]);
    for (let i = 0; i < v.length; i++) {
      if (v[i] && start === null) start = i;
      else if (!v[i] && start !== null) { if (i - start >= minLen) out.push([start, i - 1]); start = null; }
    }
    return out;
  }
  function posture_ok(sig, lift, c) {
    const k = c.key, s0 = c.start;
    if (lift === "squat") { const v = sig.dy(sig.mid("l_hip", "r_hip"), sig.mid("l_knee", "r_knee"))[k]; return !(v < -0.45); }
    if (lift === "bench") {
      const v = sig.dy(sig.mid("l_wrist", "r_wrist"), sig.mid("l_shoulder", "r_shoulder"));
      return !(v[k] < -0.5 || v[s0] > -0.25);
    }
    if (c.partial) return true;
    const v = sig.dy(sig.mid("l_wrist", "r_wrist"), sig.mid("l_knee", "r_knee"))[s0];
    return !(v < -0.15);
  }
  const LOWERED = (v) => (v === true ? 1.0 : v === null ? 0.6 : v === false ? 0.25 : 1.0);

  function candidates(yf, lift, fs) {
    const n = yf.length, out = [];
    if (lift === "squat" || lift === "bench") {
      const pk = find_peaks(yf, MIN_PROMINENCE[lift]);
      for (const i of argsortDesc(pk.prominences).slice(0, 3)) {
        const k = pk.peaks[i], lb = pk.left_bases[i], rb = pk.right_bases[i];
        const topBefore = minF(slice(yf, lb, k + 1)), topAfter = minF(slice(yf, k, rb + 1));
        const depth = yf[k] - topBefore;
        let s = k; while (s > lb && yf[s - 1] > topBefore + 0.08 * depth) s--;
        let e = k; while (e < rb && yf[e + 1] > topAfter + 0.08 * (yf[k] - topAfter)) e++;
        const top = e; e = Math.min(n - 1, e + itrunc(0.6 * fs));
        out.push({ start: s, key: k, top, end: e, amplitude: depth });
      }
      return out;
    }
    const yp = [maxF(slice(yf, 0, Math.max(1, itrunc(4 * fs))))].concat(Array.from(yf));
    const pk = find_peaks(yp.map((v) => -v), MIN_PROMINENCE[lift]);
    for (const i of argsortDesc(pk.prominences).slice(0, 5)) {
      let k = pk.peaks[i]; const lb = pk.left_bases[i], rb = pk.right_bases[i];
      const floorBefore = maxF(slice(yp, lb, k + 1)), rise = floorBefore - yp[k];
      let first = -1; for (let j = lb; j <= k; j++) if (yp[j] <= yp[k] + 0.08 * rise) { first = j; break; }
      k = Math.min(k, first < 0 ? lb : first);
      let s = k; while (s > lb && yp[s - 1] < floorBefore - 0.05 * rise) s--;
      let e = k; while (e < Math.min(rb, k + itrunc(4 * fs)) && e + 1 < yp.length && yp[e + 1] < yp[k] + 0.1 * rise) e++;
      const top = e;
      const after = slice(yp, top, Math.min(yp.length, top + itrunc(2.5 * fs) + 1));
      const lowered_frac = rise > 0 ? (maxF(after) - yp[k]) / rise : NaNv;
      const lowered = after.length < itrunc(1.0 * fs) && lowered_frac < 0.6 ? null : lowered_frac >= 0.6;
      const partial = s <= 1;
      const s2 = Math.max(0, s - 1), k2 = Math.max(0, k - 1), top2 = Math.max(0, top - 1);
      out.push({ start: s2, key: k2, top: top2, end: Math.min(n - 1, top2 + itrunc(0.3 * fs)), amplitude: rise,
        lowered, lowered_frac, partial });
    }
    return out;
  }

  /** start / key (bottom; deadlift: lockout) / top / end of the lift, or null. */
  function find_lift(sig, lift) {
    const fs = sig.fs;
    let yf = fill_gaps(bar_signal(sig, lift), pyRound(0.5 * fs));
    if (lift === "bench") yf = median_filter(yf, 5);
    let best = null;
    for (const [a, b] of runs(yf.map(isF), itrunc(1.5 * fs))) {
      for (const c of candidates(slice(yf, a, b + 1), lift, fs)) {
        for (const key of ["start", "key", "top", "end"]) c[key] += a;
        const amp = c.amplitude, cap = PLAUSIBLE_AMPLITUDE[lift];
        const size = amp <= 1.6 * cap ? Math.min(amp, cap) / cap : 0.3 * cap / amp;
        c.complete = c.start > a && c.top < b;
        const dur = sig.t[lift === "deadlift" ? c.key : c.top] - sig.t[c.start];
        const durOk = dur >= MIN_DURATION[lift] || !!c.partial;
        c.posture_ok = posture_ok(sig, lift, c);
        c.score = size * (c.complete ? 1 : 0.5) * (durOk ? 1 : 0.3) * (c.posture_ok ? 1 : 0.3) * LOWERED(c.lowered === undefined ? true : c.lowered);
        if (best === null || c.score > best.score) best = c;
      }
    }
    return best;
  }

  // ------------------------------------------------------------------ features
  function win(n, i, half) { return [Math.max(0, i - half), Math.min(n, i + half + 1)]; }
  function at(a, [i0, i1]) { return slice(a, i0, i1); }
  function max_drawdown(y) { let best = 0, rm = Infinity; for (const v of y) { if (isNaN(v)) continue; rm = Math.min(rm, v); best = Math.max(best, v - rm); } return best; }
  function plateau(t, y, k, tol) {
    if (!isF(y[k])) return [NaNv, k, k];
    let ym = Array.from(y);
    if (y.length >= 5) {
      const yp = [ym[0], ym[0]].concat(ym, [ym[ym.length - 1], ym[ym.length - 1]]);
      ym = ym.map((_, i) => median(yp.slice(i, i + 5)));
    }
    const low = ym.map((v) => v >= ym[k] - tol);
    let a = k, b = k;
    while (a > 0 && low[a - 1]) a--;
    while (b < low.length - 1 && low[b + 1]) b++;
    return [t[b] - t[a], a, b];
  }
  function limb_len(sig, a, b) { const pa = sig.p(a), pb = sig.p(b); return pa.map((u, i) => Math.hypot(u[0] - pb[i][0], u[1] - pb[i][1]) / sig.unit[i]); }
  function confMean(sig, i0, i1, cols) { const v = []; for (let i = Math.max(0, i0); i < i1; i++) for (const c of cols) v.push(sig.conf[i][c]); return mean(v); }

  function compute(sig, lift, seg) {
    const t = sig.t, fs = sig.fs, s = seg.start, k = seg.key, e = seg.end, top = seg.top === undefined ? e : seg.top, n = t.length;
    const y = bar_signal(sig, lift), half = Math.max(1, pyRound(0.25 * fs)), bw = win(n, k, half);
    const zs = slice(sig.s, s, e + 1);
    const f = { lift, amplitude: seg.amplitude, duration: t[e] - t[s], torso_px: sig.L,
      zoom_change: fin(zs).length ? maxF(zs) / minF(zs) : NaNv,
      lift_shots: new Set(slice(sig.shot, s, e + 1).filter((v) => v !== -1)).size,
      kp_conf: confMean(sig, s, e + 1, [5, 6, 11, 12, 13, 14]) };
    const knee = sig.side_angle("hip", "knee", "ankle"), hip = sig.side_angle("shoulder", "hip", "knee");
    const elbowMin = sig.side_angle("shoulder", "elbow", "wrist", "min");
    const lock = e > top ? [top, e + 1] : [Math.max(k, e - itrunc(0.4 * fs)), e + 1];
    if (lift === "squat") {
      const dl = sig.dy(sig.p("l_hip"), sig.p("l_knee")), dr = sig.dy(sig.p("r_hip"), sig.p("r_knee"));
      const comb = dl.map((v, i) => { const ok = [v, dr[i]].filter(isF); return ok.length ? ok.reduce((a, b) => a + b, 0) / ok.length : NaNv; });
      const tl = limb_len(sig, "l_hip", "l_knee"), tr = limb_len(sig, "r_hip", "r_knee");
      const thigh = tl.map((v, i) => { const ok = [v, tr[i]].filter(isF); return ok.length ? ok.reduce((a, b) => a + b, 0) / ok.length : NaNv; });
      const standing = slice(thigh, Math.max(0, s - itrunc(fs)), s + 1).concat(at(thigh, lock));
      const ya = slice(y, k, top + 1), ta = slice(t, k, top + 1);
      Object.assign(f, {
        depth_margin: maxF(at(comb, bw)), depth_margin_l: maxF(at(dl, bw)), depth_margin_r: maxF(at(dr, bw)),
        knee_angle_bottom: minF(at(knee, bw)),
        thigh_ratio_bottom: minF(at(thigh, bw)) / median(standing),
        knee_angle_end: percentile(at(knee, lock), 80), hip_angle_end: percentile(at(hip, lock), 80),
        torso_tilt_bottom: median(at(torso_tilt(sig), bw)),
        descent_s: t[k] - t[s], ascent_s: t[top] - t[k], ascent_redip: max_drawdown(ya),
        min_ascent_speed: top - k > 2 ? minF(gradient(fill_gaps(ya, n), ta).map((v) => -v)) : NaNv,
        bottom_conf: confMean(sig, bw[0], bw[1], [11, 12, 13, 14]),
      });
    } else if (lift === "bench") {
      const viewTilt = median(at(torso_tilt(sig), bw)), side = isF(viewTilt) && viewTilt >= 45 && viewTilt <= 135;
      const el = sig.dy(sig.p("l_elbow"), sig.p("l_shoulder")), er = sig.dy(sig.p("r_elbow"), sig.p("r_shoulder"));
      const ml = maxF(at(el, bw)), mr = maxF(at(er, bw));
      const hipSh = sig.dy(sig.mid("l_hip", "r_hip"), sig.mid("l_shoulder", "r_shoulder"));
      const [pause_s, , pauseEnd] = plateau(t, y, k, 0.05);
      Object.assign(f, {
        view_tilt: viewTilt, side_view: side,
        elbow_margin: side ? maxF([ml, mr]) : NaNv, elbow_margin_l: side ? ml : NaNv, elbow_margin_r: side ? mr : NaNv,
        elbow_angle_bottom: median(at(sig.side_angle("shoulder", "elbow", "wrist"), bw)),
        pause_s, press_redip: max_drawdown(slice(y, Math.min(pauseEnd, top), top + 1)),
        elbow_angle_end: percentile(at(elbowMin, lock), 80),
        wrist_asym_end: median(at(sig.dy(sig.p("l_wrist"), sig.p("r_wrist")).map(Math.abs), lock)),
        hip_rise: side && isF(hipSh[k]) ? maxF(slice(hipSh, k, top + 1).map((v) => hipSh[k] - v)) : NaNv,
        descent_s: t[k] - t[s], press_s: t[top] - t[k],
        bottom_conf: confMean(sig, bw[0], bw[1], [5, 6, 7, 8]),
      });
    } else if (lift === "deadlift") {
      const hold = [k, Math.max(k + 1, Math.min(top + 1, k + itrunc(0.5 * fs) + 1))];
      const wr = sig.mid("l_wrist", "r_wrist").map((p) => p[1]), kn = sig.mid("l_knee", "r_knee").map((p) => p[1]);
      let hitch = 0;
      const ka = [];
      for (let i = s; i <= k; i++) if (wr[i] < kn[i] && isF(knee[i])) ka.push(knee[i]);
      if (ka.length) { let run = -Infinity; for (const v of ka) { run = Math.max(run, v); hitch = Math.max(hitch, run - v); } }
      const v = gradient(fill_gaps(y, n), t), seen = !seg.partial;
      Object.assign(f, {
        knee_angle_top: percentile(at(knee, hold), 80), hip_angle_top: percentile(at(hip, hold), 80),
        torso_tilt_top: median(at(torso_tilt(sig), hold)),
        pull_redip: seen ? max_drawdown(slice(y, s, k + 1)) : NaNv, hitch_deg: seen ? hitch : NaNv,
        top_hold_s: t[top] - t[k], lower_speed: top < n - 1 ? maxF(slice(v, top, n)) : NaNv,
        lowered_frac: seg.lowered_frac === undefined ? NaNv : seg.lowered_frac,
        pull_seen: seen ? 1 : 0, pull_s: seen ? t[k] - t[s] : NaNv,
        top_conf: confMean(sig, hold[0], hold[1], [5, 6, 11, 12, 13, 14]),
      });
    }
    return f;
  }

  /** (29, T) input of the networks: joints relative to the mid-hip, the lift signal, 3 angles, mask. */
  function sequence(sig, lift, seg, T = 64) {
    const s = seg.start, e = seg.end, idx = [s, e + 1];
    const hip = at(sig.mid("l_hip", "r_hip"), idx), u = at(sig.unit, idx), ch = [];
    for (const j of SEQ_JOINTS) {
      const p = at(sig.p(j), idx);
      ch.push(p.map((q, i) => (q[0] - hip[i][0]) / u[i]));
      ch.push(p.map((q, i) => (q[1] - hip[i][1]) / u[i]));
    }
    const bar = at(bar_signal(sig, lift), idx), bmin = minF(bar);
    ch.push(fin(bar).length ? bar.map((v) => v - bmin) : bar);
    ch.push(at(sig.side_angle("hip", "knee", "ankle"), idx).map((v) => v / 180));
    ch.push(at(sig.side_angle("shoulder", "hip", "knee"), idx).map((v) => v / 180));
    ch.push(at(sig.side_angle("shoulder", "elbow", "wrist"), idx).map((v) => v / 180));
    const m = ch[0].length;
    ch.push(ch[0].map((_, i) => (ch.every((c) => isF(c[i])) ? 1 : 0)));
    const src = linspace(0, 1, m), dst = linspace(0, 1, T);
    return ch.map((v) => {
      const xs = [], ys = [];
      v.forEach((val, i) => { if (isF(val)) { xs.push(src[i]); ys.push(val); } });
      return xs.length >= 2 ? interp(dst, xs, ys).map(Math.fround) : new Array(T).fill(0);
    });
  }

  // ------------------------------------------------------------------ judges
  const sigm = (z) => 1 / (1 + Math.exp(-Math.min(30, Math.max(-30, z))));

  /** Learned rule book: {p_no, no, card, top_card, broken} */
  function ruleBook(book, f) {
    const m = book.lifts[f.lift];
    if (!m) return { p_no: 0, no: false, card: "-", top_card: "-", broken: [] };
    const wv = m.rules.map((q) => {
      const x = f[q.feature];
      if (x === undefined || x === null || !isF(Number(x))) return 0;
      const sg = q.dir === "min" ? 1 : -1;
      return q.reliability * sigm(sg * (q.thr - Number(x)) / q.soft);
    });
    let prod = 1; for (const v of wv) prod *= 1 - v;
    const p = 1 - (1 - m.leak) * prod;
    let top = 0; for (let i = 1; i < wv.length; i++) if (wv[i] > wv[top]) top = i;
    const no = p >= 0.5;
    const q = m.rules[top];
    return { p_no: p, no, card: no && m.rules.length ? q.card : "-", top_card: m.rules.length ? q.card : "-",
      broken: m.rules.filter((_, i) => wv[i] >= 0.5).map((r) => r.name), top_rule: q ? q.name : null,
      top: q ? { name: q.name, feature: q.feature, dir: q.dir, thr: q.thr, value: Number(f[q.feature]), w: wv[top] } : null };
  }

  // dense helpers: weights {shape, data}
  function linear(x, W, b) {                      // x: [n_in], W: [out, in]
    const [o, i] = W.shape, y = new Float64Array(o);
    for (let r = 0; r < o; r++) { let s = b ? b.data[r] : 0; const off = r * i; for (let c = 0; c < i; c++) s += W.data[off + c] * x[c]; y[r] = s; }
    return y;
  }
  function layerNorm(x, g, b, eps = 1e-5) {
    let m = 0; for (const v of x) m += v; m /= x.length;
    let v2 = 0; for (const v of x) v2 += (v - m) * (v - m); v2 /= x.length;
    const d = Math.sqrt(v2 + eps), y = new Float64Array(x.length);
    for (let i = 0; i < x.length; i++) y[i] = (x[i] - m) / d * g.data[i] + b.data[i];
    return y;
  }
  function erf(x) {                               // |error| < 1.2e-7 (Numerical Recipes erfc)
    const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
      t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? 1 - r : r - 1;
  }
  const gelu = (v) => 0.5 * v * (1 + erf(v / Math.SQRT2));

  function attention(X, P, pre, heads) {          // X: L tokens x d (already normalised); PyTorch MHA without mask
    const L = X.length, d = X[0].length, dh = d / heads, sc = 1 / Math.sqrt(dh);
    const qkv = X.map((x) => linear(x, P[pre + "qkv.weight"], P[pre + "qkv.bias"]));
    const out = X.map(() => new Float64Array(d));
    for (let h = 0; h < heads; h++) {
      const qo = h * dh, ko = d + h * dh, vo = 2 * d + h * dh;
      for (let i = 0; i < L; i++) {
        const w = new Float64Array(L); let mx = -Infinity;
        for (let j = 0; j < L; j++) { let s = 0; for (let c = 0; c < dh; c++) s += qkv[i][qo + c] * qkv[j][ko + c]; w[j] = s * sc; if (w[j] > mx) mx = w[j]; }
        let z = 0; for (let j = 0; j < L; j++) { w[j] = Math.exp(w[j] - mx); z += w[j]; }
        for (let j = 0; j < L; j++) { const a = w[j] / z; for (let c = 0; c < dh; c++) out[i][qo + c] += a * qkv[j][vo + c]; }
      }
    }
    return out.map((o) => linear(o, P[pre + "out.weight"], P[pre + "out.bias"]));
  }

  /** One transformer network: P(no lift) and P(card) for X (C x T). */
  function transformerNet(meta, P, X, lift) {
    const T = X[0].length, C = X.length, nj = meta.n_joint_ch, d = P["token_emb"].shape[3], heads = meta.cfg.heads;
    const limbs = meta.limbs, S = limbs.length + 1;
    if (meta.cfg.hop_bias) throw new Error("hop bias not supported in this port");
    const lid = meta.lift_ids[lift];
    // tokens (T x S x d)
    let H = [];
    for (let t = 0; t < T; t++) {
      const J = []; for (let j = 0; j < nj / 2; j++) J.push([X[2 * j][t], X[2 * j + 1][t]]);
      const Jp = []; if (t > 0) for (let j = 0; j < nj / 2; j++) Jp.push([X[2 * j][t - 1], X[2 * j + 1][t - 1]]);
      const row = [];
      limbs.forEach(([a, b], li) => {
        const vx = J[b][0] - J[a][0], vy = J[b][1] - J[a][1], len = Math.hypot(vx, vy);
        const mx = (J[a][0] + J[b][0]) / 2, my = (J[a][1] + J[b][1]) / 2;
        let velx = 0, vely = 0;
        if (t > 0) { velx = (mx - (Jp[a][0] + Jp[b][0]) / 2) * T / 8; vely = (my - (Jp[a][1] + Jp[b][1]) / 2) * T / 8; }
        row.push(linear([vx, vy, len, mx, my, velx, vely], P["limb_in.weight"], P["limb_in.bias"]));
      });
      const fr = []; for (let c = nj; c < C; c++) fr.push(X[c][t]);
      row.push(linear(fr, P["frame_in.weight"], P["frame_in.bias"]));
      const te = P["token_emb"].data, ti = P["time_emb"].data, le = P["lift.weight"].data;
      for (let s = 0; s < S; s++) for (let c = 0; c < d; c++) row[s][c] += te[s * d + c] + ti[t * d + c] + le[lid * d + c];
      H.push(row);
    }
    const nb = Object.keys(P).filter((k) => /^blocks\.\d+\.norm_s\.weight$/.test(k)).length;
    for (let bi = 0; bi < nb; bi++) {
      const pre = "blocks." + bi + ".";
      for (let t = 0; t < T; t++) {              // limbs of one frame
        const nx = H[t].map((x) => layerNorm(x, P[pre + "norm_s.weight"], P[pre + "norm_s.bias"]));
        const a = attention(nx, P, pre + "attn_s.", heads);
        for (let s = 0; s < S; s++) for (let c = 0; c < d; c++) H[t][s][c] += a[s][c];
      }
      for (let s = 0; s < S; s++) {               // one limb over time
        const nx = H.map((row) => layerNorm(row[s], P[pre + "norm_t.weight"], P[pre + "norm_t.bias"]));
        const a = attention(nx, P, pre + "attn_t.", heads);
        for (let t = 0; t < T; t++) for (let c = 0; c < d; c++) H[t][s][c] += a[t][c];
      }
      for (let t = 0; t < T; t++) for (let s = 0; s < S; s++) {
        const z = layerNorm(H[t][s], P[pre + "norm_m.weight"], P[pre + "norm_m.bias"]);
        const h1 = linear(z, P[pre + "mlp.0.weight"], P[pre + "mlp.0.bias"]).map(gelu);
        const h2 = linear(h1, P[pre + "mlp.3.weight"], P[pre + "mlp.3.bias"]);
        for (let c = 0; c < d; c++) H[t][s][c] += h2[c];
      }
    }
    const flat = []; for (let t = 0; t < T; t++) for (let s = 0; s < S; s++) flat.push(layerNorm(H[t][s], P["norm.weight"], P["norm.bias"]));
    let g = new Float64Array(d);
    if (P["query"]) {
      const q = P["query"].data, sc = Math.sqrt(d), w = flat.map((x) => { let s = 0; for (let c = 0; c < d; c++) s += x[c] * q[c]; return s / sc; });
      const mx = Math.max(...w); let z = 0; const e = w.map((v) => { const ev = Math.exp(v - mx); z += ev; return ev; });
      flat.forEach((x, i) => { for (let c = 0; c < d; c++) g[c] += e[i] / z * x[c]; });
    } else { flat.forEach((x) => { for (let c = 0; c < d; c++) g[c] += x[c] / flat.length; }); }
    const h = linear(g, P["head.0.weight"], P["head.0.bias"]).map(gelu);
    const logit = linear(h, P["head.3.weight"], P["head.3.bias"])[0];
    let cards = null;
    if (P["card_head.weight"]) {
      const cl = linear(g, P["card_head.weight"], P["card_head.bias"]), mx = Math.max(...cl);
      let z = 0; const e = Array.from(cl, (v) => { const ev = Math.exp(v - mx); z += ev; return ev; });
      cards = e.map((v) => v / z);
    }
    return { p: sigm(logit), cards };
  }
  /** Phone judges (plj.app_export, phone settings): the arm channels (elbows, wrists, elbow angle) are zeroed for
      the lifts in drop, as in their training. */
  const ARM_CH = [4, 5, 6, 7, 8, 9, 10, 11, 27];
  function dropArms(X, lift, drop, ch) {
    if (!drop || !drop.includes(lift)) return X;
    const set = new Set(ch || ARM_CH);
    return X.map((r, i) => (set.has(i) ? r.map(() => 0) : r));
  }
  function transformer(model, X, lift) {
    X = dropArms(X, lift, model.cfg && model.cfg.drop_arms, null);
    const outs = model.nets.map((P) => transformerNet(model, P, X, lift));
    const p = outs.reduce((s, o) => s + o.p, 0) / outs.length;
    let cards = null;
    if (outs[0].cards) { cards = outs[0].cards.map((_, i) => outs.reduce((s, o) => s + o.cards[i], 0) / outs.length); }
    const names = Object.keys(model.card_ids).sort((a, b) => model.card_ids[a] - model.card_ids[b]);
    let card = "-";
    if (cards) { let b = 1; for (let i = 2; i < cards.length; i++) if (cards[i] > cards[b]) b = i; card = names[b]; }
    return { p_no: p, no: p >= 0.5, card, cards, per_net: outs.map((o) => o.p) };
  }

  function cnnNet(net, X) {                       // X: C x T
    let h = X.map((r) => Float64Array.from(r));
    for (const L of net.convs) {
      const [co, ci, ks] = L.w.shape, Tn = h[0].length, dil = L.dilation, pad = L.padding, out = [];
      for (let o = 0; o < co; o++) {
        const y = new Float64Array(Tn);
        for (let t = 0; t < Tn; t++) {
          let s = L.b.data[o];
          for (let c = 0; c < ci; c++) {
            const off = (o * ci + c) * ks, row = h[c];
            for (let k = 0; k < ks; k++) { const ti = t - pad + k * dil; if (ti >= 0 && ti < Tn) s += L.w.data[off + k] * row[ti]; }
          }
          y[t] = s > 0 ? s : 0;                  // BatchNorm folded in, then ReLU
        }
        out.push(y);
      }
      h = out;
    }
    const pooled = h.map((r) => Math.max(...r));
    const z = linear(pooled, net.fc_w, net.fc_b), mx = Math.max(z[0], z[1]);
    const e0 = Math.exp(z[0] - mx), e1 = Math.exp(z[1] - mx);
    return e1 / (e0 + e1);
  }
  function cnn(model, X, lift) {
    X = dropArms(X, lift, model.drop_arms, model.arm_channels);
    const nets = model.lifts[lift] || [];
    const ps = nets.map((n) => cnnNet(n, X));
    const p = ps.reduce((s, v) => s + v, 0) / Math.max(1, ps.length);
    return { p_no: p, no: p >= 0.5, per_net: ps };
  }

  /** The referee panel: three lights, majority decides; card from the transformer when it gave a red light. */
  function panel(rules, cnnR, tf) {
    const lights = [rules.no, cnnR.no, tf.no], red = lights.filter(Boolean).length, no = red >= 2;
    let card = null;
    if (no) {
      const cards = [];
      if (tf.no && ["red", "blue", "yellow"].includes(tf.card)) cards.push(tf.card);
      if (rules.no && ["red", "blue", "yellow"].includes(rules.card)) cards.push(rules.card);
      // most common card of the red lights; a tie goes to the transformer (train_eval.CARD_TRUST);
      // no card among the red lights: the card of the rule closest to breaking
      card = cards.length ? cards[0] : rules.top_card;
      if (!["red", "blue", "yellow"].includes(card)) card = null;
    }
    return { no, red, lights, card };
  }

  const api = { KP, LIFTS, pyRound, median, percentile, savgol, fill_gaps, smooth, median3, median_filter, find_peaks,
    make_signals, adapt_keypoints, unpack, classify_lift, bar_signal, find_lift, compute, sequence, torso_tilt, ruleBook, transformer, transformerNet,
    cnn, cnnNet, panel, erf, gelu };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.JudgeCore = api;
})(typeof window !== "undefined" ? window : globalThis);
