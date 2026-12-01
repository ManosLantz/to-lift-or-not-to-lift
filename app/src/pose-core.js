/* Lift or no lift - finding the lifter's joints in a video: MoveNet MultiPose Lightning (everyone, which
   one is the lifter: plj/lifter.py) and MoveNet Thunder (the lifter's precise joints). Browser and Node.
   PoseCore.create(tf, {thunder, multi}) -> helpers and analyse(). */
(function (root) {
  "use strict";
  const POSE = 256;

  function create(tf, models, FPS = 15) {
    // ------------------------------------------------------------------ MoveNet with the standard crop-around-the-person
    function initCrop(H, W) {
      if (W > H) { const h = W / H, y0 = (H / 2 - W / 2) / H; return { yMin: y0, xMin: 0, yMax: y0 + h, xMax: 1 }; }
      const w = H / W, x0 = (W / 2 - H / 2) / W; return { yMin: 0, xMin: x0, yMax: 1, xMax: x0 + w };
    }
    function nextCrop(kp, H, W) {          // kp: 17 x [x, y, score] in pixels; null when the torso was not seen
      const vis = (i) => kp[i][2] > 0.2;
      if (!((vis(11) || vis(12)) && (vis(5) || vis(6)))) return null;
      const cy = (kp[11][1] + kp[12][1]) / 2, cx = (kp[11][0] + kp[12][0]) / 2;
      let ty = 0, tx = 0, by = 0, bx = 0;
      for (const i of [5, 6, 11, 12]) { ty = Math.max(ty, Math.abs(cy - kp[i][1])); tx = Math.max(tx, Math.abs(cx - kp[i][0])); }
      for (let i = 0; i < 17; i++) if (vis(i)) { by = Math.max(by, Math.abs(cy - kp[i][1])); bx = Math.max(bx, Math.abs(cx - kp[i][0])); }
      let half = Math.max(tx * 1.9, ty * 1.9, by * 1.2, bx * 1.2);
      half = Math.min(half, Math.max(cx, W - cx, cy, H - cy));
      if (half > Math.max(W, H) / 2) return null;
      return { yMin: (cy - half) / H, xMin: (cx - half) / W, yMax: (cy + half) / H, xMax: (cx + half) / W };
    }
    // the single-person model: MoveNet Thunder (256 x 256 input) or Lightning (192 x 192, ~3x faster)
    const single = models.single || models.thunder;
    const inSize = (m) => (m && m.inputs && m.inputs[0] && m.inputs[0].shape && m.inputs[0].shape[1] > 0 ? m.inputs[0].shape[1] : POSE);
    function cropInput(frame, crop, size = POSE) {   // frame: H x W x 3 tensor
      return tf.tidy(() => tf.image.cropAndResize(frame.toFloat().expandDims(0), [[crop.yMin, crop.xMin, crop.yMax, crop.xMax]], [0],
        [size, size], "bilinear", 0).toInt());
    }
    /** One person's 17 joints [x, y, score] (pixels): the single-person MoveNet on a square crop. */
    async function poseFrame(frame, crop) {
      const [H, W] = frame.shape, input = cropInput(frame, crop, inSize(single));
      const out = single.execute(input);
      const d = await out.data();
      input.dispose(); out.dispose();
      const kp = [];
      for (let i = 0; i < 17; i++) {
        const y = (crop.yMin + d[3 * i] * (crop.yMax - crop.yMin)) * H, x = (crop.xMin + d[3 * i + 1] * (crop.xMax - crop.xMin)) * W;
        kp.push([x, y, d[3 * i + 2]]);
      }
      return kp;
    }
    /** Everyone in the frame: [{box: [x0, y0, x1, y1], kp: 17 x [x, y, score], score}] (MoveNet MultiPose). */
    async function peopleFrame(frame) {
      const [H, W] = frame.shape, crop = initCrop(H, W), input = cropInput(frame, crop, inSize(models.multi));
      const out = models.multi.execute(input);
      const d = await out.data();
      input.dispose(); out.dispose();
      const cw = crop.xMax - crop.xMin, ch = crop.yMax - crop.yMin, X = (v) => (crop.xMin + v * cw) * W, Y = (v) => (crop.yMin + v * ch) * H;
      const people = [];
      for (let p = 0; p < 6; p++) {
        const o = p * 56;
        if (d[o + 55] < 0.2) continue;
        const kp = [];
        for (let k = 0; k < 17; k++) kp.push([X(d[o + 3 * k + 1]), Y(d[o + 3 * k]), d[o + 3 * k + 2]]);
        people.push({ box: [X(d[o + 52]), Y(d[o + 51]), X(d[o + 54]), Y(d[o + 53])], kp, score: d[o + 55] });
      }
      return people;
    }

    // ------------------------------------------------------------------ which person is the lifter (plj/lifter.py)
    function iou(a, b) {
      const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
      const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h;
      return u > 0 ? w * h / u : 0;
    }
    /** How far apart two detections' joints are, in units of the person's height (Infinity: too few joints). */
    function poseDist(a, b) {
      const h = Math.max(1, (a.box[3] - a.box[1] + b.box[3] - b.box[1]) / 2);
      let s = 0, k = 0;
      for (let j = 5; j < 17; j++) if (a.kp[j][2] >= 0.3 && b.kp[j][2] >= 0.3) { s += Math.hypot(a.kp[j][0] - b.kp[j][0], a.kp[j][1] - b.kp[j][1]); k++; }
      return k >= 4 ? s / k / h : Infinity;
    }
    /** Where a track's person should be at frame i: linear from its last two detections (people move
        smoothly between looks 0.2 s apart; the lifter moves the most). */
    function predict(tk, i) {
      const m = tk.members, b = m[m.length - 1], a = m.length > 1 ? m[m.length - 2] : null;
      if (!a || b.i === a.i || i - b.i > 2 * (b.i - a.i)) return b;
      const w = (i - b.i) / (b.i - a.i);
      return { box: b.box.map((v, c) => v + (v - a.box[c]) * w),
        kp: b.kp.map((p, j) => (p[2] >= 0.3 && a.kp[j][2] >= 0.3 ? [p[0] + (p[0] - a.kp[j][0]) * w, p[1] + (p[1] - a.kp[j][1]) * w, p[2]] : p)) };
    }
    /** frames: [{i (frame index), people}] -> tracks [{members: [{i, box, kp}]}]. A detection continues the
        track whose (predicted) person overlaps it (boxes) and stands like it (joints); people crowding the
        lifter overlap in boxes but not in joints. Fragments of one person are then joined. */
    function track(frames) {
      const tracks = [];
      for (const fr of frames) {
        const pairs = [];
        fr.people.forEach((p, pi) => tracks.forEach((tk, ti) => {
          const last = tk.members[tk.members.length - 1], gap = fr.i - last.i;
          if (gap > 3 * FPS) return;
          const pr = predict(tk, fr.i), ov = Math.max(iou(p.box, last.box), iou(p.box, pr.box));
          const pd = Math.min(poseDist(p, last), poseDist(p, pr)), limit = 0.12 + 0.04 * gap / 3;
          if (ov >= 0.2 && (pd < limit || (!Number.isFinite(pd) && ov >= 0.5))) pairs.push([(Number.isFinite(pd) ? pd : limit) - 0.1 * ov, pi, ti]);
        }));
        pairs.sort((a, b) => a[0] - b[0]);
        const usedP = new Set(), usedT = new Set();
        for (const [, pi, ti] of pairs) {
          if (usedP.has(pi) || usedT.has(ti)) continue;
          usedP.add(pi); usedT.add(ti);
          tracks[ti].members.push(Object.assign({ i: fr.i }, fr.people[pi]));
        }
        fr.people.forEach((p, pi) => { if (!usedP.has(pi)) tracks.push({ members: [Object.assign({ i: fr.i }, p)] }); });
      }
      return join(tracks);
    }
    /** Join a track that ends with one that starts soon after in the same place and pose (plj.lifter stitching). */
    function join(tracks) {
      let ts = tracks.slice();
      for (let changed = true; changed;) {
        changed = false;
        let best = null;
        for (const A of ts) for (const B of ts) {
          if (A === B) continue;
          const a = A.members[A.members.length - 1], b = B.members[0], gap = b.i - a.i;
          if (gap <= 0 || gap > 2.5 * FPS) continue;
          const pr = predict(A, b.i), ov = Math.max(iou(a.box, b.box), iou(pr.box, b.box)), pd = Math.min(poseDist(a, b), poseDist(pr, b));
          if (ov < 0.3 || pd > 0.3) continue;
          const cost = gap / FPS + (Number.isFinite(pd) ? pd : 0.3) - ov;
          if (!best || cost < best[0]) best = [cost, A, B];
        }
        if (best) { best[1].members = best[1].members.concat(best[2].members); ts = ts.filter((t) => t !== best[2]); changed = true; }
      }
      return ts;
    }
    const nanmed = (a) => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); return s.length ? s[Math.floor((s.length - 1) / 2)] : NaN; };
    const pct = (a, q) => { const s = a.filter(Number.isFinite).sort((x, y) => x - y); if (!s.length) return NaN; const p = (s.length - 1) * q, i = Math.floor(p); return s[i] + (s[Math.min(i + 1, s.length - 1)] - s[i]) * (p - i); };
    /** plj.lifter.score_tracks: present, central, big, moving vertically, and the one lying down is favoured
        (bench). Unlike plj.lifter there is no squat cue (hands at the shoulders): MultiPose places the
        lifter's hands poorly next to the plates, and the cue picked spotters on test clips. */
    function scoreTrack(tk, nFrames, W, H, lift) {
      const m = tk.members, P = (k, j) => (k[j][2] >= 0.3 ? k[j] : [NaN, NaN]);
      const mean2 = (a, b) => [0, 1].map((c) => { const v = [a[c], b[c]].filter(Number.isFinite); return v.length ? v.reduce((s, x) => s + x, 0) / v.length : NaN; });
      const cx = m.map((q) => (q.box[0] + q.box[2]) / 2 / W), bh = m.map((q) => (q.box[3] - q.box[1]) / H);
      const presence = Math.min(1, m.length / Math.max(1, nFrames));
      const centrality = 1 - Math.min(1, 2 * Math.abs(nanmed(cx) - 0.5));
      const size = nanmed(bh);
      const sh = m.map((q) => mean2(P(q.kp, 5), P(q.kp, 6))), hp = m.map((q) => mean2(P(q.kp, 11), P(q.kp, 12)));
      const shY = sh.map((p) => p[1] / H);
      const motion = shY.filter(Number.isFinite).length > 3 ? (pct(shY, 0.95) - pct(shY, 0.05)) / Math.max(size, 1e-3) : 0;
      const lying = (() => { const v = sh.map((s, i) => { const dx = hp[i][0] - s[0], dy = hp[i][1] - s[1]; return Number.isFinite(dx + dy) ? Math.atan2(Math.abs(dx), dy) * 180 / Math.PI : NaN; }).filter(Number.isFinite); return v.length ? v.filter((x) => x > 70).length / v.length : 0; })();
      const cue = lift === "bench" ? 0.2 + lying : lift === "deadlift" ? 1 : 1 + 2 * lying;
      const score = presence * (0.3 + centrality) * (0.3 + Math.min(motion, 1)) * Math.sqrt(Math.max(size, 1e-3)) * cue;
      if (tk.debug) Object.assign(tk.debug, { presence, centrality, size, motion, cue, lying, score });
      return score;
    }
    /** Tracks ranked by how much they look like the lifter: [{tk, score, box (a typical box), i (its frame)}]. */
    function rank(frames, W, H, lift) {
      const tracks = track(frames);
      return tracks.map((tk) => {
        const q = tk.members[Math.floor(tk.members.length / 2)];
        return { tk, score: scoreTrack(tk, frames.length, W, H, lift), box: q.box, i: q.i };
      }).sort((a, b) => b.score - a.score);
    }
    /** The ranked track whose box holds the tapped spot ({x, y, i}) around that moment (nearest centre), else null. */
    function tapped(ranked, at) {
      let best = null, bd = Infinity;
      for (const r of ranked) for (const q of r.tk.members) {
        if (Math.abs(q.i - at.i) > FPS) continue;
        if (!(at.x >= q.box[0] && at.x <= q.box[2] && at.y >= q.box[1] && at.y <= q.box[3])) continue;
        const d = Math.hypot(at.x - (q.box[0] + q.box[2]) / 2, at.y - (q.box[1] + q.box[3]) / 2) + 5 * Math.abs(q.i - at.i);
        if (d < bd) { bd = d; best = r; }
      }
      return best;
    }
    /** Per frame (n): the track's person as {box, kp} (interpolated between the frames looked at). */
    function expand(tk, n) {
      const mem = tk.members, out = new Array(n).fill(null);
      const mix = (a, b, w) => ({ box: a.box.map((v, c) => v + (b.box[c] - v) * w),
        kp: a.kp.map((p, j) => [p[0] + (b.kp[j][0] - p[0]) * w, p[1] + (b.kp[j][1] - p[1]) * w, Math.min(p[2], b.kp[j][2])]) });
      for (let k = 0; k < mem.length; k++) {
        const a = mem[k], b = mem[k + 1] || a;
        for (let i = a.i; i <= (k + 1 < mem.length ? b.i : a.i) && i < n; i++) out[i] = mix(a, b, b.i > a.i ? (i - a.i) / (b.i - a.i) : 0);
      }
      for (let i = Math.min(n, mem[0].i) - 1; i >= 0; i--) out[i] = out[i + 1];          // hold before the first / after the last
      for (let i = mem[mem.length - 1].i + 1; i < n; i++) out[i] = out[i - 1];
      return out;
    }
    /** Is the choice close? (the runner-up scores at least `ratio` of the best) */
    const ambiguous = (ranked, ratio = 0.6) => ranked.length > 1 && ranked[1].score >= ratio * ranked[0].score;
    /** Live: two different people in view now look like the lifter (not two pieces of one person's track). */
    function ambiguousNow(ranked, k, every, ratio = 0.6) {
      const last = (r) => r.tk.members[r.tk.members.length - 1];
      const now = ranked.filter((r) => k - last(r).i <= 2 * every);
      return now.length > 1 && now[1].score >= ratio * now[0].score && iou(last(now[0]).box, last(now[1]).box) < 0.4;
    }
    /** Did Thunder read the same person as MultiPose? (mid-hip and mid-shoulder within 0.4 torso lengths) */
    function samePerson(kp, ref) {
      const ok = (k, j) => k[j][2] >= 0.3;
      if (!(ok(ref, 5) && ok(ref, 6) && ok(ref, 11) && ok(ref, 12))) return true;           // nothing to compare with
      if (!(ok(kp, 5) && ok(kp, 6) && ok(kp, 11) && ok(kp, 12))) return false;
      const m = (k, a, b) => [(k[a][0] + k[b][0]) / 2, (k[a][1] + k[b][1]) / 2];
      const rs = m(ref, 5, 6), rh = m(ref, 11, 12), ks = m(kp, 5, 6), kh = m(kp, 11, 12), torso = Math.hypot(rs[0] - rh[0], rs[1] - rh[1]);
      return Math.hypot(ks[0] - rs[0], ks[1] - rs[1]) < 0.4 * torso && Math.hypot(kh[0] - rh[0], kh[1] - rh[1]) < 0.4 * torso;
    }
    function boxCrop(box, H, W) {
      const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
      let half = 0.6 * Math.max(box[2] - box[0], box[3] - box[1]);
      half = Math.max(half, 0.1 * Math.max(W, H));
      return { yMin: (cy - half) / H, xMin: (cx - half) / W, yMax: (cy + half) / H, xMax: (cx + half) / W };
    }


  /** Two passes over n frames (readFrame(i) -> H x W x 3 tensor, disposed here). lift: squat / bench /
      deadlift / auto (only steers who the lifter is); at = {x, y, i}: the person tapped; people: frames of
      an earlier first pass of the same video. onProgress(stage "people" | "joints", i, n, {people | kp, frame}).
      -> {t, kps (T x 17 x [x, y]), conf (T x 17), boxes, swaps, people} */
  async function analyse({ n, W, H, readFrame, lift = "auto", at = null, people = null, onProgress = null, step = 3, peopleOnly = false,
    askLifter = null, keepRaw = false }) {
    if (!people) {
      people = [];
      for (let i = 0; i < n; i += step) {
        const frame = await readFrame(i);
        const ps = await peopleFrame(frame);
        people.push({ i, people: ps });
        if (onProgress) await onProgress("people", i, n, { people: ps, frame });
        frame.dispose();
      }
    }
    if (peopleOnly) return { people };
    const ranked = rank(people, W, H, lift);
    let pick = ranked.length ? ranked[0] : null, asked = false, start = initCrop(H, W);
    if (at) {                                  // the person tapped; nobody found there: follow whoever Thunder finds at the spot
      pick = tapped(ranked, at);
      if (!pick) { const half = 0.3 * Math.max(W, H); start = { yMin: (at.y - half) / H, xMin: (at.x - half) / W, yMax: (at.y + half) / H, xMax: (at.x + half) / W }; }
    }
    else if (askLifter && ambiguous(ranked)) {                // two people look like the lifter: ask
      // one frame where most of the candidates were seen, and each one's box there
      const top = ranked.slice(0, 4), seen = new Map();
      for (const r of top) for (const q of r.tk.members) seen.set(q.i, (seen.get(q.i) || 0) + 1);
      let f = top[0].i, most = 0;
      for (const [i, c] of seen) if (c > most || (c === most && Math.abs(i - top[0].i) < Math.abs(f - top[0].i))) { f = i; most = c; }
      const boxes = top.map((r) => r.tk.members.reduce((b, q) => (Math.abs(q.i - f) < Math.abs(b.i - f) ? q : b)).box);
      const k = await askLifter({ i: f, boxes });
      if (Number.isInteger(k) && top[k]) pick = top[k];
      asked = true;
    }
    const lifter = pick ? expand(pick.tk, n) : null;
    const t = [], kps = [], conf = [], raw = keepRaw ? [] : null;
    let prev = null, swaps = 0;                      // prev: the crop around the lifter's joints in the previous frame
    for (let i = 0; i < n; i++) {
      const frame = await readFrame(i);
      const L = lifter ? lifter[i] : null;
      const aim = L ? (nextCrop(L.kp, H, W) || boxCrop(L.box, H, W)) : null;
      let kp = await poseFrame(frame, prev || aim || start);
      // drifted to someone else? aim at the lifter again. Thunder's joints are kept either way: swapping in
      // MultiPose's coarser joints made the signals jumpier and was wrong as often as right on test clips
      if (L && !samePerson(kp, L.kp) && prev && aim) { kp = await poseFrame(frame, aim); swaps++; }
      if (raw) raw.push(kp.map((p) => p.slice()));
      prev = nextCrop(kp, H, W);
      t.push(i / FPS); kps.push(kp.map((p) => [p[0], p[1]])); conf.push(kp.map((p) => p[2]));
      if (onProgress) await onProgress("joints", i, n, { kp, frame });
      frame.dispose();
    }
    return { t, kps, conf, boxes: lifter ? lifter.map((q) => q && q.box) : null, swaps, people, asked, candidates: ranked.length,
      raw, lifterKp: keepRaw && lifter ? lifter.map((q) => q && q.kp) : null };
  }

  /** Live camera: one frame at a time. Every `every`-th frame MultiPose looks at everyone; the lifter is the
      top-ranked track over the last `window` looks (or the person tapped); Thunder reads the lifter's joints
      on a crop that follows them. step(frame, t) -> {kp, lifterBox, people, unsure}. */
  function liveTracker({ W, H, lift = "auto", every = 4, window = 45 }) {
    let k = 0, prev = null, looks = [], chosen = null, tapAt = null, lastRank = [], userChose = false;
    async function step(frame) {
      let people = null;
      if (k % every === 0) {
        people = await peopleFrame(frame);
        looks.push({ i: k, people });
        while (looks.length > window) looks.shift();
        lastRank = rank(looks, W, H, lift);
        if (tapAt) { const r = tapped(lastRank, tapAt); if (r) chosen = r.tk.members[r.tk.members.length - 1]; tapAt = null; }
        else if (chosen) {             // keep following the chosen person: the track whose latest look continues it
          let best = null, bd = Infinity;
          for (const r of lastRank) {
            const q = r.tk.members[r.tk.members.length - 1];
            if (k - q.i > 3 * every) continue;
            const d = 1 - iou(q.box, chosen.box) + (Number.isFinite(poseDist(q, chosen)) ? poseDist(q, chosen) : 0.3);
            if (d < bd) { bd = d; best = q; }
          }
          chosen = best && bd < 1.2 ? best : (lastRank[0] ? lastRank[0].tk.members[lastRank[0].tk.members.length - 1] : null);
        } else if (lastRank[0]) chosen = lastRank[0].tk.members[lastRank[0].tk.members.length - 1];
      }
      const aim = chosen ? (nextCrop(chosen.kp, H, W) || boxCrop(chosen.box, H, W)) : null;
      let kp = await poseFrame(frame, prev || aim || initCrop(H, W));
      if (chosen && k - chosen.i <= every && !samePerson(kp, chosen.kp) && prev && aim) kp = await poseFrame(frame, aim);
      prev = nextCrop(kp, H, W);
      k++;
      return { kp, lifterBox: chosen ? chosen.box : null, people, unsure: !userChose && ambiguousNow(lastRank, k - 1, every) };
    }
    return { step, tap: (x, y) => { tapAt = { x, y, i: k - (k % every) }; prev = null; userChose = true; },
      reset: () => { k = 0; prev = null; looks = []; chosen = null; userChose = false; } };
  }

  return { initCrop, nextCrop, boxCrop, poseFrame, peopleFrame, iou, poseDist, predict, track, join, scoreTrack, rank, tapped, expand,
    ambiguous, samePerson, analyse, liveTracker };
  }

  const api = { create, POSE };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.PoseCore = api;
})(typeof window !== "undefined" ? window : globalThis);
