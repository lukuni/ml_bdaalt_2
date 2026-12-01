// Leaf-disease features + classifiers. Mirrors feat_py.py exactly (163 features: colour + texture).
// Works in the browser and in Node (module.exports).
// classify() rejects unknown leaves: top probability < model.ood.min_prob[algo] (GB 0.65, RF 0.35) OR centroid distance > model.ood.thr.
(function (root) {
  const NB = [[-1, -1], [-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1], [0, -1]];
  const LUT = new Int32Array(256);
  for (let code = 0; code < 256; code++) {
    let ones = 0, tr = 0;
    for (let k = 0; k < 8; k++) {
      const b = (code >> k) & 1, nb = (code >> ((k + 1) % 8)) & 1;
      ones += b; if (b !== nb) tr++;
    }
    LUT[code] = tr <= 2 ? ones : 9;
  }

  // rgba: 256*256*4 bytes. Returns Float64Array(163)
  function features(rgba) {
    const S = 128, N = S * S;
    const R = new Float64Array(N), G = new Float64Array(N), B = new Float64Array(N);
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const tl = ((2 * y) * 256 + 2 * x) * 4, bl = ((2 * y + 1) * 256 + 2 * x) * 4, trp = tl + 4, br = bl + 4, i = y * S + x;
      R[i] = (((rgba[tl] + rgba[bl]) + rgba[trp]) + rgba[br]) / 4.0;
      G[i] = (((rgba[tl + 1] + rgba[bl + 1]) + rgba[trp + 1]) + rgba[br + 1]) / 4.0;
      B[i] = (((rgba[tl + 2] + rgba[bl + 2]) + rgba[trp + 2]) + rgba[br + 2]) / 4.0;
    }
    // HSV
    const Hc = new Float64Array(N), Sc = new Float64Array(N), Vc = new Float64Array(N), gr = new Float64Array(N);
    for (let i = 0; i < N; i++) {
      const r = R[i], g = G[i], b = B[i];
      const mx = Math.max(Math.max(r, g), b), mn = Math.min(Math.min(r, g), b), dl = mx - mn;
      Vc[i] = mx / 255.0;
      Sc[i] = mx > 0 ? dl / mx : 0.0;
      let h;
      if (dl === 0) h = 0.0;
      else if (mx === r) { const t = (g - b) / dl; h = t < 0 ? t + 6.0 : t; }
      else if (mx === g) h = (b - r) / dl + 2.0;
      else h = (r - g) / dl + 4.0;
      Hc[i] = h / 6.0;
      gr[i] = (0.299 * r + 0.587 * g) + 0.114 * b;
    }
    const out = [];
    for (const c of [Hc, Sc, Vc]) {
      const cnt = new Float64Array(32);
      for (let i = 0; i < N; i++) cnt[Math.min(Math.floor(c[i] * 32), 31)]++;
      for (let k = 0; k < 32; k++) out.push(cnt[k] * 32.0 / N);
    }
    for (const c of [Hc, Sc, Vc]) {
      let s = 0; for (let i = 0; i < N; i++) s += c[i]; const mu = s / N;
      let s2 = 0, s3 = 0; for (let i = 0; i < N; i++) { const d = c[i] - mu; s2 += d * d; s3 += d * d * d; }
      const sd = Math.sqrt(s2 / N);
      out.push(mu, sd, (s3 / N) / (sd * sd * sd + 1e-8));
    }
    // LBP
    const lh = new Float64Array(10); let nl = 0;
    for (let y = 1; y < S - 1; y++) for (let x = 1; x < S - 1; x++) {
      const c = gr[y * S + x]; let code = 0;
      for (let k = 0; k < 8; k++) if (gr[(y + NB[k][0]) * S + x + NB[k][1]] >= c) code |= 1 << k;
      lh[LUT[code]]++; nl++;
    }
    for (let k = 0; k < 10; k++) out.push(lh[k] / nl);
    // GLCM
    const q = new Int32Array(N);
    for (let i = 0; i < N; i++) q[i] = Math.min(Math.floor(gr[i] / 8.0), 31);
    const props = { con: [], hom: [], ene: [], cor: [], dis: [], asm: [] };
    for (const d of [1, 3]) {
      for (const [dy, dx] of [[0, d], [-d, d], [-d, 0], [-d, -d]]) {
        const P = new Float64Array(1024);
        const y0 = Math.max(0, -dy), y1 = S - Math.max(0, dy), x0 = Math.max(0, -dx), x1 = S - Math.max(0, dx);
        for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
          const a = q[y * S + x], b = q[(y + dy) * S + x + dx];
          P[a * 32 + b] += 1; P[b * 32 + a] += 1;
        }
        let tot = 0; for (let k = 0; k < 1024; k++) tot += P[k];
        for (let k = 0; k < 1024; k++) P[k] /= tot;
        let asm = 0, mu = 0, con = 0, hom = 0, dis = 0;
        for (let i = 0; i < 32; i++) for (let j = 0; j < 32; j++) {
          const p = P[i * 32 + j]; asm += p * p; mu += i * p;
          con += p * (i - j) * (i - j); hom += p / (1.0 + (i - j) * (i - j)); dis += p * Math.abs(i - j);
        }
        let v = 0; for (let i = 0; i < 32; i++) for (let j = 0; j < 32; j++) v += (i - mu) * (i - mu) * P[i * 32 + j];
        const sd = Math.sqrt(v);
        let cor = 0;
        if (sd < 1e-12) cor = 1.0;
        else { for (let i = 0; i < 32; i++) for (let j = 0; j < 32; j++) cor += P[i * 32 + j] * (i - mu) * (j - mu); cor /= sd * sd; }
        props.con.push(con); props.hom.push(hom); props.ene.push(Math.sqrt(asm)); props.cor.push(cor); props.dis.push(dis); props.asm.push(asm);
      }
    }
    for (const k of ["con", "hom", "ene", "cor", "dis", "asm"]) out.push(...props[k]);
    return Float64Array.from(out);
  }

  function predictRF(rf, x) {
    const nc = rf.cls.length, p = new Float64Array(nc);
    const xf = Array.from(x, (v) => Math.fround(v));
    for (const t of rf.trees) {
      let n = 0;
      while (t.l[n] !== -1) n = xf[t.f[n]] <= t.t[n] ? t.l[n] : t.r[n];
      const v = t.v[n];
      if (typeof v === "number") p[v] += 1; else for (const [k, pr] of v) p[k] += pr;
    }
    for (let k = 0; k < nc; k++) p[k] /= rf.trees.length;
    return p;
  }
  // HistGradientBoosting (multiclass): raw score per class = baseline + sum of tree leaves, then softmax
  function predictGB(gb, x) {
    const nc = gb.base.length, s = Float64Array.from(gb.base);
    for (const it of gb.iters) for (let k = 0; k < nc; k++) {
      const t = it[k]; let n = 0;
      while (t.l[n] !== -1) n = x[t.f[n]] <= t.t[n] ? t.l[n] : t.r[n];
      s[k] += t.v[n];
    }
    let m = -Infinity; for (let k = 0; k < nc; k++) m = Math.max(m, s[k]);
    let tot = 0; for (let k = 0; k < nc; k++) { s[k] = Math.exp(s[k] - m); tot += s[k]; }
    for (let k = 0; k < nc; k++) s[k] /= tot;
    return s;
  }
  function predictLR(lr, x) {
    const nc = lr.b.length, z = x.map((v, i) => (v - lr.mean[i]) / lr.scale[i]);
    const s = new Float64Array(nc);
    for (let k = 0; k < nc; k++) { let a = lr.b[k]; for (let i = 0; i < z.length; i++) a += lr.W[k][i] * z[i]; s[k] = a; }
    const m = Math.max(...s); let tot = 0;
    for (let k = 0; k < nc; k++) { s[k] = Math.exp(s[k] - m); tot += s[k]; }
    for (let k = 0; k < nc; k++) s[k] /= tot;
    return s;
  }
  // unknown-leaf score: smallest mean squared standardised distance to a class centre (diagonal)
  function oodScore(o, x) {
    let best = Infinity;
    for (let c = 0; c < o.cm.length; c++) {
      let acc = 0;
      for (let i = 0; i < x.length; i++) { const z = (x[i] - o.mu[i]) / o.sd[i]; const t = (z - o.cm[c][i]) / o.cs[c][i]; acc += t * t; }
      best = Math.min(best, acc / x.length);
    }
    return best;
  }
  // ---- Out-of-distribution (unknown leaf) decision ----
  const UNKNOWN_LABEL = "Системд үл бүртгэгдсэн / Оношлох боломжгүй түүвэр";
  const MIN_PROB = 0.65;

  // Runs the chosen classifier and both OOD checks.
  //   model: parsed model.json   x: features(rgba)   algo: "gb" (gradient boosting) | "rf" (random forest) | "lr"
  //   opts.minProb overrides 0.65, opts.distThr overrides model.ood.thr
  // Returns { probs, index, maxProb, label, unknown, reasons, dist, distThr, minProb }
  //   index/label = winning class, or -1 / UNKNOWN_LABEL when the leaf is rejected
  //   reasons: [] | ["low_confidence"] | ["far_from_classes"] | both
  function classify(model, x, algo, opts) {
    opts = opts || {};
    const probs = algo === "gb" ? predictGB(model.gb, x) : algo === "lr" ? predictLR(model.lr, x) : predictRF(model.rf, x);
    let best = 0;
    for (let k = 1; k < probs.length; k++) if (probs[k] > probs[best]) best = k;
    const maxProb = probs[best];
    // per-model cutoff from model.ood.min_prob (RF votes spread over 300 trees, so its probabilities run lower than GB's)
    const perModel = model.ood && model.ood.min_prob ? model.ood.min_prob[algo] : undefined;
    const minProb = opts.minProb != null ? opts.minProb : perModel != null ? perModel : MIN_PROB;
    const hasOod = !!(model.ood && model.ood.cm);
    const distThr = opts.distThr != null ? opts.distThr : (hasOod ? model.ood.thr : Infinity);
    const dist = hasOod ? oodScore(model.ood, x) : 0;
    const reasons = [];
    if (maxProb < minProb) reasons.push("low_confidence");
    if (dist > distThr) reasons.push("far_from_classes");
    const unknown = reasons.length > 0;
    return {
      probs, maxProb, dist, distThr, minProb, reasons, unknown,
      bestIndex: best,
      index: unknown ? -1 : best,
      label: unknown ? UNKNOWN_LABEL : model.classes[best],
    };
  }

  const api = { features, predictGB, predictRF, predictLR, oodScore, classify, UNKNOWN_LABEL, MIN_PROB };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.LeafML = api;
})(typeof window !== "undefined" ? window : globalThis);
