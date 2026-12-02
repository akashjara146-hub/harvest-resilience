function AgriSim(origins, hubs, P) {
  P = Object.assign({ T: 150, K: 0.67, DRAW: 0.95, COVER: 7, THRU: 1.25, D0: 10, SPEED: 400, CIRC: 1.3, REROUTE: true }, P || {});
  const T = P.T, O = origins.length, H = hubs.length;
  const hav = (a, b, c, d) => {
    const R = 6371, r = Math.PI / 180; a *= r; b *= r; c *= r; d *= r;
    const h = Math.sin((c - a) / 2) ** 2 + Math.cos(a) * Math.cos(c) * Math.sin((d - b) / 2) ** 2;
    return 2 * R * Math.asin(Math.sqrt(h));
  };
  const hw = hubs.map(h => h.w != null ? h.w : 1 / H);
  let dist = origins.map(o => hubs.map(h => hav(o.lat, o.lon, h.lat, h.lon) * P.CIRC));
  let lag = dist.map(r => r.map(d => Math.max(1, Math.round(d / P.SPEED))));
  if (P.DIST) { dist = P.DIST; lag = P.LAG || lag; }
  const estT = origins.map(o => o.est_lmt * 1e5 * P.K);
  const totalEst = estT.reduce((a, b) => a + b, 0);
  const curve = new Array(T).fill(0);
  for (let i = 0; i < 90; i++) curve[i] = Math.min(i + 1, 20) * Math.min(90 - i, 20);
  const cs = curve.reduce((a, b) => a + b, 0); for (let i = 0; i < T; i++) curve[i] /= cs;
  const arrive = estT.map(e => curve.map(c => e * c));
  const peak = arrive.map(r => Math.max(...r));
  const demandDay = hw.map(w => totalEst * P.DRAW / (120 - P.D0) * w);
  // A[o][h]: hub h sources from origin o in proportion to volume / distance
  const A = origins.map((o, i) => hubs.map((_, j) => o.est_lmt / dist[i][j]));
  for (let j = 0; j < H; j++) { let s = 0; for (let i = 0; i < O; i++) s += A[i][j]; for (let i = 0; i < O; i++) A[i][j] /= s; }
  function boosted(i, w) { const B = A.map(r => r.slice()); for (let j = 0; j < H; j++) { B[i][j] *= w[j]; let s = 0; for (let k = 0; k < O; k++) s += B[k][j]; for (let k = 0; k < O; k++) B[k][j] /= s; } return B; }

  function run(cuts, X) {
    X = X || {}; const edges = X.edges || [], bo = X.boost || null, thr = X.thruO || null; const AB = bo ? boosted(bo.i, bo.w) : null;
    const ec = (i, j, t) => { let f = 1; for (const e of edges) if (e.i === i && e.j === j && t >= e.start && t < e.start + e.dur) f *= (1 - e.cut); return f; };
    const cap = origins.map(() => new Array(T).fill(1)), sup = origins.map(() => new Array(T).fill(1));
    const spoil = cuts.filter(c => c.kind === 'storage'), lostO = new Array(O).fill(0);   // storage = warehouse failure
    for (const c of cuts) { const arr = c.kind === 'harvest' ? sup[c.i] : cap[c.i];
      for (let t = c.start; t < Math.min(T, c.start + c.dur); t++) arr[t] *= (1 - c.cut); }
    const stock = new Array(O).fill(0), inv = demandDay.map(d => d * P.COVER);
    const pipe = hubs.map(() => new Array(T + 80).fill(0));
    const served = hubs.map(() => new Array(T).fill(0)); const dwellO = new Array(O).fill(0), shippedO = new Array(O).fill(0), procO = new Array(O).fill(0);
    const flowOD = origins.map(() => new Array(H).fill(0));   // tonnes shipped on each state -> hub corridor over the season (display only)
    for (let t = 0; t < T; t++) {
      for (const c of spoil) if (c.start === t) { const x = stock[c.i] * c.cut; lostO[c.i] += x; stock[c.i] -= x; }
      for (let i = 0; i < O; i++) { stock[i] += arrive[i][t] * sup[i][t]; procO[i] += arrive[i][t] * sup[i][t]; }
      let need = hubs.map((_, j) => { if (t >= 120) return 0; let inf = 0; for (let k = t; k < T + 80; k++) inf += pipe[j][k];
        return Math.max(0, demandDay[j] * P.COVER - inv[j] - inf); });
      let room = origins.map((_, i) => Math.min(stock[i], P.THRU * ((thr && thr.i === i && t >= thr.start && t < thr.start + thr.dur) ? thr.mult : 1) * peak[i] * cap[i][t]));
      const ship = origins.map(() => new Array(H).fill(0));
      const Au = (bo && t >= bo.start && t < bo.start + bo.dur) ? AB : A;
      for (let i = 0; i < O; i++) { let tot = 0; for (let j = 0; j < H; j++) tot += Au[i][j] * need[j] * ec(i, j, t);
        const f = tot > 0 ? Math.min(1, room[i] / Math.max(tot, 1e-9)) : 0;
        for (let j = 0; j < H; j++) ship[i][j] = Au[i][j] * need[j] * ec(i, j, t) * f; }
      const sh1 = ship.map(r => r.reduce((a, b) => a + b, 0));
      room = room.map((r, i) => r - sh1[i]);
      for (let j = 0; j < H; j++) { let s = 0; for (let i = 0; i < O; i++) s += ship[i][j]; need[j] -= s; }
      const room2 = room.map((r, i) => P.REROUTE ? Math.min(r, stock[i] - sh1[i]) : 0);
      const w2 = origins.map((_, i) => hubs.map((_, j) => ec(i, j, t) * room2[i] / Math.max(dist[i][j], 1)));
      for (let j = 0; j < H; j++) { let s = 0; for (let i = 0; i < O; i++) s += w2[i][j]; s = Math.max(s, 1e-9); for (let i = 0; i < O; i++) w2[i][j] /= s; }
      for (let i = 0; i < O; i++) { let tot2 = 0; for (let j = 0; j < H; j++) tot2 += w2[i][j] * need[j];
        const f2 = tot2 > 0 ? Math.min(1, room2[i] / Math.max(tot2, 1e-9)) : 0;
        for (let j = 0; j < H; j++) ship[i][j] += w2[i][j] * need[j] * f2; }
      for (let i = 0; i < O; i++) { let s = 0; for (let j = 0; j < H; j++) { s += ship[i][j]; flowOD[i][j] += ship[i][j]; pipe[j][t + lag[i][j]] += ship[i][j]; } stock[i] -= s; shippedO[i] += s; }
      for (let i = 0; i < O; i++) dwellO[i] += stock[i];
      for (let j = 0; j < H; j++) { inv[j] += pipe[j][t]; const dm = (t >= P.D0 && t < 120) ? demandDay[j] : 0;
        const sv = Math.min(inv[j], dm); served[j][t] = sv; inv[j] -= sv; }
    }
    let dTot = 0, sTot = 0, minFill = 1, stockoutDays = 0; const dayD = [], dayS = [];
    for (let t = P.D0; t < 120; t++) { let d = 0, s = 0; for (let j = 0; j < H; j++) { d += demandDay[j]; s += served[j][t]; if (demandDay[j] - served[j][t] > 1e-6) stockoutDays++; } dayD.push(d); dayS.push(s); dTot += d; sTot += s; }
    const hubFill = [];
    for (let j = 0; j < H; j++) { let s = 0; for (let t = P.D0; t < 120; t++) s += served[j][t]; const f = s / (demandDay[j] * (120 - P.D0)); hubFill.push(f); minFill = Math.min(minFill, f); }
    let minRoll = 1; const fill = dayS.map((s, k) => s / dayD[k]);
    let first = -1, last = -1, nRoll = 0;
    for (let k = 6; k < fill.length; k++) { let m = 0; for (let q = 6; q >= 0; q--) m += fill[k - q]; m /= 7; minRoll = Math.min(minRoll, m);
      if (m < 0.99) { if (first < 0) first = nRoll; last = nRoll; } nRoll++; }
    const recovery_days = first < 0 ? 0 : last - first + 1, recovered = first < 0 || last < nRoll - 1;
    const offtake = shippedO.map((x, i) => procO[i] > 0 ? x / procO[i] : 1);
    return { dwell_days: dwellO.map((d, i) => procO[i] > 0 ? d / procO[i] : 0), offtake, shipped_o: shippedO, proc_o: procO, unmet_pct: 100 * (dTot - sTot) / dTot, min_hub_fill: minFill, min_roll7: minRoll, stockout_hub_days: stockoutDays,
             fill_series: fill, hub_fill: hubFill, days: dayD.length, flow_od: flowOD, lost_o: lostO, recovery_days, recovered };
  }
  function rng(seed) { return function () { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function monteCarlo(n, seed) {
    const g = rng(seed || 2026), res = [];
    for (let r = 0; r < n; r++) { const cuts = []; origins.forEach((o, i) => { if (g() < o.p_disrupt) cuts.push({ i, start: 0, dur: 90, cut: o.sev, kind: 'harvest' }); });
      const m = run(cuts); m.n_disrupted = cuts.length; res.push(m); }
    const u = res.map(x => x.unmet_pct).sort((a, b) => a - b);
    return { mean_unmet_pct: u.reduce((a, b) => a + b, 0) / n, p90: u[Math.floor(0.9 * (n - 1))], p_over_1pct: u.filter(x => x > 1).length / n,
             mean_states: res.reduce((a, x) => a + x.n_disrupted, 0) / n, samples: u };
  }
  return { run, monteCarlo, rng, dist, lag, A, params: P, origins, hubs };
}

