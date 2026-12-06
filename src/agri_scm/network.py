"""Stage 2: rice supply network (agent-based, daily step). Python twin of the dashboard's JavaScript engine.

ILLUSTRATIVE AND UNVALIDATED: no real node-to-node flow data exists. Read rankings, not percentages.
Extensions over the original: reroute switch, per-corridor blocks, buyer-share boost (route plans),
per-origin dispatch surge, farmer offtake and waiting-time metrics, optional real road distances.

Mitigation behaviours (all off by default; each is one agent's response to a disruption it can see):
  ALT_ROUTE      distributor: when a state's roads or a corridor are cut, ALT_CAP of the lost capacity comes back over a
                 longer route (DETOUR x the distance, at least one extra day in transit).
  WH_TRANSFER    warehouse: TRANSFER_LEAD days before a warning of failure, TRANSFER_SHARE of the state's stock moves to the
                 3 nearest state warehouses that are not failing, split by their dispatch capacity (a small state could
                 not ship a large transfer on).
  HUB_REBALANCE  hub: each day, hubs compare cover (stock plus inbound, over target); hubs more than REB_GAP above the
                 average send stock down to the average to hubs more than REB_GAP below it (lateral transfer).
  FARMER_ALT     farmer: while their state's roads are cut, FARM_SHARE of the day's harvest goes to collection centres
                 in the 3 nearest states whose dispatch is working, split by their dispatch capacity.
REROUTE (already present) is alternative regional sourcing: hubs fill unmet orders from any state with spare stock.

Post-submission experiment, off by default (docs/adaptive_procurement_plan.md; not one of the five frozen responses):
  ADAPT          hub (procurement agency): every 7 days, compares paddy procured so far in the states it buys from with
                 the expected arrival path; with shortfall s (0 to 1), its cover target becomes
                 COVER + min(ADAPT_MAX, ADAPT_K x s x COVER) days. ADAPT_ML adds the ML expected loss to s."""
import math
import numpy as np

DEFAULTS = dict(T=150, K=0.67, DRAW=0.95, COVER=7, THRU=1.25, D0=10, SPEED=400, CIRC=1.3, REROUTE=True, SOURCING="fixed", RISK_AVERSION=1.0,
                ALT_ROUTE=False, DETOUR=1.5, ALT_CAP=0.5, WH_TRANSFER=False, TRANSFER_SHARE=0.5, TRANSFER_LEAD=3,
                HUB_REBALANCE=False, REB_GAP=0.1, FARMER_ALT=False, FARM_SHARE=0.3,
                ADAPT=False, ADAPT_K=2.0, ADAPT_MAX=4.0, ADAPT_ML=False)
MITIGATIONS = ("REROUTE", "ALT_ROUTE", "WH_TRANSFER", "HUB_REBALANCE", "FARMER_ALT")

def _hav(a, b, c, d):
    R = 6371.0; a, b, c, d = map(math.radians, (a, b, c, d))
    h = math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
    return 2 * R * math.asin(math.sqrt(h))

def _round_half_up(x):
    return np.floor(np.asarray(x) + 0.5)

class Network:
    def __init__(self, origins, hubs, **P):
        """origins: list of dicts state, lat, lon, est_lmt, p_disrupt, sev. hubs: list of dicts hub, lat, lon (optional w)."""
        self.P = {**DEFAULTS, **P}; p = self.P
        self.origins, self.hubs = origins, hubs
        O, H, T = len(origins), len(hubs), p["T"]; self.O, self.H, self.T = O, H, T
        hw = np.array([h.get("w", 1.0 / H) for h in hubs])
        self.dist_gc = np.array([[_hav(o["lat"], o["lon"], h["lat"], h["lon"]) * p["CIRC"] for h in hubs] for o in origins])
        dist = self.dist_gc.copy(); lag = np.maximum(1, _round_half_up(dist / p["SPEED"])).astype(int)
        if p.get("DIST") is not None:
            dist = np.array(p["DIST"], float)
            if p.get("LAG") is not None: lag = np.array(p["LAG"], int)
        self.dist, self.lag = dist, lag
        self.lag_alt = np.maximum(lag + 1, np.ceil(lag * p["DETOUR"])).astype(int)        # longer alternative route
        # state-to-state and hub-to-hub transit (great circle x CIRC), and each state's other states, nearest first
        doo = np.array([[_hav(a["lat"], a["lon"], b["lat"], b["lon"]) * p["CIRC"] for b in origins] for a in origins])
        dhh = np.array([[_hav(a["lat"], a["lon"], b["lat"], b["lon"]) * p["CIRC"] for b in hubs] for a in hubs])
        self.lag_oo = np.maximum(1, _round_half_up(doo / p["SPEED"])).astype(int); self.lag_hh = np.maximum(1, _round_half_up(dhh / p["SPEED"])).astype(int)
        self.near = [[int(k) for k in np.argsort(doo[i], kind="stable") if k != i] for i in range(O)]
        est = np.array([o["est_lmt"] for o in origins]); self.est = est
        self.est_t = est * 1e5 * p["K"]
        curve = np.zeros(T); k = np.arange(90)
        curve[:90] = np.minimum(k + 1, 20) * np.minimum(90 - k, 20); curve /= curve.sum()
        self.arrive = self.est_t[:, None] * curve[None, :]
        self.peak = self.arrive.max(1)
        self.demand_day = self.est_t.sum() * p["DRAW"] / (120 - p["D0"]) * hw
        self.risk = np.array([o.get("p_disrupt", 0.0) * o.get("sev", 0.0) for o in origins], float)   # ML: expected share of harvest lost
        A = est[:, None] / dist
        if p["SOURCING"] == "risk":
            # risk-aware buyers: each hub spreads its standing orders away from states the ML model expects to fall short.
            # weight x exp(-a * risk / mean risk); a = 0 gives the fixed-rule buyers back.
            A = A * np.exp(-p["RISK_AVERSION"] * self.risk / max(self.risk.mean(), 1e-12))[:, None]
        self.A = A / A.sum(0, keepdims=True)

    def exposure(self):
        """Each hub's ML-expected loss of supply: sum over states of (share of the hub's orders) x p_disrupt x severity."""
        return (self.A * self.risk[:, None]).sum(0)

    def risk_cover(self, extra_days_total):
        """Risk-aware hubs: share a fixed budget of extra cover-days in proportion to each hub's ML exposure."""
        e = self.exposure(); base = np.broadcast_to(np.asarray(self.P["COVER"], float), (self.H,))
        return base + (extra_days_total * e / e.sum() if e.sum() > 0 else extra_days_total / self.H)

    def _dest(self, i, ok):
        """Up to 3 nearest states passing ok(k), with shares proportional to their dispatch capacity (peak)."""
        ks = [k for k in self.near[i] if ok(k)][:3]; w = self.peak[ks]
        return [(k, float(w[n] / w.sum())) for n, k in enumerate(ks)] if ks and w.sum() > 0 else []

    def boosted(self, i, w):
        B = self.A.copy(); B[i] *= np.asarray(w); return B / B.sum(0, keepdims=True)

    def run(self, cuts=(), edges=(), boost=None, thru_o=None, dem=()):
        """cuts: dicts i,start,dur,cut,kind('harvest'|'transport'|'storage'). 'storage' = warehouse failure: on day start the
        state loses cut x its stored paddy, and dispatch runs at (1-cut) for dur days. edges: dicts i,j,start,dur,cut.
        boost: dict i,w,start,dur. thru_o: dict i,mult,start,dur. dem: dicts j,start,dur,mult (demand surge at hub j;
        hubs keep ordering for their usual demand, so a surge is met from stock, rerouting or transfers)."""
        p, O, H, T = self.P, self.O, self.H, self.T
        capT = np.ones((O, T)); capS = np.ones((O, T)); sup = np.ones((O, T)); spoil = [c for c in cuts if c["kind"] == "storage"]
        for c in cuts:
            {"harvest": sup, "transport": capT, "storage": capS}[c["kind"]][c["i"], c["start"]:min(T, c["start"] + c["dur"])] *= (1 - c["cut"])
        ec = np.ones((T, O, H))
        for e in edges:
            ec[e["start"]:min(T, e["start"] + e["dur"]), e["i"], e["j"]] *= (1 - e["cut"])
        D = np.tile(self.demand_day[:, None], (1, T))
        for d in dem:
            D[d["j"], d["start"]:min(T, d["start"] + d["dur"])] *= d["mult"]
        alt = bool(p["ALT_ROUTE"])
        capE = capT + p["ALT_CAP"] * (1 - capT) if alt else capT                      # effective capacity with alternative routes
        ecE = ec + p["ALT_CAP"] * (1 - ec) if alt else ec
        failing = {c["i"] for c in spoil}
        AB = self.boosted(boost["i"], boost["w"]) if boost else None
        cover0 = np.broadcast_to(np.asarray(p["COVER"], float), (H,)).copy(); target = self.demand_day * cover0
        if p["ADAPT"]:
            exp_cum = np.cumsum(self.arrive, 1)            # expected procurement to date, by state, with no shock
            ml_s = self.exposure() if p["ADAPT_ML"] else np.zeros(H)
        stock = np.zeros(O); inv = target.copy()
        pipe = np.zeros((H, T + 80)); opipe = np.zeros((O, T + 80)); served = np.zeros((H, T))
        shipped = np.zeros(O); proc = np.zeros(O); dwell = np.zeros(O); lost = np.zeros(O); flow = np.zeros((O, H)); tkm = 0.0
        moved = dict(alt_route_t=0.0, transferred_t=0.0, rebalanced_t=0.0, diverted_t=0.0); held = 0.0
        for t in range(T):
            if p["ADAPT"] and t > 0 and t % 7 == 0 and t < 120:     # adaptive hub: weekly look at procurement so far
                e = (self.A * exp_cum[:, t - 1][:, None]).sum(0); got_ = (self.A * proc[:, None]).sum(0)
                sh = np.where(e > 0, np.maximum(0, 1 - got_ / np.maximum(e, 1e-9)), 0) + ml_s
                target = self.demand_day * (cover0 + np.minimum(p["ADAPT_MAX"], p["ADAPT_K"] * sh * cover0))
            if p["WH_TRANSFER"]:     # warehouse agent: move stock out before a failure it has been warned of
                for c in spoil:
                    if max(0, c["start"] - p["TRANSFER_LEAD"]) == t:
                        ds = self._dest(c["i"], lambda k: k not in failing)
                        x = stock[c["i"]] * p["TRANSFER_SHARE"] if ds else 0.0; stock[c["i"]] -= x; moved["transferred_t"] += x
                        for k, w in ds: opipe[k, t + self.lag_oo[c["i"], k]] += x * w
            for c in spoil:
                if c["start"] == t: x = stock[c["i"]] * c["cut"]; lost[c["i"]] += x; stock[c["i"]] -= x
            got = self.arrive[:, t] * sup[:, t]
            if p["FARMER_ALT"]:      # farmer agent: sell to a working collection centre next door while home dispatch is cut
                for i in np.where(capT[:, t] < 1)[0]:
                    ds = self._dest(i, lambda k: capT[k, t] >= 1 and capS[k, t] >= 1)
                    x = got[i] * p["FARM_SHARE"] if ds else 0.0; got[i] -= x; moved["diverted_t"] += x
                    for k, w in ds: proc[k] += x * w; opipe[k, t + self.lag_oo[i, k]] += x * w
            proc += got; stock += got + opipe[:, t]      # diverted paddy counts as procured by the state that bought it
            inflight = pipe[:, t:].sum(1)
            need = np.maximum(0, target - inv - inflight) if t < 120 else np.zeros(H)
            mult = np.ones(O)
            if thru_o and thru_o["start"] <= t < thru_o["start"] + thru_o["dur"]: mult[thru_o["i"]] = thru_o["mult"]
            room = np.minimum(stock, p["THRU"] * mult * self.peak * capE[:, t] * capS[:, t])
            Au = AB if (boost and boost["start"] <= t < boost["start"] + boost["dur"]) else self.A
            req = Au * need[None, :] * ecE[t]
            tot = req.sum(1)
            f = np.where(tot > 0, np.minimum(1, room / np.maximum(tot, 1e-9)), 0)
            ship = req * f[:, None]
            sh1 = ship.sum(1); room = room - sh1; need = need - ship.sum(0)
            room2 = np.minimum(room, stock - sh1) if p["REROUTE"] else np.zeros(O)
            w2 = ecE[t] * room2[:, None] / np.maximum(self.dist, 1)
            w2 = w2 / np.maximum(w2.sum(0, keepdims=True), 1e-9)
            req2 = w2 * need[None, :]; tot2 = req2.sum(1)
            f2 = np.where(tot2 > 0, np.minimum(1, room2 / np.maximum(tot2, 1e-9)), 0)
            ship = ship + req2 * f2[:, None]; flow += ship
            s = ship.sum(1)
            onalt = (capT[:, t][:, None] < 1) | (ec[t] < 1) if alt else np.zeros((O, H), bool)
            L = np.where(onalt, self.lag_alt, self.lag)
            for j in range(H):
                np.add.at(pipe[j], t + L[:, j], ship[:, j])
            tkm += float((ship * self.dist * np.where(onalt, p["DETOUR"], 1.0)).sum()); moved["alt_route_t"] += float(ship[onalt].sum())
            stock = stock - s; shipped += s; dwell += stock
            inv += pipe[:, t]
            dm = D[:, t] if (p["D0"] <= t < 120) else np.zeros(H)
            sv = np.minimum(inv, dm); served[:, t] = sv; inv -= sv; held += float(inv.sum())
            if p["HUB_REBALANCE"] and t < 120:    # hub agents: lateral transfer from hubs with spare stock to hubs running short
                r = (inv + pipe[:, t + 1:].sum(1)) / target; m = r.mean()
                gap = np.where(r < m - p["REB_GAP"], (m - r) * target, 0)
                if gap.sum() > 0:
                    sur = np.where(r > m + p["REB_GAP"], np.minimum(inv, (r - m) * target), 0)
                    give = min(sur.sum(), gap.sum())
                    if give > 0:
                        for d in np.where(sur > 0)[0]:
                            gd = sur[d] * give / sur.sum(); inv[d] -= gd
                            for j in np.where(gap > 0)[0]:
                                pipe[j, t + self.lag_hh[d, j]] += gd * gap[j] / gap.sum()
                        moved["rebalanced_t"] += give
        D0 = p["D0"]
        dd = D[:, D0:120]; ss = served[:, D0:120]
        fill_h = ss.sum(1) / dd.sum(1)
        fill = ss.sum(0) / dd.sum(0)
        rolls = np.array([fill[k - 6:k + 1].mean() for k in range(6, len(fill))]) if len(fill) >= 7 else fill
        roll = rolls.min(); below = np.where(rolls < 0.99)[0]
        rec = int(below[-1] - below[0] + 1) if len(below) else 0    # first to last day the 7-day fill is under 99%
        return dict(unmet_pct=100 * (dd.sum() - ss.sum()) / dd.sum(), min_hub_fill=float(fill_h.min()), min_roll7=float(min(1.0, roll)),
                    stockout_hub_days=int(((dd - ss) > 1e-6).sum()), hub_fill=fill_h, unmet_t=float(dd.sum() - ss.sum()),
                    offtake=np.where(proc > 0, shipped / np.maximum(proc, 1e-12), 1.0), dwell_days=np.where(proc > 0, dwell / np.maximum(proc, 1e-12), 0.0),
                    shipped_o=shipped, proc_o=proc, lost_o=lost, recovery_days=rec, flow_od=flow, haul_km=tkm / max(flow.sum(), 1e-9),
                    recovered=bool(not len(below) or below[-1] < len(rolls) - 1), hub_tonne_days=held, **{k: round(v, 1) for k, v in moved.items()})

    def monte_carlo(self, n=4000, seed=2026):
        g = np.random.default_rng(seed); res = []
        p_d = np.array([o["p_disrupt"] for o in self.origins]); sev = np.array([o["sev"] for o in self.origins])
        for _ in range(n):
            hit = np.where(g.random(self.O) < p_d)[0]
            cuts = [dict(i=int(i), start=0, dur=90, cut=float(sev[i]), kind="harvest") for i in hit]
            r = self.run(cuts); r["n_disrupted"] = len(cuts); res.append(r)
        u = np.array([r["unmet_pct"] for r in res])
        return dict(n=n, mean_unmet_pct=float(u.mean()), p90_unmet_pct=float(np.quantile(u, .9)), p_over_1pct=float((u > 1).mean()),
                    mean_states_disrupted=float(np.mean([r["n_disrupted"] for r in res])))
