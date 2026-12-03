"""Stage 2: rice supply network (agent-based, daily step). Python twin of the dashboard's JavaScript engine.

ILLUSTRATIVE AND UNVALIDATED: no real node-to-node flow data exists. Read rankings, not percentages.
Extensions over the original: reroute switch, per-corridor blocks, buyer-share boost (route plans),
per-origin dispatch surge, farmer offtake and waiting-time metrics, optional real road distances."""
import math
import numpy as np

DEFAULTS = dict(T=150, K=0.67, DRAW=0.95, COVER=7, THRU=1.25, D0=10, SPEED=400, CIRC=1.3, REROUTE=True, SOURCING="fixed", RISK_AVERSION=1.0)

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

    def boosted(self, i, w):
        B = self.A.copy(); B[i] *= np.asarray(w); return B / B.sum(0, keepdims=True)

    def run(self, cuts=(), edges=(), boost=None, thru_o=None):
        """cuts: dicts i,start,dur,cut,kind('harvest'|'transport'|'storage'). 'storage' = warehouse failure: on day start the
        state loses cut x its stored paddy, and dispatch runs at (1-cut) for dur days. edges: dicts i,j,start,dur,cut.
        boost: dict i,w,start,dur. thru_o: dict i,mult,start,dur."""
        p, O, H, T = self.P, self.O, self.H, self.T
        cap = np.ones((O, T)); sup = np.ones((O, T)); spoil = [c for c in cuts if c["kind"] == "storage"]
        for c in cuts:
            (sup if c["kind"] == "harvest" else cap)[c["i"], c["start"]:min(T, c["start"] + c["dur"])] *= (1 - c["cut"])
        ec = np.ones((T, O, H))
        for e in edges:
            ec[e["start"]:min(T, e["start"] + e["dur"]), e["i"], e["j"]] *= (1 - e["cut"])
        AB = self.boosted(boost["i"], boost["w"]) if boost else None
        stock = np.zeros(O); inv = self.demand_day * p["COVER"]
        pipe = np.zeros((H, T + 80)); served = np.zeros((H, T))
        shipped = np.zeros(O); proc = np.zeros(O); dwell = np.zeros(O); lost = np.zeros(O); flow = np.zeros((O, H))
        for t in range(T):
            for c in spoil:
                if c["start"] == t: x = stock[c["i"]] * c["cut"]; lost[c["i"]] += x; stock[c["i"]] -= x
            stock += self.arrive[:, t] * sup[:, t]; proc += self.arrive[:, t] * sup[:, t]
            inflight = pipe[:, t:].sum(1)
            need = np.maximum(0, self.demand_day * p["COVER"] - inv - inflight) if t < 120 else np.zeros(H)
            mult = np.ones(O)
            if thru_o and thru_o["start"] <= t < thru_o["start"] + thru_o["dur"]: mult[thru_o["i"]] = thru_o["mult"]
            room = np.minimum(stock, p["THRU"] * mult * self.peak * cap[:, t])
            Au = AB if (boost and boost["start"] <= t < boost["start"] + boost["dur"]) else self.A
            req = Au * need[None, :] * ec[t]
            tot = req.sum(1)
            f = np.where(tot > 0, np.minimum(1, room / np.maximum(tot, 1e-9)), 0)
            ship = req * f[:, None]
            sh1 = ship.sum(1); room = room - sh1; need = need - ship.sum(0)
            room2 = np.minimum(room, stock - sh1) if p["REROUTE"] else np.zeros(O)
            w2 = ec[t] * room2[:, None] / np.maximum(self.dist, 1)
            w2 = w2 / np.maximum(w2.sum(0, keepdims=True), 1e-9)
            req2 = w2 * need[None, :]; tot2 = req2.sum(1)
            f2 = np.where(tot2 > 0, np.minimum(1, room2 / np.maximum(tot2, 1e-9)), 0)
            ship = ship + req2 * f2[:, None]; flow += ship
            s = ship.sum(1)
            for j in range(H):
                np.add.at(pipe[j], t + self.lag[:, j], ship[:, j])
            stock = stock - s; shipped += s; dwell += stock
            inv += pipe[:, t]
            dm = self.demand_day if (p["D0"] <= t < 120) else np.zeros(H)
            sv = np.minimum(inv, dm); served[:, t] = sv; inv -= sv
        D0 = p["D0"]
        dd = np.tile(self.demand_day[:, None], (1, 120 - D0)); ss = served[:, D0:120]
        fill_h = ss.sum(1) / dd.sum(1)
        fill = ss.sum(0) / dd.sum(0)
        rolls = np.array([fill[k - 6:k + 1].mean() for k in range(6, len(fill))]) if len(fill) >= 7 else fill
        roll = rolls.min(); below = np.where(rolls < 0.99)[0]
        rec = int(below[-1] - below[0] + 1) if len(below) else 0    # first to last day the 7-day fill is under 99%
        return dict(unmet_pct=100 * (dd.sum() - ss.sum()) / dd.sum(), min_hub_fill=float(fill_h.min()), min_roll7=float(min(1.0, roll)),
                    stockout_hub_days=int(((dd - ss) > 1e-6).sum()), hub_fill=fill_h,
                    offtake=np.where(proc > 0, shipped / np.maximum(proc, 1e-12), 1.0), dwell_days=np.where(proc > 0, dwell / np.maximum(proc, 1e-12), 0.0),
                    shipped_o=shipped, proc_o=proc, lost_o=lost, recovery_days=rec, flow_od=flow, haul_km=float((flow * self.dist).sum() / max(flow.sum(), 1e-9)), recovered=bool(not len(below) or below[-1] < len(rolls) - 1))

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
