"""EV33 reproducibility code: Experiments A to E.

Re-implements the experiments described in the EV33 manuscript from the
text of the manuscript and the original Julia feeder data. Python 3.9+,
numpy, scipy (HiGHS LP). Run:  python ev33_repro.py --out results
"""
import argparse, json, time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog, root
from scipy.sparse import coo_matrix

# ------------------------------------------------------------------ feeder
FEEDER = {"buses": [[0.0, 0.0], [100.0, 60.0], [90.0, 40.0], [120.0, 80.0], [60.0, 30.0], [60.0, 20.0], [200.0, 100.0], [200.0, 100.0], [60.0, 20.0], [60.0, 20.0], [45.0, 30.0], [60.0, 35.0], [60.0, 35.0], [120.0, 80.0], [60.0, 10.0], [60.0, 20.0], [60.0, 20.0], [90.0, 40.0], [90.0, 40.0], [90.0, 40.0], [90.0, 40.0], [90.0, 40.0], [90.0, 50.0], [420.0, 200.0], [420.0, 200.0], [60.0, 25.0], [60.0, 25.0], [60.0, 20.0], [120.0, 70.0], [200.0, 60.0], [150.0, 70.0], [210.0, 100.0], [60.0, 40.0]],
          "branches": [[1, 2, 0.0922, 0.047], [2, 3, 0.493, 0.2511], [3, 4, 0.366, 0.1864], [4, 5, 0.3811, 0.1941], [5, 6, 0.819, 0.707], [6, 7, 0.1872, 0.6188], [7, 8, 0.7114, 0.2351], [8, 9, 1.03, 0.74], [9, 10, 1.044, 0.74], [10, 11, 0.1966, 0.065], [11, 12, 0.3744, 1.1238], [12, 13, 1.468, 1.155], [13, 14, 0.5416, 0.7129], [14, 15, 0.591, 0.526], [15, 16, 0.7463, 0.545], [16, 17, 1.289, 1.721], [17, 18, 0.732, 0.574], [2, 19, 0.164, 0.1565], [19, 20, 1.5042, 1.3554], [20, 21, 0.4095, 0.4784], [21, 22, 0.7089, 0.9373], [3, 23, 0.4512, 0.3083], [23, 24, 0.898, 0.7091], [24, 25, 0.896, 0.7011], [6, 26, 0.203, 0.1034], [26, 27, 0.2842, 0.1447], [27, 28, 1.059, 0.9337], [28, 29, 0.8042, 0.7006], [29, 30, 0.5075, 0.2585], [30, 31, 0.9744, 0.963], [31, 32, 0.3105, 0.3619], [32, 33, 0.341, 0.5302]]}
EV_BUSES = [7, 14, 18, 24, 30, 33]            # 1-based
SBASE, VBASE = 10e6, 12.66e3
ZBASE = VBASE**2 / SBASE
IBASE_A = SBASE / (np.sqrt(3) * VBASE)        # branch current base (A)
DT, ETA, PMAX = 5/60, 0.92, 11.0
EV_Q_RATIO = 0.15
I_RATING_A, S_RATING_MVA = 250.0, 4.5
VMIN, VMAX = 0.95, 1.05
TAP_STEP, TAP_LO, TAP_HI, TAP_RAISE, TAP_LOWER = 0.00625, 1.00, 1.05, 0.975, 0.985


class Feeder:
    def __init__(self, variant="EV33"):
        b = np.array(FEEDER["buses"], float)
        br = [list(x) for x in FEEDER["branches"]]
        if variant == "case33bw":           # MATPOWER 6.0 case33bw values
            b[29, 1] = 600.0                 # bus 30 reactive load (kvar)
            br[10][3] = 0.1238               # branch 11-12 reactance (ohm)
        self.variant = variant
        self.p0, self.q0 = b[:, 0], b[:, 1]
        n = 33
        self.parent = np.zeros(n, int)
        z = np.zeros(n, complex)
        for a, c, r, x in br:
            self.parent[c-1] = a-1
            z[c-1] = complex(r, x) / ZBASE
        self.z = z[1:]
        # A[b, k] = 1 if bus k+1 is at or below branch b (branch b feeds bus b+1)
        A = np.zeros((32, 32))
        for k in range(1, 33):
            j = k
            while j != 0:
                A[j-1, k-1] = 1
                j = self.parent[j]
        self.A = A
        self.D = A.T @ np.diag(self.z) @ A
        self.R = self.z.real
        self.evidx = np.array(EV_BUSES) - 1

    def bfs(self, p_kw, q_kvar, v0=1.0, tol=1e-10, maxit=200):
        """Backward/forward sweep. Returns dict with V (33), branch I (pu), loss, S_source."""
        S = (p_kw[1:] + 1j*q_kvar[1:]) * 1e3 / SBASE
        V = np.full(32, v0, complex)
        for it in range(maxit):
            Iinj = np.conj(S / V)
            Vn = v0 - self.D @ Iinj
            if np.max(np.abs(Vn - V)) < tol:
                V = Vn
                break
            if np.min(np.abs(Vn)) < 0.25:
                raise RuntimeError("voltage collapse")
            V = Vn
        else:
            raise RuntimeError("BFS nonconvergence")
        Iinj = np.conj(S / V)
        Ib = self.A @ Iinj
        loss = float(np.sum(np.abs(Ib)**2 * self.R) * SBASE / 1e3)
        Ssrc = v0 * np.conj(Iinj.sum()) * SBASE / 1e3          # kVA
        bal = float(Ssrc.real - p_kw.sum() - loss)
        return dict(V=np.concatenate([[v0], V]), Ib=Ib, loss=loss,
                    Ssrc_kva=float(abs(Ssrc)), balance=bal, iters=it+1)

    def state(self, m, ev_kw, v0, ev_q_ratio=EV_Q_RATIO):
        p = self.p0*m + ev_kw
        q = self.q0*m + ev_q_ratio*ev_kw
        return self.bfs(p, q, v0)

    @staticmethod
    def limits(st, thermal):
        vm = np.abs(st["V"])
        lowv = vm.min() < VMIN - 1e-9
        th = False
        if thermal:
            th = (np.abs(st["Ib"]).max()*IBASE_A > I_RATING_A + 1e-9) or (st["Ssrc_kva"]/1e3 > S_RATING_MVA + 1e-9)
        return lowv, th

    # independent nodal-admittance AC solution (current-balance residual, scipy root)
    def nodal(self, p_kw, q_kvar, v0):
        n = 33
        Y = np.zeros((n, n), complex)
        for k in range(1, n):
            y = 1/self.z[k-1]; a = self.parent[k]
            Y[a, a] += y; Y[k, k] += y; Y[a, k] -= y; Y[k, a] -= y
        S = (p_kw + 1j*q_kvar)*1e3/SBASE
        def F(x):
            V = np.concatenate([[v0], x[:32] + 1j*x[32:]])
            mis = V[1:]*np.conj(Y[1:] @ V) + S[1:]
            return np.concatenate([mis.real, mis.imag])
        sol = root(F, np.concatenate([np.full(32, v0), np.zeros(32)]), method="hybr", tol=1e-14)
        V = np.concatenate([[v0], sol.x[:32] + 1j*sol.x[32:]])
        r = float(np.max(np.abs(F(sol.x))))
        return V, bool(r < 1e-9), r


# ------------------------------------------------------------------ profiles
def profile(seed):
    """Native-load multiplier m_h and aggregate EV profile e_t (Eqs. 6 and 7)."""
    rng = np.random.default_rng(seed); base = []; ev = []
    for t in range(288):
        h = (t+1)*5/60
        b = .65 - .25*np.cos(2*np.pi*(h-4)/24) + .08*np.sin(4*np.pi*h/24) + .015*rng.normal()
        e = .85*np.exp(-.5*((h-19.5)/1.8)**2) if 17 <= h <= 23 else .04*rng.random()
        e += .02*rng.normal()
        base.append(max(.1, b)); ev.append(max(0, e))
    return np.array(base), np.array(ev)


def sessions(seed):
    rng = np.random.default_rng([seed, 1])
    n = 160
    bus = rng.integers(0, 6, n)
    arr = rng.integers(156, 241, n)
    dur = rng.integers(38, 99, n)
    dep = np.minimum(arr + dur, 288)                # exclusive end index
    E = rng.uniform(15, 29, n)
    assert np.all((dep-arr)*PMAX*ETA*DT >= E)
    return dict(bus=bus, arr=arr, dep=dep, E=E)


# ------------------------------------------------------------------ Experiment A
def exp_A(variant):
    fd = Feeder(variant)
    base, ev = profile(100)
    rows = []
    for t in range(288):
        m, e = base[t], ev[t]
        req = np.zeros(33); req[fd.evidx] = 750*e
        vmin = lambda x: float(np.abs(fd.state(m, x, 1.0)["V"]).min())
        vfull, vzero = vmin(req), vmin(np.zeros(33))
        feas = vzero >= VMIN
        out = {}
        for pol in ["uncontrolled", "stepwise", "uniform", "sensitivity"]:
            act = req.copy()
            if pol == "stepwise":
                for _ in range(15):
                    if vmin(act) >= VMIN: break
                    act *= .95
            elif pol in ("uniform", "sensitivity") and vfull < VMIN:
                if not feas:
                    act *= 0                      # zero-EV fallback for both
                elif pol == "uniform":
                    lo, hi = 0., 1.
                    for _ in range(24):
                        mid = (lo+hi)/2
                        if vmin(req*mid) >= VMIN: lo = mid
                        else: hi = mid
                    act = req*lo
                else:
                    for _ in range(100):
                        now = vmin(act)
                        if now >= VMIN or act.sum() < 1e-7: break
                        best = None
                        for i in fd.evidx[act[fd.evidx] > 1e-6]:
                            d = min(25., act[i]); tr = act.copy(); tr[i] -= d
                            sc = (vmin(tr)-now)/d
                            if best is None or sc > best[0]: best = (sc, i, d)
                        if best is None: break
                        act[best[1]] -= best[2]
            st = fd.state(m, act, 1.0)
            out[pol] = dict(vmin=float(np.abs(st["V"]).min()), loss=st["loss"],
                            req=req.sum(), ev=act.sum(), bal=st["balance"])
        rows.append(dict(t=t, feasible=bool(feas), vzero=vzero, **{f"{k}_{q}": v[q] for k, v in out.items() for q in v}))
    return rows


def replay_A(variant):
    """Nodal replay of the zero-EV and uncontrolled aggregate cases (2 x 288 snapshots)."""
    fd = Feeder(variant); base, ev = profile(100)
    dv, res, ok, n = 0., 0., True, 0
    for t in range(288):
        for e in (0.0, ev[t]):
            x = np.zeros(33); x[fd.evidx] = 750*e
            p = fd.p0*base[t] + x; q = fd.q0*base[t] + EV_Q_RATIO*x
            st = fd.bfs(p, q, 1.0); V, s, r = fd.nodal(p, q, 1.0)
            dv = max(dv, float(np.max(np.abs(V - st["V"])))); res = max(res, r); ok &= s; n += 1
    return dict(snapshots=n, max_complex_dv=dv, max_residual=res, all_ok=bool(ok))


# ------------------------------------------------------------------ caps and tap
def source_path(fd, base, mode, thermal):
    """Source voltage per interval and native-load violation flags (policy independent)."""
    v0s, lowv, th = np.zeros(288), np.zeros(288, bool), np.zeros(288, bool)
    tap, moves = 1.0, 0
    z = np.zeros(33)
    for t in range(288):
        if mode == "tap":
            est = float(np.abs(fd.state(base[t], z, tap)["V"]).min())
            new = tap
            if est < TAP_RAISE: new = min(TAP_HI, tap + TAP_STEP)
            elif est > TAP_LOWER: new = max(TAP_LO, tap - TAP_STEP)
            moves += int(abs(new - tap) > 1e-12); tap = new
            v0 = tap
        else:
            v0 = float(mode)
        v0s[t] = v0
        lv, tt = Feeder.limits(fd.state(base[t], z, v0), thermal)
        lowv[t], th[t] = lv, tt
    return v0s, lowv, th, moves


def caps(fd, base, v0s, blocked, S, dep_real, thermal):
    """Bus caps C[b,t] (kW) by bisection on a common fraction of connected charger capacity."""
    C = np.zeros((6, 288))
    for t in range(288):
        if blocked[t]: continue
        conn = (S["arr"] <= t) & (t < dep_real)
        nb = np.bincount(S["bus"][conn], minlength=6)
        if nb.sum() == 0: continue
        full = nb*PMAX
        def ok(a):
            x = np.zeros(33); x[fd.evidx] = a*full
            st = fd.state(base[t], x, v0s[t])
            lv, th = Feeder.limits(st, thermal)
            return (np.abs(st["V"]).min() >= VMIN + 1e-6) and not th
        if ok(1.0): a = 1.0
        else:
            lo, hi = 0., 1.
            for _ in range(30):
                mid = (lo+hi)/2
                if ok(mid): lo = mid
                else: hi = mid
            a = lo
        C[:, t] = a*full
    return C


# ------------------------------------------------------------------ dispatch
def online(S, C, dep_real, dep_decl, rule):
    n = len(S["E"]); rem = S["E"].copy(); P = np.zeros((n, 288))
    for t in range(288):
        conn = np.where((S["arr"] <= t) & (t < dep_real) & (rem > 1e-9))[0]
        for b in range(6):
            js = conn[S["bus"][conn] == b]
            if len(js) == 0: continue
            pmax = np.minimum(PMAX, rem[js]/(ETA*DT))
            cap = C[b, t]
            if rule == "immediate":
                tot = pmax.sum()
                p = pmax if tot <= cap else pmax*cap/tot
            else:
                if rule == "edf":
                    key = np.lexsort((js, dep_decl[js]))
                else:
                    lax = dep_decl[js] - t - rem[js]/(ETA*PMAX*DT)
                    key = np.lexsort((js, dep_decl[js], lax))
                p = np.zeros(len(js)); left = cap
                for k in key:
                    p[k] = min(pmax[k], left); left -= p[k]
                    if left <= 1e-12: break
            P[js, t] = p
            rem[js] -= p*ETA*DT
    return P


def lp(S, C, dep_real):
    n = len(S["E"]); idx = []
    for j in range(n):
        for t in range(S["arr"][j], dep_real[j]): idx.append((j, t))
    idx = np.array(idx); nv = len(idx)
    c = -np.full(nv, ETA*DT)
    rows = np.concatenate([idx[:, 0], n + S["bus"][idx[:, 0]]*288 + idx[:, 1]])
    cols = np.concatenate([np.arange(nv), np.arange(nv)])
    vals = np.concatenate([np.full(nv, ETA*DT), np.ones(nv)])
    Aub = coo_matrix((vals, (rows, cols)), shape=(n + 6*288, nv)).tocsr()
    bub = np.concatenate([S["E"], C.reshape(-1)])
    res = linprog(c, A_ub=Aub, b_ub=bub, bounds=(0, PMAX), method="highs")
    assert res.status == 0, res.message
    P = np.zeros((n, 288)); P[idx[:, 0], idx[:, 1]] = res.x
    return P


def evaluate(fd, base, v0s, S, P, blocked, thermal):
    served = P.sum(1)*ETA*DT
    full = int(np.sum(served >= S["E"] - 1e-3))
    worst = 1.0; viol = 0; bus_p = np.zeros((6, 288))
    for b in range(6): bus_p[b] = P[S["bus"] == b].sum(0)
    for t in range(288):
        if blocked[t]: continue
        x = np.zeros(33); x[fd.evidx] = bus_p[:, t]
        st = fd.state(base[t], x, v0s[t])
        lv, th = Feeder.limits(st, thermal)
        vm = np.abs(st["V"]).min(); worst = min(worst, vm)
        viol += int(vm < VMIN - 1e-6 or th)
    return dict(served=float(served.sum()), fully=full, eligible_violations=viol,
                eligible_vmin=float(worst), grid_kwh=float(P.sum()*DT)), bus_p


def replay(fd, base, v0s, bus_p):
    """Nodal-admittance replay of a dispatch over 288 intervals; returns max |dVmin|, max residual."""
    dv, res, ok = 0., 0., True
    for t in range(288):
        x = np.zeros(33); x[fd.evidx] = bus_p[:, t]
        p = fd.p0*base[t] + x; q = fd.q0*base[t] + EV_Q_RATIO*x
        st = fd.bfs(p, q, v0s[t])
        V, s, r = fd.nodal(p, q, v0s[t])
        ok &= s; res = max(res, r)
        dv = max(dv, abs(np.abs(V).min() - np.abs(st["V"]).min()))
    return dv, res, ok


# ------------------------------------------------------------------ fleet runner
def fleet_day(variant, seed, mode, thermal, policies, shift_min=0, do_replay=False, buffer_check=False):
    fd = Feeder(variant)
    base, _ = profile(seed)
    S = sessions(seed)
    dep_decl = S["dep"].copy(); dep_real = dep_decl.copy()
    if shift_min:
        sel = np.random.default_rng([seed, 2]).permutation(160)[:64]
        dep_real[sel] = np.maximum(S["arr"][sel] + 1, dep_decl[sel] - shift_min//5)
    v0s, lowv, th, moves = source_path(fd, base, mode, thermal)
    blocked = lowv | th
    C = caps(fd, base, v0s, blocked, S, dep_real, thermal)
    out = dict(variant=variant, seed=seed, mode=str(mode), thermal=thermal, shift=shift_min,
               lowv=int(lowv.sum()), thermal_int=int(th.sum()), thermal_only=int((th & ~lowv).sum()), tap_moves=moves,
               request=float(S["E"].sum()))
    rep = {}
    for pol in policies:
        P = lp(S, C, dep_real) if pol == "lp" else online(S, C, dep_real, dep_decl, pol)
        r, bus_p = evaluate(fd, base, v0s, S, P, blocked, thermal)
        for k, v in r.items(): out[f"{pol}_{k}"] = v
        if do_replay:
            dv, res, ok = replay(fd, base, v0s, bus_p); rep[pol] = (dv, res, ok)
        if buffer_check and pol == "llf":
            P2 = online(S, C, dep_real, dep_decl - 6, "llf")
            out["llf_buffer30_identical"] = bool(np.allclose(P, P2, atol=1e-9))
    out["replay"] = {k: list(v) for k, v in rep.items()}
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="ABCDE")
    ap.add_argument("--days", type=int, default=5, help="number of synthetic days (seeds 100, 101, ...)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    seeds = range(100, 100 + a.days); t0 = time.time()
    if "A" in a.only:
        for v in ["EV33", "case33bw"]:
            (out/f"A_{v}.json").write_text(json.dumps(exp_A(v)))
            (out/f"A_{v}_replay.json").write_text(json.dumps(replay_A(v)))
            print("A", v, round(time.time()-t0, 1), flush=True)
    jobs = []
    if "B" in a.only:
        jobs += [("B", v, s, m, False, ["immediate", "lp"], 0) for v in ["EV33", "case33bw"] for m in ["1.00", "1.03"] for s in seeds]
    if "C" in a.only:
        jobs += [("C", v, s, m, True, ["immediate", "lp"], 0) for v in ["EV33", "case33bw"] for m in ["1.00", "1.03", "tap"] for s in seeds]
    if "D" in a.only:
        jobs += [("D", v, s, m, True, ["immediate", "edf", "llf", "lp"], 0) for v in ["EV33", "case33bw"] for m in ["1.03", "tap"] for s in seeds]
    if "E" in a.only:
        jobs += [("E", "case33bw", s, "tap", True, ["immediate", "edf", "llf", "lp"], sh) for sh in [0, 30, 60] for s in seeds]
    res = []
    for exp, v, s, m, th, pols, sh in jobs:
        r = fleet_day(v, s, m if m == "tap" else float(m), th, pols, sh, do_replay=True, buffer_check=(exp == "E"))
        r["exp"] = exp; res.append(r)
        print(exp, v, s, m, sh, round(time.time()-t0, 1), flush=True)
        (out/f"fleet_results_{a.only}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
