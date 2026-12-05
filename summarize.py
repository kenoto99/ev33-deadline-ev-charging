"""Summarize ev33_repro.py outputs into the tables used in the manuscript."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import stats

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
R = json.loads((d/"fleet_results_ABCDE.json").read_text())
out = {}

def sel(exp, **kw):
    return [r for r in R if r["exp"] == exp and all(r[k] == v for k, v in kw.items())]

def mean(rs, k): return float(np.mean([r[k] for r in rs]))

def ci(vals):
    """Mean and half-width of the two-sided 95% t confidence interval across days."""
    v = np.asarray(vals, float); n = len(v)
    if n < 2: return float(v.mean()), float("nan")
    return float(v.mean()), float(stats.t.ppf(0.975, n-1)*v.std(ddof=1)/np.sqrt(n))

# Experiment A
dt = 5/60
for v in ["EV33", "case33bw"]:
    rows = json.loads((d/f"A_{v}.json").read_text())
    f = np.array([r["feasible"] for r in rows])
    a = {"infeasible": int((~f).sum()),
         "req_feasible_kwh": float(sum(r["uncontrolled_req"] for r, ff in zip(rows, f) if ff)*dt),
         "max_balance_kw": float(max(abs(r[f"{p}_bal"]) for r in rows for p in ["uncontrolled","stepwise","uniform","sensitivity"]))}
    for p in ["uncontrolled", "stepwise", "uniform", "sensitivity"]:
        a[p] = dict(E=float(sum(r[f"{p}_ev"] for r in rows)*dt), loss=float(sum(r[f"{p}_loss"] for r in rows)*dt),
                    vmin=float(min(r[f"{p}_vmin"] for r in rows)), viol=int(sum(r[f"{p}_vmin"] < .95-1e-7 for r in rows)))
    a["gain_pct"] = 100*(a["sensitivity"]["E"]/a["uniform"]["E"]-1)
    rp = d/f"A_{v}_replay.json"
    if rp.exists(): a["replay"] = json.loads(rp.read_text())
    out[f"A_{v}"] = a

for exp, modes, pols in [("B", ["1.0", "1.03"], ["immediate", "lp"]),
                         ("C", ["1.0", "1.03", "tap"], ["immediate", "lp"]),
                         ("D", ["1.03", "tap"], ["immediate", "edf", "llf", "lp"])]:
    for v in ["EV33", "case33bw"]:
        for m in modes:
            rs = sel(exp, variant=v, mode=m)
            o = dict(n=len(rs), request=mean(rs, "request"), lowv=mean(rs, "lowv"), thermal=mean(rs, "thermal_int"),
                     thermal_only=mean(rs, "thermal_only") if "thermal_only" in rs[0] else None,
                     tap_moves=mean(rs, "tap_moves"))
            for p in pols:
                o[p] = dict(served=mean(rs, f"{p}_served"), fully=mean(rs, f"{p}_fully"),
                            viol=int(sum(r[f"{p}_eligible_violations"] for r in rs)),
                            vmin=float(min(r[f"{p}_eligible_vmin"] for r in rs)),
                            grid=mean(rs, f"{p}_grid_kwh"))
            for p in pols:
                o[p]["served_ci"] = ci([r[f"{p}_served"] for r in rs])
                if p != "lp":
                    o[p]["gap"] = o["lp"]["served"] - o[p]["served"]
                    o[p]["gap_ci"] = ci([r["lp_served"] - r[f"{p}_served"] for r in rs])
            o["lowv_ci"] = ci([r["lowv"] for r in rs]); o["thermal_ci"] = ci([r["thermal_int"] for r in rs])
            out[f"{exp}_{v}_{m}"] = o

for sh in [0, 30, 60]:
    rs = sel("E", shift=sh)
    o = dict(n=len(rs), buffer_identical=all(r.get("llf_buffer30_identical", False) for r in rs))
    for p in ["immediate", "edf", "llf", "lp"]:
        o[p] = dict(served=mean(rs, f"{p}_served"), fully=mean(rs, f"{p}_fully"),
                    viol=int(sum(r[f"{p}_eligible_violations"] for r in rs)))
    gaps = [r["lp_served"] - r["llf_served"] for r in rs]
    o["llf_gap_mean"], o["llf_gap_min"], o["llf_gap_max"] = float(np.mean(gaps)), float(min(gaps)), float(max(gaps))
    o["llf_gap_ci"] = ci(gaps)
    o["edf_gap_ci"] = ci([r["lp_served"] - r["edf_served"] for r in rs])
    o["llf_minus_imm_ci"] = ci([r["llf_served"] - r["immediate_served"] for r in rs])
    for p in ["immediate", "edf", "llf", "lp"]: o[p]["served_ci"] = ci([r[f"{p}_served"] for r in rs])
    out[f"E_{sh}"] = o
out["E_lp_loss_60"] = out["E_0"]["lp"]["served"] - out["E_60"]["lp"]["served"]
out["E_lp_loss_30"] = out["E_0"]["lp"]["served"] - out["E_30"]["lp"]["served"]
def paired(shA, shB, key):
    a = {r["seed"]: r[key] for r in sel("E", shift=shA)}; b = {r["seed"]: r[key] for r in sel("E", shift=shB)}
    return ci([a[k] - b[k] for k in a])
out["E_lp_loss_30_ci"] = paired(0, 30, "lp_served"); out["E_lp_loss_60_ci"] = paired(0, 60, "lp_served")
out["n_days"] = len(sel("E", shift=0))

# replay
rep = {}
for exp in "BCDE":
    rs = [r for r in R if r["exp"] == exp]
    vals = [x for r in rs for x in r["replay"].values()]
    rep[exp] = dict(configs=len(vals)//max(1, len({r['seed'] for r in rs})), checks=len(vals)*288,
                    max_dv=float(max(x[0] for x in vals)), max_res=float(max(x[1] for x in vals)),
                    all_ok=all(x[2] for x in vals))
out["replay"] = rep
(d/"summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
