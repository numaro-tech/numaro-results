#!/usr/bin/env python3
"""Self-contained verifier for the Friedman max-sum-of-radii records. Reads records/*.csv
(x,y,r), rebuilds the container geometry from scratch, checks strict containment + non-overlap
(1e-9), recomputes Sigma r and the provably-maximal Sigma r (LP) for the centers, and compares
to the Friedman best-known (a clear beat exceeds floor+10^-decimals). Usage: python verify.py"""
import os, csv, math, json, glob, numpy as np
from scipy.optimize import linprog
HERE = os.path.dirname(os.path.abspath(__file__))

def poly(m):
    R = 1/(2*math.sin(math.pi/m)); ap = R*math.cos(math.pi/m)
    ph = (2*math.pi/m)*np.arange(m)
    return np.stack([np.cos(ph), np.sin(ph)], 1), np.full(m, ap)

def walls_dist(kind, c):
    if kind == "circle":
        return 1.0 - np.sqrt((c**2).sum(1))
    m = {"triangle":3, "pentagon":5}[kind]; A,b = poly(m)
    return (b[None,:]-c@A.T).min(1)

def cont_slack(kind, c, r):
    if kind == "circle":
        return float((1.0-np.sqrt((c**2).sum(1))-r).min())
    m = {"triangle":3,"pentagon":5}[kind]; A,b = poly(m)
    return float((b[None,:]-(c@A.T)-r[:,None]).min())

def lp(kind, c):
    n=len(c); w=np.clip(walls_dist(kind,c),0,None); iu=np.triu_indices(n,1)
    dist=np.hypot(*(c[iu[0]]-c[iu[1]]).T)
    rows=np.zeros((len(iu[0]),n)); rows[np.arange(len(iu[0])),iu[0]]=1; rows[np.arange(len(iu[0])),iu[1]]=1
    return float(linprog(-np.ones(n),A_ub=rows,b_ub=dist,bounds=[(0,x) for x in w],method="highs").x.sum())

def main():
    meta={d["file"]:d for d in json.load(open(os.path.join(HERE,"records.json")))}
    ok=True; nb=0
    for path in sorted(glob.glob(os.path.join(HERE,"records","*.csv"))):
        name=os.path.basename(path); kind=name.split("_")[0]
        arr=np.array([[float(x) for x in row] for row in list(csv.reader(open(path)))[1:]])
        c=arr[:,:2]; r=arr[:,2]; n=len(c); iu=np.triu_indices(n,1)
        gap=float((np.hypot(*(c[iu[0]]-c[iu[1]]).T)-(r[iu[0]]+r[iu[1]])).min()) if n>1 else 1.0
        cs=cont_slack(kind,c,r); feas=(r.min()>=-1e-9) and (cs>=-1e-9) and (gap>=-1e-9)
        L=lp(kind,c); md=meta[name]; base=md["baseline"]; tr=md["trunc"]
        beat = base is not None and L > base + (tr or 0); nb += int(beat)
        ok = ok and feas
        st = "FIRST-KNOWN" if base is None else ("CLEAR BEAT" if beat else "match")
        bs = f"  Friedman={base} ({md['holder']})" if base is not None else ""
        print(f"{name}: Sigma_r={r.sum():.7f} LP={L:.7f} feasible={feas} pair_gap={gap:.1e} wall={cs:.1e} -> {st}{bs}")
    print(f"\nALL FEASIBLE={ok}  clear beats={nb}")
    return 0 if ok else 1

if __name__=="__main__":
    raise SystemExit(main())
