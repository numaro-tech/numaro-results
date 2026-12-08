#!/usr/bin/env python3
"""Standalone verifier for the circle-packing records (numpy only). Run: python3 verify_records.py
BEATS = n with a published best-known we strictly exceed (Friedman 'Circles in Squares', sum of radii).
FIRST-KNOWN = n>40: Friedman's table ends at n=40, so these have no prior published value; we only
assert strict feasibility (a valid packing), not that they beat anyone.
"""
import numpy as np, glob, os
BASE = {26: 2.63586, 33: 2.9789, 34: 3.0297, 35: 3.06942, 36: 3.11023, 37: 3.1578, 38: 3.1988, 39: 3.24433, 40: 3.28632}
HOLDER = {26:"AlphaEvolve", 33:"Viquerat Jun-2026",34:"Viquerat Jun-2026",35:"Viquerat Jun-2026",
          36:"Viquerat Jun-2026",37:"Viquerat Jun-2026",38:"Viquerat Jun-2026",39:"Viquerat Jun-2026",
          40:"Viquerat Jun-2026"}
ok_all=True
files=sorted(glob.glob(os.path.join(os.path.dirname(__file__),"records","n*.csv")), key=lambda p:int(os.path.basename(p)[1:-4]))
print("=== BEATS (strictly exceed a published best-known) ===")
for f in files:
    n=int(os.path.basename(f)[1:-4])
    if n not in BASE: continue
    rows=[l.split(",") for l in open(f) if l.strip() and not l.startswith("#")]
    P=np.array([[float(x) for x in r] for r in rows]); C=P[:,:2]; r=P[:,2]
    viol=sum(1 for i in range(len(C)) if r[i]>min(C[i][0],1-C[i][0],C[i][1],1-C[i][1])+1e-9)
    viol+=sum(1 for i in range(len(C)) for j in range(i+1,len(C)) if r[i]+r[j]>np.hypot(*(C[i]-C[j]))+1e-9)
    s=r.sum(); base=BASE[n]; ok=viol==0 and s>base; ok_all&=bool(ok)
    print(f"n={n}: circles={len(C)} sum={s:.8f} violations={viol} prev_best={base} ({HOLDER.get(n,'?')}) margin={(s-base):+.6f}  {'OK BEATS' if ok else 'FAIL'}")
print("\n=== FIRST-KNOWN (n>40: Friedman ends at n=40; assert valid packing only) ===")
for f in files:
    n=int(os.path.basename(f)[1:-4])
    if n in BASE: continue
    rows=[l.split(",") for l in open(f) if l.strip() and not l.startswith("#")]
    P=np.array([[float(x) for x in r] for r in rows]); C=P[:,:2]; r=P[:,2]
    viol=sum(1 for i in range(len(C)) if r[i]>min(C[i][0],1-C[i][0],C[i][1],1-C[i][1])+1e-9)
    viol+=sum(1 for i in range(len(C)) for j in range(i+1,len(C)) if r[i]+r[j]>np.hypot(*(C[i]-C[j]))+1e-9)
    s=r.sum(); ok=viol==0; ok_all&=bool(ok)
    print(f"n={n}: circles={len(C)} sum={s:.8f} violations={viol}  {'OK VALID (first-known)' if ok else 'FAIL'}")
print("\nALL RECORDS VERIFIED" if ok_all else "\nSOME FAILED")
