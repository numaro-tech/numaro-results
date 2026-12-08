import numpy as np, itertools, time
from numba import njit

@njit(cache=True)
def _powmod(a,e,p):
    r=1%p; a%=p
    while e>0:
        if e&1: r=(r*a)%p
        a=(a*a)%p; e>>=1
    return r

@njit(cache=True)
def _detmod(M,p):  # 5x5 int64 -> det mod p via Gaussian elim (p<3e9 keeps products in int64)
    A=np.empty((5,5),np.int64)
    for i in range(5):
        for j in range(5): A[i,j]=M[i,j]%p
    det=1%p
    for c in range(5):
        piv=-1
        for r in range(c,5):
            if A[r,c]!=0: piv=r; break
        if piv==-1: return 0
        if piv!=c:
            for j in range(5):
                t=A[c,j]; A[c,j]=A[piv,j]; A[piv,j]=t
            det=(-det)%p
        det=(det*A[c,c])%p
        inv=_powmod(A[c,c],p-2,p)
        for r in range(c+1,5):
            f=(A[r,c]*inv)%p
            if f!=0:
                for j in range(c,5):
                    A[r,j]=(A[r,j]-f*A[c,j])%p
    return det%p

P1=1000000007; P2=998244353; P3=1000000009  # product ~1e27 >> Hadamard bound ~2.3e16

@njit(cache=True)
def _no5(pts):  # returns (ok, nbad): exact via 3-prime modular det; det==0 (cospherical) iff 0 mod all 3
    S=pts.shape[0]
    rows=np.empty((S,5),np.int64)
    for i in range(S):
        x=pts[i,0]; y=pts[i,1]; z=pts[i,2]
        rows[i,0]=x*x+y*y+z*z; rows[i,1]=x; rows[i,2]=y; rows[i,3]=z; rows[i,4]=1
    M=np.empty((5,5),np.int64)
    nbad=0
    for a in range(S):
      for b in range(a+1,S):
        for c in range(b+1,S):
          for d in range(c+1,S):
            for e in range(d+1,S):
              idx=(a,b,c,d,e)
              for r in range(5):
                for j in range(5): M[r,j]=rows[idx[r],j]
              if _detmod(M,P1)==0 and _detmod(M,P2)==0 and _detmod(M,P3)==0:
                nbad+=1
    return nbad

for n in range(14,27):
    f=f"sph_opus_best_n{n}.npy"
    try: pts=np.load(f).astype(np.int64)
    except Exception as ex: print(n,"NOFILE",ex); continue
    S=len(pts)
    dup = len(set(map(tuple,pts.tolist())))!=S
    inb = bool((pts.min()>=0) and (pts.max()<n))
    t=time.time(); nbad=_no5(pts); dt=round(time.time()-t,1)
    print(f"n={n:2d}  |S|={S:2d}  bad5={nbad}  dup={dup}  in[0,{n})={inb}  -> {'PASS' if (nbad==0 and not dup and inb) else 'FAIL'}  ({dt}s)")
