"""Standalone independent verifier for the qLDPC distance certificates in this deliverable.
Self-contained: rebuilds every code's H_X,H_Z from its published construction (polynomials),
checks CSS validity (H_X H_Z^T = 0) and (n,k), then RE-PROVES each reported distance with CP-SAT
to OPTIMALITY (status OPTIMAL = proof), and for every FALSIFICATION re-exhibits the explicit
low-weight logical operator and checks it is (a) in ker of the opposite check, (b) NOT in the
stabilizer rowspace, (c) of weight < the published distance. Requires: numpy, ortools.
Usage: python verify.py            (verifies all codes in certificates.json)
       python verify.py <name>     (one code)
"""
import sys, os, json
import numpy as np
from ortools.sat.python import cp_model

# ---------- GF(2) linear algebra ----------
def rref(A):
    A=(np.asarray(A)%2).astype(np.int8).copy(); rows,cols=A.shape; r=0; piv=[]
    for c in range(cols):
        s=np.where(A[r:,c]==1)[0]
        if len(s)==0: continue
        A[[r,r+s[0]]]=A[[r+s[0],r]]
        for i in range(rows):
            if i!=r and A[i,c]: A[i]^=A[r]
        piv.append(c); r+=1
        if r==rows: break
    return A[:r], piv
def rank(A): return len(rref(A)[1])
def rowspace(A): return rref(A)[0]
def nullspace(A):
    A=(np.asarray(A)%2).astype(np.int8); rows,cols=A.shape
    R,piv=rref(A); pivset=set(piv); free=[c for c in range(cols) if c not in pivset]
    pr={c:i for i,c in enumerate(piv)}; basis=[]
    for f in free:
        x=np.zeros(cols,np.int8); x[f]=1
        for c in piv: x[c]=R[pr[c],f]
        basis.append(x%2)
    return np.array(basis,np.int8) if basis else np.zeros((0,cols),np.int8)
def css_check(HX,HZ): return not np.any((np.asarray(HX)%2 @ (np.asarray(HZ)%2).T)%2)
def params_nk(HX,HZ):
    n=HX.shape[1]; return n, n-rank(HX)-rank(HZ)
def in_rowspace(v,R):
    v=(np.asarray(v)%2).astype(np.int8).copy()
    for row in R:
        p=int(np.argmax(row==1))
        if v[p]: v^=row
    return not np.any(v)

# ---------- constructions ----------
def circulant(first_row):
    l=len(first_row); C=np.zeros((l,l),np.int8); fr=np.asarray(first_row,np.int8)%2
    for i in range(l): C[i]=np.roll(fr,i)
    return C
def _row(mons,l):
    r=np.zeros(l,np.int8)
    for e in mons: r[e%l]^=1
    return r
def gb_code(a,b,l):
    A=circulant(_row(a,l)); B=circulant(_row(b,l))
    return np.hstack([A,B])%2, np.hstack([B.T,A.T])%2
def bb_code(a_terms,b_terms,l,m):
    Sx=circulant(_row([1],l)); Sy=circulant(_row([1],m))
    Il=np.eye(l,dtype=np.int8); Im=np.eye(m,dtype=np.int8)
    def mono(i,j):
        xi=np.linalg.matrix_power(Sx,i%l) if i%l else Il
        yj=np.linalg.matrix_power(Sy,j%m) if j%m else Im
        return np.kron(xi,yj)%2
    A=np.zeros((l*m,l*m),np.int8); B=np.zeros((l*m,l*m),np.int8)
    for (i,j) in a_terms: A=(A+mono(i,j))%2
    for (i,j) in b_terms: B=(B+mono(i,j))%2
    return np.hstack([A,B])%2, np.hstack([B.T,A.T])%2
def build(spec):
    if spec['family']=='GB': return gb_code(spec['a'],spec['b'],spec['l'])
    if spec['family']=='BB': return bb_code([tuple(t) for t in spec['A_terms']],
                                            [tuple(t) for t in spec['B_terms']],spec['l'],spec['m'])
    raise ValueError(spec['family'])

# ---------- logical basis + exact distance ----------
def logical_basis(HX,HZ):
    def comp(K,R_):
        ker=nullspace(K); R=rowspace(R_); cur=R; rk=len(R); extra=[]
        for v in ker:
            nxt=np.vstack([cur,v.reshape(1,-1)]) if len(cur) else v.reshape(1,-1)
            if rank(nxt)>rk: cur=nxt; rk+=1; extra.append(v)
        return np.array(extra,np.int8) if extra else np.zeros((0,K.shape[1]),np.int8)
    return comp(HZ,HX), comp(HX,HZ)
def min_weight(checks,detect,timeout,workers,ub=None):
    n=checks.shape[1]; md=cp_model.CpModel(); x=[md.NewBoolVar(f"x{i}") for i in range(n)]
    for row in (checks%2):
        sup=np.where(row==1)[0]
        if len(sup)==0: continue
        t=md.NewIntVar(0,len(sup)//2,""); md.Add(sum(x[i] for i in sup)==2*t)
    bs=[]
    for row in (detect%2):
        sup=np.where(row==1)[0]
        if len(sup)==0: continue
        b=md.NewBoolVar(""); t=md.NewIntVar(0,len(sup)//2,""); md.Add(sum(x[i] for i in sup)==2*t+b); bs.append(b)
    md.Add(sum(bs)>=1)
    if ub is not None: md.Add(sum(x)<=ub)
    md.Minimize(sum(x))
    s=cp_model.CpSolver(); s.parameters.max_time_in_seconds=timeout; s.parameters.num_search_workers=workers
    st=s.Solve(md); name=s.StatusName(st)
    if name not in('OPTIMAL','FEASIBLE'): return None,False,None
    w=int(s.ObjectiveValue()); sup=[i for i in range(n) if s.Value(x[i])==1]
    return w,(name=='OPTIMAL'),sup

def verify_witness(HX,HZ,supp,which):
    """which='Z': x in ker(HX)\\rowspace(HZ); 'X': in ker(HZ)\\rowspace(HX). Return (in_ker,nontrivial,wt)."""
    n=HX.shape[1]; v=np.zeros(n,np.int8); v[supp]=1
    checks, stab = (HX,HZ) if which=='Z' else (HZ,HX)
    in_ker = not np.any((checks@v)%2)
    nontriv = not in_rowspace(v, rowspace(stab))
    return in_ker, nontriv, int(v.sum())

def verify_one(spec, timeout=600, workers=None):
    workers = workers or min(64, os.cpu_count() or 8)
    HX,HZ=build(spec); n,k=params_nk(HX,HZ); ok=css_check(HX,HZ)
    print(f"\n=== {spec['name']}  ({spec['family']}, source: {spec.get('source','?')}) ===")
    print(f"  [1] CSS valid (H_X H_Z^T=0): {ok}")
    print(f"  [2] params: n={n} k={k}   (published [[{spec['published_n']},{spec['published_k']},{spec['published_d']}]])"
          f"  nk_match={n==spec['published_n'] and k==spec['published_k']}")
    status=spec['status']
    if status=='FALSIFIED-overstated':
        supp=spec['witness_support']; which=spec['witness_type']
        ink,nt,wt=verify_witness(HX,HZ,supp,which)
        print(f"  [3] witness ({which}-logical) weight={wt}  in_ker={ink}  nontrivial(not in stabilizer)={nt}")
        print(f"      published_d={spec['published_d']}  exact_d={spec['exact_d']}  "
              f"=> FALSIFIED: {wt} < {spec['published_d']}  valid={ink and nt and wt<spec['published_d']}")
        # re-prove optimality of exact_d
        G,L=logical_basis(HX,HZ)
        checks,detect=(HX,G) if which=='Z' else (HZ,L)
        w,proven,_=min_weight(checks,detect,timeout,workers,ub=spec['exact_d'])
        print(f"  [4] CP-SAT re-proof of exact distance: min-weight logical = {w}, proven_OPTIMAL={proven}")
    else:
        G,L=logical_basis(HX,HZ)
        t=spec.get('cert_timeout',timeout)
        wZ,pZ,_=min_weight(HX,G,t,workers); wX,pX,_=min_weight(HZ,L,t,workers)
        d=min([v for v in (wX,wZ) if v is not None],default=None)
        print(f"  [3] CP-SAT distance: dX={wX}(opt={pX}) dZ={wZ}(opt={pZ}) -> d={d} proven_OPTIMAL={pX and pZ}")
        print(f"      status={status}  claimed_d={spec['published_d']}")
    return ok

if __name__=="__main__":
    here=os.path.dirname(os.path.abspath(__file__))
    certs=json.load(open(os.path.join(here,"certificates.json")))
    codes=certs['codes'] if isinstance(certs,dict) else certs
    sel=sys.argv[1] if len(sys.argv)>1 else None
    for c in codes:
        if sel and c['name']!=sel: continue
        verify_one(c)
