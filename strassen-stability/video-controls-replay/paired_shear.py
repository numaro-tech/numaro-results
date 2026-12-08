"""Discover cancelling inner-index pairs and change basis before a matrix product."""
import json
from pathlib import Path
import numpy as np

from horizon_accuracy import compile_kernel, classical, inputs

HERE = Path(__file__).resolve().parent


def exact_difference(x, y):
    """Two binary32 significands within 26 exponents have exact binary64 difference."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    ex, ey = np.frexp(x)[1], np.frexp(y)[1]
    if np.any((x != 0) & (y != 0) & (np.abs(ex-ey) > 26)):
        return None
    wide = x-y
    out = wide.astype(np.float32)
    return out if np.array_equal(out,wide) else None


def find_pairs(a,b):
    n=len(a)
    positions=np.linspace(0,n-1,min(8,n),dtype=int)
    def signature(values):
        return tuple((values >= 0).tolist())
    pending={}
    pairs=[]
    for v in range(n):
        col=a[positions,v]
        sign=1 if col[np.argmax(abs(col))]>=0 else -1
        left,right=sign*col,sign*b[v,positions]
        seek=(signature(left),signature(-right))
        for u,old_sign in pending.get(seek,[])[:4]:
            s=sign*old_sign
            da=exact_difference(a[:,v],s*a[:,u])
            db=exact_difference(b[u],-s*b[v])
            if da is None or db is None:
                continue
            norm=lambda x: float(np.max(np.abs(x)))
            old=norm(a[:,u])*norm(b[u])+norm(a[:,v])*norm(b[v])
            new=norm(a[:,u])*norm(db)+norm(da)*norm(b[v])
            if old>0 and 4*new<=old:
                pairs.append((u,v,da,db))
                pending[seek].remove((u,old_sign))
                break
        else:
            pending.setdefault((signature(left),signature(right)),[]).append((v,sign))
    return pairs


def prepare(a,b,pairs,mode):
    x,y=a.copy(),b.copy()
    correction=np.zeros_like(x,dtype=np.float64)
    if not pairs:
        return x,y,correction
    if mode!='peel':
        for u,v,da,db in pairs:
            x[:,v],y[u]=da,db
    paired={j for u,v,_,_ in pairs for j in (u,v)}
    remaining=sorted(set(range(len(a)))-paired)
    if mode in ('full','peel') and len(remaining)==1:
        j=remaining[0]
        correction=a[:,j,None].astype(np.float64)*b[None,j,:].astype(np.float64)
        x[:,j]=0
        y[j]=0
    if mode in ('full','scaled'):
        for j in paired:
            ma,mb=float(abs(x[:,j]).max()),float(abs(y[j]).max())
            if not ma or not mb: continue
            power=round((np.log2(mb)-np.log2(ma))/2)
            xx=np.ldexp(x[:,j].astype(np.float64),power)
            yy=np.ldexp(y[j].astype(np.float64),-power)
            u,v=xx.astype(np.float32),yy.astype(np.float32)
            if np.array_equal(u,xx) and np.array_equal(v,yy):
                x[:,j],y[j]=u,v
    return x,y,correction


def panel_data(n,count,seed,panel):
    source='cancellation' if panel in ('hidden','one_sided','rough_hidden','almost_hidden') else panel
    a,b,target,den=inputs(n,count,seed,source)
    rng=np.random.default_rng(seed+597)
    if panel=='one_sided':
        b=rng.integers(-32767,32768,b.shape).astype(np.float32)
    if panel in ('rough_hidden','almost_hidden'):
        radius=256 if panel=='rough_hidden' else 2400
        for j in range(1,n,2):
            a[:,:,j]=a[:,:,j-1]+rng.integers(-radius,radius+1,(count,n))
            b[:,j,:]=-b[:,j-1,:]+rng.integers(-radius,radius+1,(count,n))
    if panel in ('hidden','rough_hidden','almost_hidden'):
        for i in range(count):
            perm=rng.permutation(n)
            signs=rng.choice([-1,1],size=n)
            a[i]=a[i][:,perm]*signs
            b[i]=b[i][perm,:]*signs[:,None]
    target=a.astype(np.int64)@b.astype(np.int64)
    assert n*float(abs(a).max())*float(abs(b).max()) < 2**53
    den=abs(a.astype(float)).max(axis=(1,2))*abs(b.astype(float)).max(axis=(1,2))
    return a,b,target,den


def run():
    depth=3
    n=3**depth
    kernel=compile_kernel(json.loads((HERE/'horizon-witness.json').read_text()),depth)
    report={}
    for panel in ('signed','mixed','cancellation','hidden','rough_hidden','almost_hidden','one_sided'):
        stats={}
        matches=[]
        for seed in (55201,55213,55217):
            a,b,target,den=panel_data(n,32,seed,panel)
            pair_lists=[find_pairs(aa,bb) for aa,bb in zip(a,b)]
            matches.extend(map(len,pair_lists))
            for mode in ('raw','shear','scaled','peel','full'):
                if mode=='raw':
                    x,y,z=a,b,0
                else:
                    prepared=[prepare(aa,bb,p,mode) for aa,bb,p in zip(a,b,pair_lists)]
                    x,y,z=map(np.stack,zip(*prepared))
                    assert np.array_equal(x.astype(float)@y.astype(float)+z,target)
                for name,mul in [('hks',lambda x,y:kernel(x,y,False)),('classical',classical)]:
                    out=(mul(x,y).astype(float)+z).astype(np.float32)
                    err=abs(out.astype(float)-target)
                    metrics=stats.setdefault(name+'_'+mode,[[],[]])
                    metrics[0].extend(err.max(axis=(1,2))/den)
                    metrics[1].extend((out==target.astype(np.float32)).mean(axis=(1,2)))
        report[panel]=dict(mean_pairs=float(np.mean(matches)),full_matches=matches.count(n//2),
            scores={k:dict(mean_peak=float(np.mean(v[0])),p95_peak=float(np.quantile(v[0],.95)),correctly_rounded_fraction=float(np.mean(v[1]))) for k,v in stats.items()})
    return dict(seeds=[55201,55213,55217],cases_per_panel=96,n=n,panels=report)


if __name__=='__main__':
    print(json.dumps(run()))
