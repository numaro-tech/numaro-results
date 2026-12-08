"""Extract of the CPU numerical primitives used for video replay."""
import json, heapq
from fractions import Fraction as F
from functools import lru_cache
import numpy as np

@lru_cache(None)
def tables(key):
    sc=json.loads(key)
    def num(rows):return np.array([[float(F(x)) for x in r] for r in rows],dtype=np.float32)
    u,v,w=[num(sc[k]) for k in 'UVW'];return u,v,w.T


@lru_cache(None)
def plan(key):
    u,v,w=tables(key)
    def tree(values,weights):
        todo=[(float(abs(v)*g),j,j) for j,(v,g) in enumerate(zip(values,weights)) if v]
        heapq.heapify(todo);id=len(values)
        while len(todo)>1:
            a,_,x=heapq.heappop(todo);b,_,y=heapq.heappop(todo)
            heapq.heappush(todo,(a+b,id,(x,y)));id+=1
        return todo[0][2]
    return [[tree(r,weight) for r in m] for m,weight in [(u,np.ones(9)),(v,np.ones(9)),(w,np.abs(u).sum(1)*np.abs(v).sum(1))]]


def linear(x,m,order,use_tree):
    shape=(len(x),len(m))+x.shape[2:]
    out=np.zeros(shape,dtype=np.float32)
    if not use_tree:
        for j in range(x.shape[1]):
            out+=x[:,j,None]*m[:,j].reshape((1,len(m))+(1,)*(x.ndim-2))
        return out
    for i,r in enumerate(m):
        def visit(t):
            if isinstance(t,tuple):return visit(t[0])+visit(t[1])
            if r[t]==1:return x[:,t]
            if r[t]==-1:return -x[:,t]
            return x[:,t]*r[t]
        out[:,i]=visit(order[i])
    return out


def inputs(n,N,seed,panel):
    rng=np.random.default_rng(seed+{'signed':0,'mixed':119,'cancellation':311}[panel]+n)
    a=rng.integers(-32767,32768,(N,n,n));b=rng.integers(-32767,32768,(N,n,n))
    if panel=='mixed':a*=1<<rng.integers(0,9,a.shape);b*=1<<rng.integers(0,9,b.shape)
    if panel=='cancellation':
        for j in range(1,n,2):a[:,:,j]=a[:,:,j-1]+rng.integers(-3,4,(N,n));b[:,j,:]=-b[:,j-1,:]+rng.integers(-3,4,(N,n))
    target=a@b;assert np.max(abs(target))<2**53 and max(abs(a).max(),abs(b).max())<2**24
    denom=abs(a).max(axis=(1,2))*abs(b).max(axis=(1,2))
    return a.astype(np.float32),b.astype(np.float32),target,denom


def serial(sc):return json.dumps(sc,sort_keys=True,separators=(',',':'))
