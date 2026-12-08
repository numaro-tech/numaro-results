"""Blind all-Metal neighbor search and sheared GEMM, on fixed-point video inputs."""
import json,random,statistics,time
from pathlib import Path
import numpy as np
import torch
from video_gpu_controls import load,run
from video_match import neighbor_pairs

HERE=Path(__file__).resolve().parent
assert torch.backends.mps.is_available()
torch.set_grad_enabled(False)
DEV='mps'

def gpu_blind(a,b,host_output=True):
    x=a if isinstance(a,torch.Tensor) else torch.tensor(a,device=DEV)
    y=b if isinstance(b,torch.Tensor) else torch.tensor(b,device=DEV)
    batch,n,_=x.shape
    # Candidate scores use eight sampled coordinates; all-pairs full checks run on GPU.
    pos=torch.tensor(np.linspace(0,n-1,8,dtype=int),device=DEV)
    l=x[:,pos,:].transpose(1,2);r=y[:,:,pos]
    al=l.abs().amax(2);bl=r.abs().amax(2)
    old=al*bl;old=old[:,:,None]+old[:,None,:]
    sampled=[]
    for sign in (1,-1):
        da=(l[:,None,:,:]-sign*l[:,:,None,:]).abs().amax(3)
        db=(r[:,:,None,:]+sign*r[:,None,:,:]).abs().amax(3)
        sampled.append((al[:,:,None]*db+da*bl[:,None,:])/old)
    ss=torch.minimum(*sampled);ss=torch.minimum(ss,ss.transpose(1,2))
    eye=torch.eye(n,dtype=torch.bool,device=DEV)[None]
    ss=torch.where(eye|(~torch.isfinite(ss)),float('inf'),ss)
    vals,ids=torch.topk(ss,4,dim=2,largest=False,sorted=True)
    neighbors=torch.zeros((batch,n,n),device=DEV,dtype=torch.bool).scatter(2,ids,torch.isfinite(vals))
    candidates=(neighbors|neighbors.transpose(1,2))&torch.triu(torch.ones((n,n),device=DEV,dtype=torch.bool),diagonal=1)[None]
    # Float32 exact differences are guaranteed here by 21-bit fixed-point inputs.
    # Only the tie ordering and scoring precision differ from CPU float64 scoring.
    amax=x.abs().amax(1);bmax=y.abs().amax(2)
    old=amax[:,:,None]*bmax[:,:,None]+amax[:,None,:]*bmax[:,None,:]
    full=[]; reverse=[]
    for sign in (1,-1):
        da=(x.transpose(1,2)[:,None,:,:]-sign*x.transpose(1,2)[:,:,None,:]).abs().amax(3)
        db=(y[:,:,None,:]+sign*y[:,None,:,:]).abs().amax(3)
        f=amax[:,:,None]*db+da*bmax[:,None,:]
        back=amax[:,None,:]*db+da*bmax[:,:,None]
        full.append(torch.minimum(f,back)/old)
        reverse.append(back<f)
    s0,s1=full
    select1=s1<s0
    score=torch.minimum(s0,s1)
    score=torch.where(candidates & torch.isfinite(score) & (score<=0.25),score,float('inf'))
    rev=torch.where(select1,reverse[1],reverse[0])
    sign=torch.where(select1,-1.0,1.0)
    batchidx=torch.arange(batch,device=DEV)
    xx=x.clone();yy=y.clone(); choices=[]
    for _ in range(n//2):
        flat=score.reshape(batch,-1); idx=flat.argmin(dim=1); best=flat[batchidx,idx]
        active=torch.isfinite(best); u=idx//n;v=idx%n
        rv=rev[batchidx,u,v];sgn=sign[batchidx,u,v]
        source=torch.where(rv,v,u);dest=torch.where(rv,u,v)
        xa=x[batchidx,:,source];xb=x[batchidx,:,dest]
        ya=y[batchidx,source,:];yb=y[batchidx,dest,:]
        da=xb-sgn[:,None]*xa;db=ya+sgn[:,None]*yb
        previous_x=xx[batchidx,:,dest];previous_y=yy[batchidx,source,:]
        xx=xx.scatter(2,dest[:,None,None].expand(-1,n,1),torch.where(active[:,None],da,previous_x)[:,:,None])
        yy=yy.scatter(1,source[:,None,None].expand(-1,1,n),torch.where(active[:,None],db,previous_y)[:,None,:])
        choices.append(torch.stack((torch.where(active,source,-1),torch.where(active,dest,-1)),1))
        axis=torch.arange(n,device=DEV)[None,:]
        used=active[:,None]&((axis==u[:,None])|(axis==v[:,None]))
        score=score.masked_fill(used[:,:,None]|used[:,None,:],float('inf'))
    z=xx@yy
    if host_output:
        return z.cpu().numpy(),torch.stack(choices,1).cpu().numpy()
    return z

def main():
    panels=[load('original','video-fixture.npz','21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6'),load('fresh','video_match-fixture.npz','e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3')]
    result={'metadata':{'device':'Apple M4 Max, PyTorch MPS','precision':'FP32 scores and exact FP32 differences guaranteed only for fixed-point fixture','detection':'fully GPU resident sampled nearest-four candidates, full scoring and greedy non-overlap, no temporal labels','differences_from_cpu':'float32 scores rather than float64; tie handling may differ; no generic exact-difference guard, relies on fixture fixed-point bound','timing':'separate interleaved 2-warmup 7-repeat batch timings for direct and GPU detector; host FP32 input transfer and output transfer included; detection pairs copied back to host for diagnostics','scope':'36 cases batched'},'panels':{}}
    rng=random.Random(42)
    for p in panels:
        for _ in range(2):gpu_blind(p['a'],p['b']);run('direct',p['a'],p['b']);torch.mps.synchronize()
        times={k:[] for k in ('direct','gpu_blind')};out={};choices=None
        for _ in range(7):
            order=list(times);rng.shuffle(order)
            for k in order:
                torch.mps.synchronize();t=time.perf_counter_ns()
                if k=='direct':z,_=run('direct',p['a'],p['b'])
                else:z,choices=gpu_blind(p['a'],p['b'])
                torch.mps.synchronize();times[k].append((time.perf_counter_ns()-t)/1e6);out[k]=z
        rows=[]
        for i,(a,b,target) in enumerate(zip(p['a'],p['b'],p['target'])):
            cp=neighbor_pairs(a,b)[0];cset={tuple(sorted((u,v))) for u,v,*_ in cp}
            gp=[(int(u),int(v)) for u,v in choices[i] if u>=0];gset={tuple(sorted(t)) for t in gp}
            scores={}
            for k,z in out.items():
                diff=z[i].astype(np.float64)-target
                scores[k]={'peak_normalized':float(np.max(np.abs(diff))/p['scale'][i]),'correctly_rounded_fraction':float(np.mean(z[i]==target.astype(np.float32)))}
            rows.append({'index':i,'changed':bool(np.any(target)),'cpu_pairs':len(cset),'gpu_pairs':len(gset),'same_unordered_pairs':cset==gset,'symmetric_difference_count':len(cset^gset),'pairs':gp,'scores':scores})
        changed=[r for r in rows if r['changed']]
        result['panels'][p['name']]={'cases':rows,'changed':{'n':len(changed),'mean_peaks':{k:statistics.mean(r['scores'][k]['peak_normalized'] for r in changed) for k in times},'wins':sum(r['scores']['gpu_blind']['peak_normalized']<r['scores']['direct']['peak_normalized'] for r in changed),'losses':sum(r['scores']['gpu_blind']['peak_normalized']>r['scores']['direct']['peak_normalized'] for r in changed),'parity_cases':sum(r['same_unordered_pairs'] for r in changed)},'all_parity_cases':sum(r['same_unordered_pairs'] for r in rows),'timings_ms_36_case_batch':{k:{'median':statistics.median(v),'samples':v} for k,v in times.items()}}
        print(p['name'],result['panels'][p['name']]['changed'],result['panels'][p['name']]['all_parity_cases'],result['panels'][p['name']]['timings_ms_36_case_batch'],flush=True)
    (HERE/'video_gpu_controls_detector.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
