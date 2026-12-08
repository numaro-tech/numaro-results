"""Device-resident OpenCV-panel benchmark, including fresh GPU matching."""
import json,random,statistics,time
from pathlib import Path
import numpy as np
import torch
from video_gpu_controls import load
from video_gpu_controls_detector import gpu_blind
HERE=Path(__file__).resolve().parent
METHODS=('direct','midpoint','kahan','blind_gpu')

def invoke(m,x,y):
    if m=='direct':return x@y
    if m=='blind_gpu':return gpu_blind(x,y,host_output=False)
    if m=='midpoint':
        old,new=x[:,:,:13],x[:,:,13:26]
        d=old-new;mid=(old+new)*0.5
        return d@mid.transpose(1,2)+mid@d.transpose(1,2)
    if m=='kahan':
        z=torch.zeros_like(x);c=torch.zeros_like(x)
        for k in range(27):
            term=x[:,:,k,None]*y[:,None,k,:]
            v=term-c;t=z+v;c=(t-z)-v;z=t
        return z
    raise ValueError(m)

def main():
    panels=[load('original','video-fixture.npz','21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6'),load('fresh','video_match-fixture.npz','e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3')]
    unified=json.loads((HERE/'video_gpu_controls_unified.json').read_text()); rng=random.Random(99317)
    result={'metadata':{'device':'Apple M4 Max PyTorch MPS','scope':'inputs and outputs reside on GPU; timed fresh detector and all kernels, excludes host/device transfers and diagnostic pair indices; synchronized timing includes Python/dispatch','method':'2 warmups and 11 shuffled interleaved repeats per panel; 36 cases batched','precision':'float32','accuracy':'post-timing output copied to host for reference comparison; compared casewise with unified metrics'},'panels':{}}
    for p in panels:
        x,y=[torch.tensor(v,device='mps') for v in (p['a'],p['b'])];torch.mps.synchronize()
        for _ in range(2):
            order=list(METHODS);rng.shuffle(order)
            for m in order:invoke(m,x,y);torch.mps.synchronize()
        times={m:[] for m in METHODS};outs={}
        for _ in range(11):
            order=list(METHODS);rng.shuffle(order)
            for m in order:
                torch.mps.synchronize();t=time.perf_counter_ns();z=invoke(m,x,y);torch.mps.synchronize()
                times[m].append((time.perf_counter_ns()-t)/1e6);outs[m]=z
        rows=[]
        for m,z in outs.items():
            a=z.cpu().numpy();
            for i,t in enumerate(p['target']):
                peak=float(np.max(np.abs(a[i].astype(np.float64)-t))/p['scale'][i])
                name={'direct':'direct_gpu','midpoint':'midpoint_gpu','kahan':'kahan_gpu','blind_gpu':'blind_gpu'}[m]
                prior=unified['panels'][p['name']]['cases'][i]['methods'][name]['peak_normalized']
                assert peak==prior,(p['name'],m,i,peak,prior)
                rows.append({'method':m,'index':i,'peak_normalized':peak,'matches_unified_peak':True})
        result['panels'][p['name']]={'timings_ms_36_case_batch':{m:{'median':statistics.median(v),'samples':v} for m,v in times.items()},'case_checks':rows}
        print(p['name'],{m:round(statistics.median(v),6) for m,v in times.items()},'checks',len(rows),flush=True)
    (HERE/'video_gpu_controls_resident.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
