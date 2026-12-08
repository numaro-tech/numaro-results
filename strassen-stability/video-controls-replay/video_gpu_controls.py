"""Batched M4 Metal FP32 controls on two frozen OpenCV panels."""
import hashlib,json,time,statistics,platform,random
from pathlib import Path
import numpy as np
import torch
from video_match import video, neighbor_pairs
from paired_shear import prepare

HERE=Path(__file__).resolve().parent
torch.set_grad_enabled(False)
DEVICE='mps'
METHODS=['direct','midpoint','kahan','known_pair','blind_neighbor_shear']

def run(method,a,b):
    # All methods start with identical host-resident arrays and return host FP32.
    # Detection and transform run on CPU and are timed, including their GPU transfers.
    matches=None
    if method=='blind_neighbor_shear':
        pairs=[neighbor_pairs(x,y)[0] for x,y in zip(a,b)]
        prepared=[prepare(x,y,p,'shear') for x,y,p in zip(a,b,pairs)]
        a,b=[np.stack([p[i] for p in prepared]) for i in (0,1)]
        matches=[len(p) for p in pairs]
    x=torch.tensor(a,device=DEVICE); y=torch.tensor(b,device=DEVICE)
    if method in ('direct','blind_neighbor_shear'):
        z=x@y
    elif method=='midpoint':
        old,new=x[:,:,:13],x[:,:,13:26]
        d=old-new; m=(old+new)*0.5
        z=d@m.transpose(1,2)+m@d.transpose(1,2)
    elif method=='known_pair':
        old,new=x[:,:,:13],x[:,:,13:26]
        delta=new-old; row_delta=y[:,:13,:]+y[:,13:26,:]
        # Concatenated terms of the same known-pair identity, one GEMM.
        xx=torch.cat((old,delta),dim=2)
        yy=torch.cat((row_delta,y[:,13:26,:]),dim=1)
        z=xx@yy
    elif method=='kahan':
        z=torch.zeros_like(x); c=torch.zeros_like(x)
        for k in range(27):
            term=x[:,:,k,None]*y[:,None,k,:]
            residual=term-c; updated=z+residual
            c=(updated-z)-residual; z=updated
    else: raise ValueError(method)
    # CPU materialization is part of every timed method.
    return z.cpu().numpy(),matches

def load(name,filename,digest):
    a,b,target,scale,labels,control,meta=video(filename,digest,False)
    np.testing.assert_array_equal(a.astype(np.float64)@b.astype(np.float64),target)
    return dict(name=name,a=a,b=b,target=target,scale=scale,meta=meta)

def main():
    assert torch.backends.mps.is_available()
    panels=[load('original','video-fixture.npz','21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6'),
      load('fresh','video_match-fixture.npz','e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3')]
    # Verify mathematical correctness of every CPU-detected shear in binary64.
    for p in panels:
        for a,b,t in zip(p['a'],p['b'],p['target']):
            pairs=neighbor_pairs(a,b)[0]; x,y,c=prepare(a,b,pairs,'shear')
            np.testing.assert_array_equal(x.astype(np.float64)@y.astype(np.float64)+c,t)
    result={'metadata':{'device':'Apple M4 Max, PyTorch MPS','torch':torch.__version__,'platform':platform.platform(),'dtype':'float32 output, CPU float64 reference','scope':'36-case batched call; input CPU arrays to CPU FP32 output; CPU detection, preparation, input transfer, GPU execution and output transfer included','repetitions':7,'warmup':2,'synchronization':'torch.mps.synchronize before and after each full call','blind_detector':'existing video_match.neighbor_pairs CPU; shear only, no power-of-two equilibration or FP64 peel','fixture_sources':'pinned OpenCV vtest.avi; see video_match.md','methodology':'rotating interleaved order; identical CPU input arrays; 2 warmups per method per panel; median of 7','peak_normalization':'max(abs(A))*max(abs(B)), consistent with CPU study'},'panels':{}}
    rng=random.Random(20261118)
    for p in panels:
        for _ in range(2):
            for method in METHODS:
                run(method,p['a'],p['b']);torch.mps.synchronize()
        timings={k:[] for k in METHODS}; outputs={}; matches=None
        for repeat in range(7):
            order=METHODS.copy();rng.shuffle(order)
            for method in order:
                torch.mps.synchronize(); start=time.perf_counter_ns()
                out,det=run(method,p['a'],p['b']); torch.mps.synchronize()
                timings[method].append((time.perf_counter_ns()-start)/1e6)
                outputs[method]=out
                if det is not None:matches=det
        rows=[]
        for i in range(len(p['a'])):
            ref=p['target'][i]; row={'index':i,'changed':bool(np.any(ref!=0)),'frame':p['meta']['frames'][i], 'position':p['meta']['positions'][i],'detected_pairs':matches[i],'methods':{}}
            for method,out in outputs.items():
                delta=out[i].astype(np.float64)-ref
                row['methods'][method]={'peak_normalized':float(np.max(np.abs(delta))/p['scale'][i]), 'frobenius_normalized':float(np.linalg.norm(delta)/p['scale'][i]),'correctly_rounded_fraction':float(np.mean(out[i]==ref.astype(np.float32)))}
            rows.append(row)
        summaries={}
        for selection in ('all','changed'):
            subset=[r for r in rows if selection=='all' or r['changed']]
            summaries[selection]={'count':len(subset),'methods':{m:{'mean_peak_normalized':statistics.mean(r['methods'][m]['peak_normalized'] for r in subset),'max_peak_normalized':max(r['methods'][m]['peak_normalized'] for r in subset),'mean_correctly_rounded_fraction':statistics.mean(r['methods'][m]['correctly_rounded_fraction'] for r in subset),'lower_peak_vs_direct':sum(r['methods'][m]['peak_normalized']<r['methods']['direct']['peak_normalized'] for r in subset),'higher_peak_vs_direct':sum(r['methods'][m]['peak_normalized']>r['methods']['direct']['peak_normalized'] for r in subset)} for m in METHODS}}
        result['panels'][p['name']]={'fixture':p['meta'],'cases':rows,'summaries':summaries,'timings_ms_36_case_batch':{m:{'median':statistics.median(v),'samples':v} for m,v in timings.items()}}
        print(p['name'],json.dumps(summaries),flush=True)
    (HERE/'video_gpu_controls.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()
