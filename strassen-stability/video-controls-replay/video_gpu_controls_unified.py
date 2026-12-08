"""Unified, shuffled CPU/GPU end-to-end video fixture comparisons."""
import json,random,statistics,time
from pathlib import Path
import numpy as np
import torch
from video_gpu_controls import load,run
from video_gpu_controls_detector import gpu_blind
from video_gpu_controls_fp64 import run as cpu64

HERE=Path(__file__).resolve().parent
METHODS=('direct_gpu','midpoint_gpu','kahan_gpu','known_pair_gpu','blind_gpu','blind_cpu','cpu_fp64','cpu_fp64_round_fp32')

def invoke(m,a,b):
    if m=='blind_gpu': return gpu_blind(a,b)[0]
    if m=='cpu_fp64': return cpu64(a,b,False)
    if m=='cpu_fp64_round_fp32': return cpu64(a,b,True)
    return run({'direct_gpu':'direct','midpoint_gpu':'midpoint','kahan_gpu':'kahan','known_pair_gpu':'known_pair','blind_cpu':'blind_neighbor_shear'}[m],a,b)[0]

def main():
    panels=[load('original','video-fixture.npz','21733b53e27931ea28e925776e1e816283643784946b6160b9c331c2e8b2b0b6'),load('fresh','video_match-fixture.npz','e95aea3974c143255f37ce2d5b95a2544c6caa492b7ad009224735c076106af3')]
    result={'metadata':{'device':'Apple M4 Max, PyTorch MPS','scope':'36-case batched end-to-end call, all inputs and outputs host resident; GPU upload and download, CPU or GPU detection, preparation and output conversion as applicable are included','precision':'CPU FP64 reference and otherwise FP32 outputs, with native FP64 output included separately','timing':'2 warmups per method, 11 repetitions shuffled and interleaved within each fixture; synchronize MPS before and after every method including CPU methods; identical host input arrays','threading':'OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1','blind_gpu':'GPU-resident detector returns pair indices to host for diagnostics, timing includes this download; fixed-point input guarantees exact FP32 differences on these fixtures','blind_cpu':'CPU neighbor detector and shear-only preparation'},'panels':{}}
    rng=random.Random(729134)
    for p in panels:
        for _ in range(2):
            order=list(METHODS);rng.shuffle(order)
            for m in order:
                torch.mps.synchronize();invoke(m,p['a'],p['b']);torch.mps.synchronize()
        times={m:[] for m in METHODS};outputs={}
        for _ in range(11):
            order=list(METHODS);rng.shuffle(order)
            for m in order:
                torch.mps.synchronize();t=time.perf_counter_ns()
                out=invoke(m,p['a'],p['b']);torch.mps.synchronize()
                times[m].append((time.perf_counter_ns()-t)/1e6);outputs[m]=out
        rows=[]
        for i,target in enumerate(p['target']):
            row={'index':i,'changed':bool(np.any(target)), 'methods':{}}
            for m,out in outputs.items():
                e=out[i].astype(np.float64)-target
                row['methods'][m]={'peak_normalized':float(np.max(np.abs(e))/p['scale'][i]),'frob_normalized':float(np.linalg.norm(e)/p['scale'][i]),'correctly_rounded_fraction':float(np.mean(out[i].astype(np.float32)==target.astype(np.float32)))}
            rows.append(row)
        summaries={}
        for selector in ('all','changed'):
            selected=[r for r in rows if selector=='all' or r['changed']]
            summaries[selector]={'count':len(selected),'methods':{m:{'mean_peak_normalized':statistics.mean(r['methods'][m]['peak_normalized'] for r in selected),'max_peak_normalized':max(r['methods'][m]['peak_normalized'] for r in selected),'mean_correctly_rounded_fraction':statistics.mean(r['methods'][m]['correctly_rounded_fraction'] for r in selected),'lower_vs_direct':sum(r['methods'][m]['peak_normalized']<r['methods']['direct_gpu']['peak_normalized'] for r in selected),'higher_vs_direct':sum(r['methods'][m]['peak_normalized']>r['methods']['direct_gpu']['peak_normalized'] for r in selected)} for m in METHODS}}
        result['panels'][p['name']]={'cases':rows,'summaries':summaries,'timings_ms_36_case_batch':{m:{'median':statistics.median(v),'samples':v} for m,v in times.items()}}
        print(p['name'],json.dumps({m:{'ms':statistics.median(times[m]),**summaries['changed']['methods'][m]} for m in METHODS}),flush=True)
    (HERE/'video_gpu_controls_unified.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
