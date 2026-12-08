"""Public MNN Express API: exact channel-copy and channel-permutation 1x1 convolutions."""
import argparse
import json
import tempfile
from pathlib import Path
import MNN
import numpy as np
import MNN.expr as F


def run(n,precision,signed,interpreter_mode=None,walsh=False,flip=False,keep=False):
    F.set_global_executor_config(0,{"Normal":0,"High":1,"Low":2}[precision],1)
    rng=np.random.default_rng(62061)
    m=n//2
    anchor=rng.choice([-1.,1.],(m,m)).astype(np.float32)
    x,y=[rng.choice([-1.,1.],(m,m)).astype(np.float32)/4096 for _ in range(2)]
    if flip:
        y=-y
    a=np.block([[anchor,x],[y,anchor]]).T.copy()[None,:,None,:]
    perm=rng.permutation(n) if signed else np.arange(n)
    signs=rng.choice([-1.,1.],n).astype(np.float32) if signed else np.ones(n,np.float32)
    w=np.zeros((n,n,1,1),np.float32)
    w[np.arange(n),perm,0,0]=signs
    ref=a[:,perm,:,:]*signs[None,:,None,None]
    if walsh:
        assert n==1<<(n.bit_length()-1)
        h=np.ones((1,1),dtype=np.float32)
        while len(h)<n:
            h=np.block([[h,h],[h,-h]])
        w=h[:,:,None,None].copy()
        # Unnormalized Walsh transform. Accumulate on the exact integer 2**-12 input grid.
        z=np.rint(a[0,:,0,:]*4096).astype(np.int64)
        width=1
        while width<n:
            blocks=z.reshape(-1,2,width,n)
            u,v=blocks[:,0].copy(),blocks[:,1].copy()
            blocks[:,0],blocks[:,1]=u+v,u-v
            width*=2
        ref=(z.astype(np.float64)/4096)[None,:,None,:]
    inp=F.placeholder(list(a.shape),F.NCHW,F.float)
    weight=F.const(w,list(w.shape),F.NCHW,F.float)
    bias=F.const(np.zeros(n,np.float32),[n],F.NCHW,F.float)
    out=F.convert(F.conv2d(F.convert(inp,F.NC4HW4),weight,bias),F.NCHW)
    if interpreter_mode=="gather":
        assert not walsh
        idx=F.const(perm.astype(np.int32),[n],F.NCHW,F.int)
        sign=F.const(signs,[n,1],F.NCHW,F.float)
        chosen=F.gather(F.reshape(inp,[n,n]),idx)
        out=F.reshape(F.multiply(chosen,sign),list(a.shape))
    if interpreter_mode:
        with tempfile.TemporaryDirectory() as tmp:
            path=str(Path(tmp)/'probe.mnn')
            F.save([out],path)
            if interpreter_mode.startswith('optimized'):
                import _tools
                optimized=str(Path(tmp)/'optimized.mnn')
                _tools.mnnconvert(['MNNConvert','-f','MNN','--modelFile',path,'--MNNModel',optimized])
                path=optimized
            if interpreter_mode.startswith('embedded'):
                import _tools
                cfg={'padX':0,'padY':0,'kernelX':1,'kernelY':1,'strideX':1,'strideY':1,
                     'dilateX':1,'dilateY':1,'group':1,'outputCount':n,'inputCount':n,'padMode':'VALID'}
                ops=[
                    {'type':'Input','main_type':'Input','main':{'dims':list(a.shape),'dtype':'DT_FLOAT','dformat':'NCHW'}},
                    {'type':'ConvertTensor','main_type':'TensorConvertInfo','main':{'source':'NCHW','dest':'NC4HW4'}},
                    {'type':'Convolution','main_type':'Convolution2D','main':{'common':cfg,'weight':w.ravel().tolist(),'bias':[0.]*n}},
                    {'type':'ConvertTensor','main_type':'TensorConvertInfo','main':{'source':'NC4HW4','dest':'NCHW'}}]
                names=['input','packed','conv','output']
                for i,op in enumerate(ops):
                    op.update(name=names[i],outputIndexes=[i])
                    if i: op['inputIndexes']=[i-1]
                js=Path(tmp)/'embedded.json'
                js.write_text(json.dumps(dict(oplists=ops,tensorName=names,tensorNumber=4,sourceType='CAFFE')))
                path=str(Path(tmp)/'embedded.mnn')
                _tools.mnnconvert(['MNNConvert','-f','JSON','--modelFile',str(js),'--MNNModel',path])
            it=MNN.Interpreter(path)
            if interpreter_mode.endswith('kleidi-off'):
                it.setSessionHint(16,0)
            sess=it.createSession({'backend':'CPU','precision':precision.lower(),'numThread':1})
            inp_t=it.getSessionInput(sess)
            src=MNN.Tensor(tuple(a.shape),MNN.Halide_Type_Float,np.ascontiguousarray(a),MNN.Tensor_DimensionType_Caffe)
            inp_t.copyFrom(src)
            it.runSession(sess)
            dst=MNN.Tensor(tuple(a.shape),MNN.Halide_Type_Float,np.zeros(a.shape,np.float32),MNN.Tensor_DimensionType_Caffe)
            it.getSessionOutput(sess).copyToHostTensor(dst)
            actual=np.asarray(dst.getNumpyData()).reshape(a.shape)
    else:
        inp.write(a)
        actual=np.asarray(out.read()).reshape(a.shape)
    delta=np.abs(actual-ref)
    rounded=ref.astype(np.float16).astype(np.float32)
    if keep:
        return it,sess,src,inp_t,dst,ref
    import hashlib
    return dict(n=n,mode=precision,signed=signed,walsh=walsh,flip=flip,sha256=hashlib.sha256(actual.tobytes()).hexdigest(),
                wrong_vs_rounded=int(np.count_nonzero(actual!=rounded)),reference_rounded_sha256=hashlib.sha256(np.ascontiguousarray(rounded).tobytes()).hexdigest(),api=interpreter_mode or "express",total=ref.size,wrong=int(np.count_nonzero(delta)),
                small_wrong=int(np.count_nonzero((delta!=0)&(np.abs(ref)<1))), max_abs=float(delta.max()),
                nonfinite=int(np.count_nonzero(~np.isfinite(actual))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=768)
    p.add_argument('--precision',choices=['Low','Normal','High'],default='Low')
    p.add_argument('--signed',action='store_true')
    p.add_argument("--interpreter",choices=["default","kleidi-off","optimized","optimized-kleidi-off","embedded","embedded-kleidi-off","gather"])
    p.add_argument("--walsh",action="store_true")
    p.add_argument("--flip",action="store_true")
    args=p.parse_args()
    print(json.dumps(run(args.n,args.precision,args.signed,args.interpreter,args.walsh,args.flip)))
