"""bench8.py REFERENCE.npz ENGINE ... : card time for 8 positions (round robin, median) and the difference from PyTorch on 512 real positions."""
import sys,os,time,ctypes,numpy as np,tensorrt as trt
[ctypes.CDLL(q,ctypes.RTLD_GLOBAL) for q in os.environ.get('PLUG','').split(':') if q]
Z=dict(np.load(sys.argv[1])); L=trt.Logger(trt.Logger.ERROR); R=trt.Runtime(L); cu=ctypes.CDLL('libcudart.so.13'); P=ctypes.c_void_p
def ok(r): assert r==0,('cuda',r)
st=P(); ok(cu.cudaStreamCreate(ctypes.byref(st))); ty={trt.DataType.FLOAT:np.float32,trt.DataType.INT64:np.int64,trt.DataType.INT32:np.int32,trt.DataType.BOOL:np.bool_}; J=[]
def put(p,a): ok(cu.cudaMemcpy(p,a.ctypes.data_as(P),ctypes.c_size_t(a.nbytes),1))
for f in sys.argv[2:]:
    e=R.deserialize_cuda_engine(open(f,'rb').read()); c=e.create_execution_context(); b={}
    for i in range(e.num_io_tensors):
        q=e.get_tensor_name(i); s=[8 if z<0 else z for z in e.get_tensor_shape(q)]; d=ty[e.get_tensor_dtype(q)]; p=P(); ok(cu.cudaMalloc(ctypes.byref(p),ctypes.c_size_t(int(np.prod(s))*np.dtype(d).itemsize))); inp=e.get_tensor_mode(q)==trt.TensorIOMode.INPUT
        if inp: c.set_input_shape(q,s)
        c.set_tensor_address(q,p.value); b[q]=(p,s,d,inp)
    J.append((os.path.basename(f)[:-7],c,b,[],e))
def rows(a,s): return a if len(s)<2 or a.shape[1]==s[1] else a[:,:s[1]]
def load(b,i):
    for q,(p,s,d,inp) in b.items():
        if inp: put(p,np.ascontiguousarray(rows(Z[q][i:i+8],s).astype(d)))
for n,c,b,T,_ in J: load(b,0); [c.execute_async_v3(st.value) for _ in range(50)]; ok(cu.cudaStreamSynchronize(st))
t0=time.time(); S=float(os.environ.get('SECONDS8','5'))*len(J)
while time.time()-t0<S:
    for n,c,b,T,_ in J:
        t=time.perf_counter()
        for _ in range(60): c.execute_async_v3(st.value)
        ok(cu.cudaStreamSynchronize(st)); T.append((time.perf_counter()-t)/60*1e6)
soft=lambda x:(lambda y:y/y.sum(-1,keepdims=True))(np.exp(x-x.max(-1,keepdims=True)))
for n,c,b,T,_ in J:
    G={q:[] for q,(p,s,d,inp) in b.items() if not inp}
    for i in range(0,512,8):
        load(b,i); c.execute_async_v3(st.value); ok(cu.cudaStreamSynchronize(st))
        for q in G: p,s,d,_=b[q]; a=np.zeros(s,d); ok(cu.cudaMemcpy(a.ctypes.data_as(P),p,ctypes.c_size_t(a.nbytes),2)); G[q].append(a)
    G={q:np.concatenate(v) for q,v in G.items()}; lg=rows(Z['legal'],[8,G['policy_logits'].shape[1]]); pp=np.abs(soft(G['policy_logits'])-soft(rows(Z['policy_logits'],[8,G['policy_logits'].shape[1]]))); v=soft(G['wdl_logits']); w=soft(Z['wdl_logits']); dq=np.abs((v[:,0]-v[:,2])-(w[:,0]-w[:,2]))
    print(f'{n:22s} {np.median(T):7.0f} us for 8  {8e6/np.median(T):6.0f}/s  {np.median(J[0][3])/np.median(T):.3f}x | move probability off by {pp[lg].mean():.1e}, most {pp.max():.1e}; score off by {dq.mean():.1e}, most {dq.max():.1e}; finite {all(np.isfinite(g).all() for g in G.values())}')
