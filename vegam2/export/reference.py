"""Plain export of a trained VEGAM 2 network, and the check of a prepared one.
  reference.py onnx NET.pt OUTDIR [VAL.bin]   writes model.onnx and, with VAL.bin, reference.npz: 512 real positions with PyTorch's float32 answers (bench8.py uses it)
  reference.py check OUTDIR                   compares OUTDIR/model.trt.engine with those answers (needs Python with tensorrt)"""
import os,sys,types,json,ctypes,numpy as np
H=os.path.dirname(os.path.abspath(__file__)); IN=['features','moves','legal']; OUT=['policy_logits','wdl_logits','action_wdl_logits','duration_params','outcome_logits']
def load(path):
    import torch; sys.path.insert(0,H+'/../training'); import vmodel as M
    c=torch.load(path,map_location='cpu',weights_only=True); a=types.SimpleNamespace(**c['args']); a.export=True; a.sight_once=True; m=M.Net(a); miss=m.load_state_dict(c['model'],strict=False); assert not miss.unexpected_keys and not miss.missing_keys,miss; return M,m.eval(),a
def onnx_(path,out,val=None):
    import torch,onnx; M,m,a=load(path); os.makedirs(out,exist_ok=True)
    if val:
        import vtrain as T
        R=np.fromfile(val,np.uint8).reshape(-1,520); R=R[np.random.default_rng(1).permutation(len(R))[:512]]; assert len(R)==512; b=T.decode(torch.from_numpy(R).cuda()); f=b['f'].float(); n=b['mv'].shape[1]
        mv=torch.zeros(512,256,4,dtype=torch.long,device='cuda'); lg=torch.zeros(512,256,dtype=torch.bool,device='cuda'); mv[:,:n]=b['mv']; lg[:,:n]=b['legal']; e=M.Export(m.cuda().float())
        with torch.no_grad(): y=[torch.cat(z).float().cpu().numpy() for z in zip(*[e(f[i:i+64],mv[i:i+64],lg[i:i+64]) for i in range(0,512,64)])]
        np.savez(out+'/reference.npz',**dict(zip(IN,(f.cpu().numpy(),mv.cpu().numpy(),lg.cpu().numpy()))),**dict(zip(OUT,y)))
    class Wrap(torch.nn.Module):   # the engine sends and receives 32-bit numbers; inside, 16-bit
        def __init__(s,n): super().__init__(); s.n=n
        def forward(s,x,mv,lg): return tuple(o.float() for o in s.n(x.half(),mv,lg))
    net=M.Export(m.half().cuda()); [setattr(net.n,q,getattr(net.n,q).float()) for q in ('P','B') if hasattr(net.n,q)]; net=Wrap(net)
    x=torch.zeros(2,64,120,device='cuda'); mv=torch.zeros(2,256,4,dtype=torch.long,device='cuda'); lg=torch.ones(2,256,dtype=torch.bool,device='cuda'); f=out+'/model.onnx'
    with torch.no_grad(): torch.onnx.export(net,(x,mv,lg),f,input_names=IN,output_names=OUT,dynamic_axes={q:{0:'batch'} for q in IN+OUT},opset_version=17,dynamo=False)
    g=onnx.load(f); meta=dict(schema='nextchess-v1',channels=120,max_moves=256,config=dict(width=a.width,blocks=a.blocks,heads=a.heads,ffn=a.ffn,rank=16,adaptive=True,action_values=True,channels=120,body=a.body,vhead=a.vhead,sight=bool(a.sight),loops=a.loops))
    del g.metadata_props[:]
    for k,v in meta.items(): p=g.metadata_props.add(); p.key=k; p.value=json.dumps(v)
    onnx.checker.check_model(g); onnx.save(g,f); print('exported',f,os.path.getsize(f)>>20,'MB')
def check(out):
    import tensorrt as trt; L=trt.Logger(trt.Logger.ERROR); e=trt.Runtime(L).deserialize_cuda_engine(open(out+'/model.trt.engine','rb').read()); c=e.create_execution_context(); Z=np.load(out+'/reference.npz'); cu=ctypes.CDLL(os.environ.get('CUDART','libcudart.so.13')); P=ctypes.c_void_p
    def ok(r): assert r==0,('cuda error',r)
    names=[e.get_tensor_name(i) for i in range(e.num_io_tensors)]; assert names==IN+OUT,names
    st=P(); ok(cu.cudaStreamCreate(ctypes.byref(st))); got={k:[] for k in OUT}; B=8; ty={trt.DataType.FLOAT:np.float32,trt.DataType.INT64:np.int64,trt.DataType.BOOL:np.bool_}; buf={}
    for k in IN+OUT: a=Z[k][:B]; assert ty[e.get_tensor_dtype(k)]==a.dtype,(k,e.get_tensor_dtype(k)); p=P(); ok(cu.cudaMalloc(ctypes.byref(p),ctypes.c_size_t(a.nbytes))); buf[k]=p
    for i in range(0,512,B):
        for k in IN: a=np.ascontiguousarray(Z[k][i:i+B]); ok(cu.cudaMemcpy(buf[k],a.ctypes.data_as(P),ctypes.c_size_t(a.nbytes),1)); c.set_input_shape(k,a.shape); c.set_tensor_address(k,buf[k].value)
        for k in OUT: c.set_tensor_address(k,buf[k].value)
        assert c.execute_async_v3(st.value); ok(cu.cudaStreamSynchronize(st))
        for k in OUT: a=np.zeros(Z[k][:B].shape,np.float32); ok(cu.cudaMemcpy(a.ctypes.data_as(P),buf[k],ctypes.c_size_t(a.nbytes),2)); got[k].append(a)
    got={k:np.concatenate(v) for k,v in got.items()}; lg=Z['legal']
    def soft(x,ax=-1): x=x-x.max(ax,keepdims=True); y=np.exp(x); return y/y.sum(ax,keepdims=True)
    pol=np.abs(soft(got['policy_logits'])-soft(Z['policy_logits'])); val=np.abs(soft(got['wdl_logits'])-soft(Z['wdl_logits'])); act=np.abs(soft(got['action_wdl_logits'])-soft(Z['action_wdl_logits']))[lg]; ok2=[np.isfinite(got[k]).all() for k in OUT]
    same=(got['policy_logits'].argmax(1)==Z['policy_logits'].argmax(1)).mean()
    print(f'512 real positions against PyTorch: move probabilities differ by {pol[lg].mean():.1e} on average, {pol.max():.1e} at most; win/draw/loss {val.mean():.1e}, {val.max():.1e}; per-move values {act.mean():.1e}, {act.max():.1e}; same first move {100*same:.1f}%; all numbers finite: {all(ok2)}')
    sys.exit(not(all(ok2) and pol.max()<.03 and val.max()<.02))
if __name__=='__main__': onnx_(*sys.argv[2:]) if sys.argv[1]=='onnx' else check(sys.argv[2])
