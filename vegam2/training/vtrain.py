import argparse,json,math,os,queue,threading,time,types
import numpy as np,torch
from torch.nn import functional as F
from vmodel import Net
D=os.environ.get('VG_DATA','data/')
from moves import MOVE_BASE
dt=np.dtype([('occ','<u8',8),('pcs','u1',(8,16)),('rep','u1'),('hist','u1'),('stm','u1'),('clock','u1'),('rights','u1',4),('flags','u1'),('n','u1'),('best','u1'),('played','u1'),
 ('best_q','<i2'),('best_d','<i2'),('result_q','<i2'),('result_d','<i2'),('root_q','<i2'),('root_d','<i2'),('orig_q','<i2'),('orig_d','<i2'),('played_q','<i2'),('played_d','<i2'),('plies','<u2'),('visits','<u4'),('pad','<u2'),('mv','<u2',72),('p','<u2',72)]); assert dt.itemsize==520
OFF={k:dt.fields[k][1] for k in dt.names}; MB=torch.tensor(MOVE_BASE).cuda()
SH=torch.arange(8,device='cuda',dtype=torch.uint8); 
def u16(r,o,n=1): return r[:,o:o+2*n:2].int()|(r[:,o+1:o+2*n:2].int()<<8)
def i16(r,k): v=u16(r,OFF[k])[:,0]; v=torch.where(v>32767,v-65536,v); return v.float()/32000,v>-32768
def wdl(q,d): return torch.stack([(1-d+q)/2,d,(1-d-q)/2],-1).clamp(0,1)
def decode(r,M=72):
    """520 packed bytes per position -> every tensor the network needs, entirely on the GPU"""
    B=len(r); bits=((r[:,:64].view(B,8,8,1)>>SH)&1).view(B,8,64); nib=torch.stack([r[:,64:192]&15,r[:,64:192]>>4],-1).view(B,8,32)
    code=torch.gather(nib,2,(bits.long().cumsum(-1)-1).clamp(0,31)); code=(code>>3)*6+(code&7); x=torch.zeros(B,64,120,device='cuda',dtype=torch.half)
    x[:,:,:104]=torch.cat([(F.one_hot(code.long().clamp(0,11),12)*bits[...,None]),((r[:,OFF['rep']][:,None]>>SH)&1)[:,:,None,None].expand(B,8,64,1)],-1).permute(0,2,1,3).reshape(B,64,104).half()
    for j,sq in enumerate((0,7,56,63)): x[:,sq,104+j]=r[:,OFF['rights']+j].half()
    x[:,:,108]=r[:,OFF['stm']][:,None].half(); x[:,:,109]=r[:,OFF['clock']][:,None].half()/100; old,cur=x[:,:,19],x[:,:,6]
    x[:,40:48,110]=((old[:,48:56]==1)&(cur[:,48:56]==0)&(old[:,32:40]==0)&(cur[:,32:40]==1)).half(); x[:,:,111:119]=(bits.any(-1)).half()[:,None]; x[:,:,119]=1
    n=r[:,OFF['n']].long(); ids=u16(r,OFF['mv'],72)[:,:M].long(); p=u16(r,OFF['p'],72)[:,:M].float(); ar=torch.arange(M,device='cuda'); legal=ar<n[:,None]
    m=MB[ids*legal]; ru=torch.arange(B,device='cuda')[:,None]; own=x[:,:,:6]; pawn=own[ru,m[:,:,0],0]!=0; cas=(own[ru,m[:,:,0],5]!=0)&(own[ru,m[:,:,1],3]!=0)
    pr=torch.where((m[:,:,2]==0)&pawn&(m[:,:,1]>=56),1,m[:,:,2]); ca=torch.where(cas,torch.where(m[:,:,1]>m[:,:,0],1,2),0); m=torch.stack([m[:,:,0],m[:,:,1],pr,ca],-1)*legal[...,None]
    p=p*legal; p=p/p.sum(1,keepdim=True); q,_=i16(r,'best_q'); d,_=i16(r,'best_d'); rq,a=i16(r,'result_q'); rd,b=i16(r,'result_d'); pq,c=i16(r,'played_q'); pd,e=i16(r,'played_d'); oq,ov=i16(r,'orig_q')
    act=torch.zeros(B,M,3,device='cuda'); av=torch.zeros(B,M,device='cuda'); i=torch.arange(B,device='cuda')
    for k,w,ok in (('played',wdl(pq,pd),c&e),('best',wdl(q,d),c|True)):
        s=r[:,OFF[k]].long(); ok=ok&(s<M); s=s.clamp(max=M-1); act[i,s]=torch.where(ok[:,None],w,act[i,s]); av[i,s]=torch.where(ok,1.,av[i,s])   # no boolean selection: that would make the CPU wait for the GPU
    return dict(f=x,mv=m,legal=legal,p=p,v=wdl(q,d),q=q,o=wdl(rq,rd),ov=(a&b&((r[:,OFF['flags']]&16)==0)).float(),act=act,av=av,orig=oq,origv=ov)
def losses(out,b):
    lp,v,a,e,o=out; pol=-(b['p']*F.log_softmax(lp,-1).masked_fill(~b['legal'],0)).sum(-1); ent=-(b['p']*b['p'].clamp_min(1e-9).log()).sum(-1)
    val=-(b['v']*F.log_softmax(v,-1)).sum(-1); act=(-(b['act']*F.log_softmax(a,-1)).sum(-1)*b['av']).sum()/b['av'].sum(); res=(-(b['o']*F.log_softmax(o,-1)).sum(-1)*b['ov']).sum()/b['ov'].sum()
    w=torch.softmax(v,-1); q=w[:,0]-w[:,2]; miss=(q.detach()-b['q']).abs(); er=(F.softplus(e[:,0])-miss).square()
    return pol.mean()+val.mean()+.5*act+.25*res+er.mean(),dict(kl=(pol-ent),ce=val,qe=(q-b['q'])**2,top1=(lp.argmax(-1)==b['p'].argmax(-1)).float(),err=F.softplus(e[:,0]),miss=miss,act=act)

class Muon(torch.optim.Optimizer):
    """Orthogonalised momentum for the hidden matrices (Newton-Schulz iteration)."""
    def __init__(s,ps,lr,mom=.95,wd=.01): super().__init__(ps,dict(lr=lr,mom=mom,wd=wd))
    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            by={}
            for p in g['params']:
                if p.grad is None: continue
                st=s.state[p]; m=st.setdefault('m',torch.zeros_like(p)); m.lerp_(p.grad,1-g['mom']); by.setdefault(tuple(p.shape),[]).append((p,p.grad.lerp(m,g['mom'])))
            for sh,L in by.items():
                X=torch.stack([u for _,u in L]).float(); t=sh[0]>sh[1]; X=X.transpose(1,2) if t else X; X=X/(X.flatten(1).norm(dim=1)[:,None,None]+1e-7)
                for _ in range(5): Y=X@X.transpose(1,2); X=3.4445*X+(-4.7750*Y+2.0315*Y@Y)@X
                X=X.transpose(1,2) if t else X
                for (p,_),u in zip(L,X): p.mul_(1-g['lr']*g['wd']); p.add_(u,alpha=-g['lr']*max(1,sh[0]/sh[1])**.5)

@torch.no_grad()
def validate(net,V,a,n=196608,loops=None):
    T={}; E=[];Ms=[];O=[]
    n=min(n,len(V)//2048*2048)
    for i in range(0,n,2048):
        b=decode(torch.from_numpy(V[i:i+2048]).cuda())
        with torch.autocast('cuda',torch.bfloat16 if a.bf16 else torch.float16): out=net(b['f'],b['mv'],b['legal'],loops)
        _,m=losses(out,b)
        for k in('kl','ce','qe','top1'): T[k]=T.get(k,0)+m[k].double().sum()
        E.append(m['err']);Ms.append(m['miss']);O.append((b['orig']-b['q']).abs())
    r=lambda x:x.argsort().argsort().double(); c=lambda x,y:torch.corrcoef(torch.stack([r(x),r(y)]))[0,1].item(); E,Ms,O=map(torch.cat,(E,Ms,O))
    return {**{k:round((v/n).item(),5) for k,v in T.items()},'err_rank_corr':round(c(E,Ms),3),'err_vs_search_change':round(c(E,O),3)}
def main():
    p=argparse.ArgumentParser(); A=p.add_argument; A('--name',required=True); A('--width',type=int,default=192); A('--heads',type=int,default=6); A('--ffn',type=int,default=288); A('--blocks',type=int,default=6); A('--loops',type=int,default=1)
    A('--body',default='old'); A('--vhead',default='mean'); A('--sight',action='store_true'); A('--edges',type=int,default=8); A('--opt',default='adamw'); A('--lr',type=float,default=6e-4); A('--mlr',type=float,default=.02); A('--positions',type=float,default=10e6); A('--batch',type=int,default=1024); A('--seed',type=int,default=1); A('--bench',type=int,default=0); A('--bf16',type=int,default=1); A('--compile',type=int,default=1)
    a=p.parse_args(); a.export=False; torch.manual_seed(a.seed); torch.set_float32_matmul_precision('high'); net=Net(a).cuda(); np_=sum(x.numel() for x in net.parameters()); steps=a.bench or int(a.positions//a.batch)
    hid=[q for n,q in net.blocks.named_parameters() if q.ndim==2 and min(q.shape)>=64 and 'edge' not in n] if a.opt=='muon' else []; ids={id(q) for q in hid}; rest=[q for q in net.parameters() if id(q) not in ids]
    opts=[torch.optim.AdamW([dict(params=[q for q in rest if q.ndim>1],weight_decay=.01),dict(params=[q for q in rest if q.ndim<2],weight_decay=0)],lr=a.lr,fused=True)]+([Muon(hid,a.mlr)] if hid else [])
    for o in opts:
        for g in o.param_groups: g['base']=g['lr']
    ema=[q.detach().clone() for q in net.parameters()]; Q=queue.Queue(8)
    def load():
        rng=np.random.default_rng(a.seed); done=0
        while done<steps:
            for g in np.array_split(rng.permutation(8),4):
                R=np.concatenate([np.fromfile(D+f'train_{i}.bin',np.uint8).reshape(-1,520) for i in (g[:1] if a.bench else g)]); o=rng.permutation(len(R))
                for i in range(0,len(o)-a.batch+1,a.batch):
                    if done>=steps: return
                    Q.put(torch.from_numpy(R[np.sort(o[i:i+a.batch])]).pin_memory()); done+=1
                del R
    threading.Thread(target=load,daemon=True).start(); V=np.fromfile(D+'val.bin',np.uint8).reshape(-1,520); V=V[np.random.default_rng(3).permutation(len(V))]; fn=torch.compile(net) if a.compile else net; log=[]; run=torch.zeros(3,device='cuda'); t0=None; every=a.loops>1
    for i in range(steps):
        b=decode(Q.get().cuda(non_blocking=True))
        if i in(0,60): torch.cuda.synchronize(); t0=time.time(); i0=i
        f=min(1,(i+1)/400)*(.02+.98*.5*(1+math.cos(math.pi*i/steps)))
        for o in opts:
            for g in o.param_groups: g['lr']=g['base']*f
        with torch.autocast('cuda',torch.bfloat16): out=fn(b['f'],b['mv'],b['legal'],None,every)
        if every: ls=[losses(x,b) for x in out]; w=[k+1. for k in range(len(ls))]; l=sum(x*y[0] for x,y in zip(w,ls))/sum(w); m=ls[-1][1]
        else: l,m=losses(out,b)
        for o in opts: o.zero_grad(set_to_none=True)
        l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        for o in opts: o.step()
        torch._foreach_lerp_(ema,list(net.parameters()),1-min(.999,(1+i)/(10+i))); run+=torch.stack([m['kl'].detach().mean(),m['ce'].detach().mean(),m['qe'].detach().mean()])
        if (i+1)%1000==0 or i+1==steps: k=(i%1000)+1; torch.cuda.synchronize(); r=dict(step=i+1,kl=round(run[0].item()/k,4),ce=round(run[1].item()/k,4),qe=round(run[2].item()/k,5),pos_s=round((i+1-i0)*a.batch/(time.time()-t0))); run.zero_(); log.append(r); print(json.dumps(r),flush=True)
    print('peak MB',torch.cuda.max_memory_allocated()>>20,'params',np_)
    if a.bench: return
    with torch.no_grad(): torch._foreach_copy_(list(net.parameters()),ema)
    fin=validate(net,V,a); ex={}
    if a.loops>1: ex={f'loops{k}':validate(net,V,a,loops=k) for k in range(1,a.loops+3)}
    torch.save(dict(args=vars(a),model=net.state_dict()),f'nets/{a.name}.tmp'); os.rename(f'nets/{a.name}.tmp',f'nets/{a.name}.pt'); json.dump(dict(args=vars(a),params=np_,final=fin,loops=ex,log=log),open(f'nets/{a.name}.json','w'),indent=1); print('FINAL',a.name,json.dumps(fin),json.dumps(ex))
if __name__=='__main__': main()
