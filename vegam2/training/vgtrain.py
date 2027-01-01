"""VEGAM 2 trainer: fresh positions only, one stream, can be stopped and continued.
  vgtrain.py --data DIR --out DIR --name NAME (--total POSITIONS | --hours H) [--lr 6e-4 --mlr .02 ...]
--hours: the first steps measure the real speed, then the run's length is fixed so the learning rate finishes its decay in time.
Shards are deleted after use unless --keep. OUT/NAME.state.pt continues a run; OUT/NAME.pt holds the averaged weights."""
import argparse,glob,json,math,os,signal,sys,threading,time,types,queue
import numpy as np,torch
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import vtrain as T; from vmodel import Net
class Stream:
    def __init__(s,d,B,window,seed,keep):
        s.d,s.B,s.w,s.keep=d,B,window,keep; s.rng=np.random.default_rng(seed); s.Q=queue.Queue(64); s.stop=False; s.used=set(); s.wait=0.; s.shards=0; s.err=None; threading.Thread(target=s.run,daemon=True).start()
    def run(s):
        try:
            rest=None
            while not s.stop:
                look=lambda:sorted(f for f in glob.glob(s.d+'/s*.bin') if f not in s.used); end=os.path.exists(s.d+'/END'); f=look()
                while len(f)<s.w and not end and not s.stop: time.sleep(.3); end=os.path.exists(s.d+'/END'); f=look()
                f=f[:s.w]
                if not f: break
                R=np.concatenate(([rest] if rest is not None else [])+[np.fromfile(x,np.uint8).reshape(-1,520) for x in f])
                for x in f: s.used.add(x); s.shards+=1; s.keep or os.remove(x)
                o=s.rng.permutation(len(R)); m=len(o)//s.B*s.B
                for i in range(0,m,s.B): s.put(torch.from_numpy(R[np.sort(o[i:i+s.B])]).pin_memory())
                rest=R[o[m:]].copy()
        except BaseException as e: s.err=e
        s.put(None)
    def put(s,x):
        while not s.stop:
            try: return s.Q.put(x,timeout=.5)
            except queue.Full: pass
    def next(s):
        t=time.time(); x=s.Q.get(); s.wait+=time.time()-t
        if x is None and s.err: raise s.err
        return x if x is None else x.cuda(non_blocking=True)
def main():
    p=argparse.ArgumentParser(); A=p.add_argument; A('--data',required=True); A('--out',required=True); A('--name',required=True); A('--total',type=float,default=0); A('--hours',type=float,default=0); A('--stop',type=float,default=0); A('--batch',type=int,default=1024); A('--lr',type=float,default=6e-4); A('--mlr',type=float,default=.02); A('--seed',type=int,default=1)
    A('--width',type=int,default=384); A('--heads',type=int,default=12); A('--ffn',type=int,default=576); A('--blocks',type=int,default=8); A('--loops',type=int,default=1); A('--window',type=int,default=6); A('--keep',action='store_true'); A('--save-min',type=float,default=15); A('--max-hours',type=float,default=0); A('--report',type=int,default=1000); A('--measure',type=int,default=400); A('--val',default=''); A('--no-compile',action='store_true'); a=p.parse_args()
    assert (a.total>0)!=(a.hours>0),'give --total or --hours'; os.makedirs(a.out,exist_ok=True); torch.set_float32_matmul_precision('high'); base=f'{a.out}/{a.name}'; say=lambda **k:(print(json.dumps(k),flush=True),open(base+'.jsonl','a').write(json.dumps(k)+'\n'))
    na=dict(width=a.width,heads=a.heads,ffn=a.ffn,blocks=a.blocks,loops=a.loops,edges=8,body='new',vhead='flat',sight=True,sight_once=True,export=False,bf16=1); cfg=dict(net=na,batch=a.batch,lr=a.lr,mlr=a.mlr,seed=a.seed)
    torch.manual_seed(a.seed); net=Net(types.SimpleNamespace(**na)).cuda(); hid=[q for n,q in net.blocks.named_parameters() if q.ndim==2 and min(q.shape)>=64 and 'edge' not in n]; ids={id(q) for q in hid}; rest=[q for q in net.parameters() if id(q) not in ids]
    opts=[torch.optim.AdamW([dict(params=[q for q in rest if q.ndim>1],weight_decay=.01),dict(params=[q for q in rest if q.ndim<2],weight_decay=0)],lr=a.lr,fused=True),T.Muon(hid,a.mlr)]; pars=list(net.parameters()); ema=[q.detach().clone() for q in pars]; i=0; steps=int(a.total//a.batch); sp=base+'.state.pt'
    if os.path.exists(sp):
        S=torch.load(sp,map_location='cuda',weights_only=True); assert S['cfg']==cfg,'the saved run used other settings'; assert not a.total or S['steps']==steps,'the saved run has another length'; net.load_state_dict(S['net']); 'opts' in S and [o.load_state_dict(x) for o,x in zip(opts,S['opts'])]; torch._foreach_copy_(ema,S['ema']); i,steps=S['i'],S['steps']; del S; say(resumed_at=i*a.batch,total=steps*a.batch)
    for o,l in zip(opts,(a.lr,a.mlr)):
        for g in o.param_groups: g['base']=l
    def save(): torch.save(dict(cfg=cfg,i=i,steps=steps,net=net.state_dict(),opts=[o.state_dict() for o in opts],ema=ema),sp+'.tmp'); os.replace(sp+'.tmp',sp)
    halt=[False]; [signal.signal(s,lambda *_:halt.__setitem__(0,True)) for s in(signal.SIGTERM,signal.SIGINT)]
    fn=net if a.no_compile else torch.compile(net); S=Stream(a.data,a.batch,a.window,a.seed*1000+i,a.keep); run=torch.zeros(4,device='cuda'); c=0; t0=tl=ts=time.time(); tm=None; every=a.loops>1; vf=lambda:a.val or a.data+'/val.bin'
    def check():
        if not os.path.exists(vf()): return None
        V=np.fromfile(vf(),np.uint8).reshape(-1,520)
        if len(V)<2048: return 'validation file too small'
        cur=[q.detach().clone() for q in pars]
        with torch.no_grad(): torch._foreach_copy_(pars,ema); r=T.validate(net,V,types.SimpleNamespace(**na)); torch._foreach_copy_(pars,cur)
        return r
    while (steps==0 or i<steps) and not (a.stop and i*a.batch>=a.stop) and not halt[0]:
        x=S.next()
        if x is None: say(note='the data ended early',positions=i*a.batch); break
        b=T.decode(x); k=i-i0 if tm else 0
        if tm is None: torch.cuda.synchronize(); tm=time.time(); i0=i
        if not steps and i-i0==50: torch.cuda.synchronize(); tm=time.time(); S.wait=0.   # compiling and warming up do not count
        if not steps and i-i0==a.measure:
            torch.cuda.synchronize(); d=time.time()-tm; v=(a.measure-50)*a.batch/d; steps=i+int(v*(3600*a.hours-(time.time()-t0))/a.batch); say(measured_speed=round(v),waiting='%.0f%%'%(100*S.wait/d),total=steps*a.batch)
        f=min(1,(i+1)/400)*(.02+.98*.5*(1+math.cos(math.pi*i/steps)) if steps else 1.)
        for o in opts:
            for g in o.param_groups: g['lr']=g['base']*f
        with torch.autocast('cuda',torch.bfloat16): out=fn(b['f'],b['mv'],b['legal'],None,every)
        if every: ls=[T.losses(y,b) for y in out]; l=sum((j+1)*y[0] for j,y in enumerate(ls))/sum(range(1,len(ls)+1)); m=ls[-1][1]
        else: l,m=T.losses(out,b)
        for o in opts: o.zero_grad(set_to_none=True)
        l.backward(); torch.nn.utils.clip_grad_norm_(pars,1.)
        for o in opts: o.step()
        torch._foreach_lerp_(ema,pars,1-min(.9995,(1+i)/(10+i))); run+=torch.stack([l.detach(),m['kl'].detach().mean(),m['ce'].detach().mean(),m['top1'].mean()]); i+=1; c+=1
        if c==a.report or i==steps:
            v=[y/c for y in run.tolist()]; n=time.time(); assert math.isfinite(v[0]),'training diverged'; say(positions=i*a.batch,of=steps*a.batch,per_s=round(c*a.batch/(n-tl)),waiting='%.0f%%'%(100*S.wait/(n-tl)),shards=S.shards,lr=round(f,4),policy_error=round(v[1],4),value_ce=round(v[2],4),top1=round(v[3],4)); run.zero_(); c=0; tl=n; S.wait=0.
        if time.time()-ts>60*a.save_min: save(); say(checkpoint=i*a.batch,val=check()); ts=tl=time.time(); S.wait=0.
        if a.max_hours and time.time()-t0>3600*a.max_hours: say(note='time limit'); break
    # same file layout as the pilots, so vplay, vsearch and the export read it
    S.stop=True; save(); r=check(); torch.save(dict(args={**na,'name':a.name},model={n:e.cpu() for (n,_),e in zip(net.named_parameters(),ema)},positions=i*a.batch),base+'.pt.tmp'); os.replace(base+'.pt.tmp',base+'.pt'); say(finished=i==steps,positions=i*a.batch,hours=round((time.time()-t0)/3600,3),val=r)
if __name__=='__main__': main()
