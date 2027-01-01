"""variants.py NET.pt OUT.onnx FLAGS : VEGAM 2 written for the card in different ways that are mathematically the same.
flags (comma separated): soft16 (softmax in 16 bit), rms16 (norms in 16 bit, scaled), m128 (room for 128 moves instead of 256), i32 (moves as 32-bit numbers), noact (no per-move values), base"""
import sys,os,types,math,torch
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H+'/../training'); import vmodel as M
net,out,fl=sys.argv[1:4]; fl=set(fl.split(',')); c=torch.load(net,map_location='cpu',weights_only=True); a=types.SimpleNamespace(**c['args']); a.export=True; a.sight_once=True; m=M.Net(a); m.load_state_dict(c['model'])
if 'rms16' in fl:
    def rms(s,x): y=x*(1/16); return y*torch.rsqrt(y.square().mean(-1,keepdim=True)+1e-4/256)*s.g
    M.RMS.forward=rms
if 'soft16' in fl:
    F=torch.nn.functional; src=open(M.__file__).read(); i="if s.a.export: at=torch.softmax((torch.matmul(q,k.transpose(-1,-2))/math.sqrt(s.d)+B).float(),-1).to(v.dtype); y=torch.matmul(at,v)"; assert src.count(i)==1
    import importlib.util; src=src.replace(i,"if s.a.export: at=torch.softmax(torch.matmul(q*(1/math.sqrt(s.d)),k.transpose(-1,-2))+B,-1); y=torch.matmul(at,v)"); R=M.RMS.forward; exec(compile(src,M.__file__,'exec'),M.__dict__); M.RMS.forward=R if 'rms16' in fl else M.RMS.forward; m=M.Net(a); m.load_state_dict(c['model'])
# parts left out, only to see what they cost (not the same network any more)
if 'nosight' in fl: a.sight=False
if 'nogate' in fl:
    class Z(torch.nn.Module):
        def forward(s,z): return torch.ones(z.shape[0],a.heads*16,device=z.device,dtype=z.dtype)
    class Y(torch.nn.Module):
        def forward(s,z): return z[:,:,:8]
    for b in m.blocks: b.gate=Z(); b.comp=Y()
if 'nobias' in fl:
    import importlib; src=open(M.__file__).read(); i="g=s.gate(s.comp(z).flatten(1)).reshape(b,s.h,1,s.r); B=s.bias[None]+torch.matmul(s.L[None]*g,s.R.transpose(-1,-2)[None])"; assert src.count(i)==1; exec(compile(src.replace(i,"B=s.bias[None]"),M.__file__,'exec'),M.__dict__); m=M.Net(a); m.load_state_dict(c['model'],strict=False)
if 'nohead' in fl: m.heads=lambda x,mv,lg:(x[:,:,0].repeat(1,4)[:,:K].float(),x[:,0,:3].float(),None,x[:,0,:1].float(),None)
# the same mathematics, arranged differently: fold = the changing low-rank pattern becomes 16 more numbers per query and key; once = the fixed tables are added to the vision table one time for all blocks;
# own = every block makes its own vision table right before use; grp = attention in groups of (positions x heads)
if fl&{'fold','once','own','grp'}:
    F=torch.nn.functional; import math as ma
    def block(s,x,E,mod=None):
        b=x.shape[0]; z=s.n1(x); d=s.d; qkv=s.qkv(z).reshape(b,64,3*s.h,d).permute(0,2,1,3); q,k,v=qkv[:,:s.h],qkv[:,s.h:2*s.h],qkv[:,2*s.h:]
        g=s.gate(s.comp(z).flatten(1)).reshape(b,s.h,1,s.r); q=q*(1/ma.sqrt(d))
        if 'fold' in fl: S=torch.matmul(torch.cat([q,s.L[None]*g],-1),torch.cat([k,s.R[None].expand(b,-1,-1,-1)],-1).transpose(-1,-2))
        else: S=torch.matmul(q,k.transpose(-1,-2))+torch.matmul(s.L[None]*g,s.R.transpose(-1,-2)[None])
        if 'own' in fl: E=F.conv2d(E,s.edge.to(E.dtype)[:,:,None,None],s.bias.mean((1,2))*0) if 0 else F.conv2d(E,s.edge.to(E.dtype)[:,:,None,None])
        S=S+E if 'once' in fl else S+E+s.bias[None]
        y=torch.matmul(torch.softmax(S.float() if 'f32' in fl else S,-1).to(v.dtype),v); x=x+s.out(y.transpose(1,2).reshape(b,64,-1)); z=s.n2(x); u,w=s.f1(z).chunk(2,-1); return x+s.f2(F.silu(u)*w)
    def fwd(s,f,mv,legal,loops=None,every=False):
        x=s.input(f.to(s.input.weight.dtype))+s.pos; E=s.edges(f).to(x.dtype).permute(0,3,1,2)
        if 'own' in fl: Z=[E]*len(s.blocks)
        else:
            Z=F.conv2d(E,torch.cat([b.edge for b in s.blocks]).to(E.dtype)[:,:,None,None])
            if 'once' in fl: Z=Z+torch.cat([b.bias for b in s.blocks])[None].to(E.dtype)
            Z=Z.chunk(len(s.blocks),1)
        for b,z in zip(s.blocks,Z): x=block(b,x,z)
        return s.heads(x,mv,legal)
    m.forward=types.MethodType(fwd,m); M.Net.forward=fwd
# padN: the narrow step (384 -> 8 numbers per square) computes N columns, of which 8 are used; conv8: the same step as a convolution; flat: as one product over all squares of the batch
pad=[int(q[3:]) for q in fl if q.startswith('pad')]
if pad or 'conv8' in fl or 'flat' in fl:
    class Comp(torch.nn.Module):
        def __init__(s,o):
            super().__init__(); s.b=torch.nn.Parameter(o.bias.data.clone()); W=o.weight.data
            if pad: W=torch.cat([W,torch.randn(pad[0]-8,W.shape[1],device=W.device,dtype=W.dtype)*1e-3])
            s.W=torch.nn.Parameter(W.clone() if 'conv8' in fl else W.t().contiguous().clone())
        def forward(s,z):
            if 'conv8' in fl: return torch.nn.functional.conv2d(z.transpose(1,2)[:,:,:,None],s.W[:,:,None,None]).squeeze(-1).transpose(1,2)+s.b
            if 'flat' in fl: return (torch.matmul(z.reshape(-1,384),s.W)[:,:8]+s.b).reshape(-1,64,8)
            return torch.matmul(z,s.W)[:,:,:8]+s.b
    for b in m.blocks: b.comp=Comp(b.comp)
# att = the whole attention step as one custom card step (native/vegam_attention.cu)
OPS={}
if 'att' in fl:
    F=torch.nn.functional; OPS=dict(custom_opsets={'nextchess':1},autograd_inlining=False)
    class Att(torch.autograd.Function):
        @staticmethod
        def forward(c,x,r,wf,wh): return x[:,:,:384]*1
        @staticmethod
        def symbolic(g,x,r,wf,wh): return g.op('nextchess::VegamAttention',x,r,wf,wh,plugin_namespace_s='nextchess',plugin_version_s='1').setType(x.type().with_sizes([None,64,384]))
    class Sight(torch.autograd.Function):
        @staticmethod
        def forward(c,f): return f.new_zeros(f.shape[0],64,64)
        @staticmethod
        def symbolic(g,f): return g.op('nextchess::VegamSight',f,plugin_namespace_s='nextchess',plugin_version_s='1').setType(f.type().with_sizes([None,64,64]))
    for b in m.blocks:
        t=torch.zeros(a.heads,256); [t.__setitem__((slice(None),c),t[:,c]+b.edge.data[:,e]) for c in range(256) for e in range(8) if c>>e&1]
        g1,g2=b.gate[0],b.gate[2]; b.wf=torch.nn.Parameter(torch.cat([v.flatten() for v in (b.comp.bias.data,g1.bias.data,g2.bias.data,t)])); b.wh=torch.nn.Parameter(torch.cat([v.data.flatten() for v in (b.L,b.R,b.bias,g1.weight.t(),g2.weight.t())]))
        b.W=torch.nn.Parameter(torch.cat([b.qkv.weight.data,b.comp.weight.data,torch.zeros(8,384)]).t().contiguous())
    m.register_buffer('two',2.**torch.arange(8),False)
    def block(s,x,r): y=Att.apply(torch.matmul(s.n1(x),s.W),r,s.wf,s.wh); x=x+s.out(y); u,w=s.f1(s.n2(x)).chunk(2,-1); return x+s.f2(F.silu(u)*w)
    def fwd(s,f,mv,legal,loops=None,every=False):
        x=s.input(f.to(s.input.weight.dtype))+s.pos; r=Sight.apply(f) if 'see' in fl else torch.matmul(s.edges(f).to(x.dtype),s.two.to(x.dtype))+1024
        for b in s.blocks: x=block(b,x,r)
        return s.heads(x,mv,legal)
    M.Net.forward=fwd
K=128 if 'm128' in fl else 256
class Wrap(torch.nn.Module):
    def __init__(s,n): super().__init__(); s.n=n
    def forward(s,x,mv,lg):
        p,v,q,e,o=s.n(x.half(),mv.long(),lg); z=(p,v) if 'noact' in fl or 'nohead' in fl else (p,v,q,torch.cat([e,e*0],1),o); return tuple(y.float() for y in z)
n=m.half().cuda(); [setattr(n,q,getattr(n,q).float()) for q in ('P','B') if hasattr(n,q)]; [setattr(b,'wf',torch.nn.Parameter(b.wf.float())) for b in n.blocks if hasattr(b,'wf')]; w=Wrap(n); x=torch.zeros(2,64,120,device='cuda'); mv=torch.zeros(2,K,4,dtype=torch.int32 if 'i32' in fl else torch.long,device='cuda'); lg=torch.ones(2,K,dtype=torch.bool,device='cuda')
IN=['features','moves','legal']; O=['policy_logits','wdl_logits','action_wdl_logits','duration_params','outcome_logits'][:2 if 'noact' in fl or 'nohead' in fl else 5]
with torch.no_grad(): torch.onnx.export(w,(x,mv,lg),out,input_names=IN,output_names=O,dynamic_axes={q:{0:'batch'} for q in IN+O},opset_version=17,dynamo=False,**OPS)
