"""VEGAM pilot networks. Same inputs and outputs as the current engine, so every pilot can be exported and played."""
import math,os,sys
import numpy as np,torch
from torch import nn
from torch.nn import functional as F

def geometry():
    """pseudo[p][from][to] for own P,N,B,R,Q,K then the opponent's; between[from][to] = squares strictly between on a line."""
    P=np.zeros((12,64,64),np.float32); B=np.zeros((64,64,64),np.float32); S=np.zeros((64,64),np.float32)
    for s in range(64):
        r,f=divmod(s,8)
        for t in range(64):
            R,G=divmod(t,8); dr,df=R-r,G-f
            if s==t: continue
            kn=sorted((abs(dr),abs(df)))==[1,2]; k=max(abs(dr),abs(df))==1; di=abs(dr)==abs(df); st=dr==0 or df==0
            for c in range(2):
                o=c*6; P[o,s,t]=abs(df)==1 and dr==(1 if c==0 else -1); P[o+1,s,t]=kn; P[o+2,s,t]=di; P[o+3,s,t]=st; P[o+4,s,t]=di or st; P[o+5,s,t]=k
            if di or st:
                S[s,t]=1; a,b=np.sign(dr),np.sign(df); x,y=r+a,f+b
                while (x,y)!=(R,G): B[s,t,x*8+y]=1; x+=a; y+=b
    return torch.tensor(P),torch.tensor(B),torch.tensor(S)

class RMS(nn.Module):
    def __init__(s,d): super().__init__(); s.g=nn.Parameter(torch.ones(d))
    def forward(s,x): return x*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6).to(x.dtype)*s.g

class Block(nn.Module):
    def __init__(s,a):
        super().__init__(); w,h=a.width,a.heads; s.a=a; s.h=h; s.d=w//h; N=RMS if a.body=='new' else nn.LayerNorm
        s.n1,s.n2=N(w),N(w); s.qkv=nn.Linear(w,3*w,bias=False); s.out=nn.Linear(w,w,bias=False)
        if a.body=='new': m=int(a.ffn*2/3/8)*8; s.f1=nn.Linear(w,2*m,bias=False); s.f2=nn.Linear(m,w,bias=False)
        else: s.f1=nn.Linear(w,a.ffn); s.f2=nn.Linear(a.ffn,w)
        s.bias=nn.Parameter(torch.zeros(h,64,64)); r=16; s.r=r
        s.comp=nn.Linear(w,8); s.gate=nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Linear(128,h*r),nn.Tanh()); s.L=nn.Parameter(torch.randn(h,64,r)*.02); s.R=nn.Parameter(torch.randn(h,64,r)*.02)
        if a.sight: s.edge=nn.Parameter(torch.zeros(h,a.edges))
        if a.body=='new': nn.init.zeros_(s.out.weight); nn.init.zeros_(s.f2.weight)
    def forward(s,x,E,mod=None):
        b=x.shape[0]; z=s.n1(x); 
        if mod is not None: z=z*(1+mod[0])
        q,k,v=s.qkv(z).reshape(b,64,3,s.h,s.d).permute(2,0,3,1,4).unbind(0)
        g=s.gate(s.comp(z).flatten(1)).reshape(b,s.h,1,s.r); B=s.bias[None]+torch.matmul(s.L[None]*g,s.R.transpose(-1,-2)[None])
        if E is not None: B=B+(E if E.shape[1]==s.h and getattr(s.a,'sight_once',False) else torch.matmul(E,s.edge.t().to(E.dtype)).permute(0,3,1,2))
        if s.a.export: at=torch.softmax((torch.matmul(q,k.transpose(-1,-2))/math.sqrt(s.d)+B).float(),-1).to(v.dtype); y=torch.matmul(at,v)
        else: y=F.scaled_dot_product_attention(q,k,v,attn_mask=B.to(q.dtype))
        x=x+s.out(y.transpose(1,2).reshape(b,64,-1)); z=s.n2(x)
        if mod is not None: z=z*(1+mod[1])
        if s.a.body=='new': u,w=s.f1(z).chunk(2,-1); return x+s.f2(F.silu(u)*w)
        return x+s.f2(F.gelu(s.f1(z)))

class Net(nn.Module):
    def __init__(s,a):
        super().__init__(); s.a=a; w=a.width; s.input=nn.Linear(120,w); s.pos=nn.Parameter(torch.randn(1,64,w)*.02); s.blocks=nn.ModuleList(Block(a) for _ in range(a.blocks)); s.norm=(RMS if a.body=='new' else nn.LayerNorm)(w)
        if a.loops>1: s.lmod=nn.Parameter(torch.zeros(a.loops,2,1,1,w))
        if a.sight: P,B,S=geometry(); s.register_buffer('P',P,False); s.register_buffer('B',B.reshape(4096,64),False); s.register_buffer('S',S,False)
        if a.vhead=='flat': s.vp=nn.Linear(w,32); s.glob=nn.Sequential(nn.Linear(2048,128),nn.GELU())
        else: s.glob=nn.Sequential(nn.Linear(w,128),nn.GELU())
        s.state=nn.Linear(128,3); s.outcome=nn.Linear(128,3); s.err=nn.Linear(128,1)
        s.src=nn.Linear(w,64); s.dst=nn.Linear(w,64); s.ctx=nn.Linear(128,64); s.prom=nn.Embedding(5,64); s.cas=nn.Embedding(3,64); s.joint=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,4))
    def edges(s,f):
        """8 exact relations per ordered pair of squares: sees / sees through one blocker, for each side, in both directions."""
        pc=f[:,:,:12].float(); occ=pc.sum(-1).clamp(max=1); bl=torch.matmul(occ,s.B.t()).view(-1,64,64); clear=(bl<.5).float(); one=((bl>.5)&(bl<1.5)).float()
        out=[]
        for c in (0,6):
            step=torch.einsum('bfp,pft->bft',torch.cat([pc[:,:,c:c+2],pc[:,:,c+5:c+6]],-1),torch.cat([s.P[c:c+2],s.P[c+5:c+6]])); sl=torch.einsum('bfp,pft->bft',pc[:,:,c+2:c+5],s.P[c+2:c+5])
            out+=[step+sl*clear,sl*one]
        e=torch.stack(out,-1); occd=occ[:,None,:,None]; e=torch.cat([e,e*occd],-1) if s.a.edges==16 else e
        return torch.cat([e,e.transpose(1,2)],-1)
    def heads(s,x,mv,legal):
        x=s.norm(x); c=s.glob(s.vp(x).flatten(1) if s.a.vhead=='flat' else x.mean(1))
        a=torch.gather(s.src(x),1,mv[:,:,0,None].expand(-1,-1,64)); b=torch.gather(s.dst(x),1,mv[:,:,1,None].expand(-1,-1,64))
        j=s.joint(F.gelu(a+b+a*b/8+s.ctx(c)[:,None]+s.prom(mv[:,:,2])+s.cas(mv[:,:,3])))
        return j[:,:,0].float().masked_fill(~legal,-1e9),s.state(c).float(),j[:,:,1:].float(),s.err(c).float(),s.outcome(c).float()
    def forward(s,f,mv,legal,loops=None,every=False):
        x=s.input(f.to(s.input.weight.dtype))+s.pos; E=s.edges(f).to(x.dtype) if s.a.sight else None; outs=[]
        # same mathematics, one step for all blocks instead of one per block (for fast inference)
        Z=F.conv2d(E.permute(0,3,1,2),torch.cat([b.edge for b in s.blocks]).to(E.dtype)[:,:,None,None]).chunk(len(s.blocks),1) if E is not None and getattr(s.a,'sight_once',False) else None
        for i in range(loops or s.a.loops):
            m=s.lmod[min(i,s.a.loops-1)] if s.a.loops>1 else None
            for j,b in enumerate(s.blocks): x=b(x,Z[j] if Z else E,m)
            if every: outs.append(s.heads(x,mv,legal))
        return outs if every else s.heads(x,mv,legal)
class Export(nn.Module):
    """Engine contract: policy, WDL, move WDL, duration (unused, constant), outcome."""
    def __init__(s,n): super().__init__(); s.n=n
    def forward(s,features,moves,legal):
        p,v,q,e,o=s.n(features,moves,legal); return p,v,q,torch.cat([e*0+3,e*0],1),o
