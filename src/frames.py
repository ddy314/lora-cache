"""Per-head affine coordinates. Matrices act on rows on the right."""
from dataclasses import dataclass
import torch


def fit(mom, rank=8, lam=.05, cap=.65, center=True, kind='rrr'):
    """Fit Y = X + X D + b with optional reduced rank and a safe inverse."""
    sx, sy, xx, xy, yy = (mom[k].double() for k in ('x','y','xx','xy','yy'))
    if center:
        xx=xx-sx.mT@sx
        xy=xy-sx.mT@sy
        yy=yy-sy.mT@sy
    eye=torch.eye(xx.shape[-1],dtype=xx.dtype,device=xx.device)
    reg=lam*xx.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True).unsqueeze(-1)
    l=torch.linalg.cholesky(xx+reg*eye)
    c=torch.linalg.solve_triangular(l,xy-xx,upper=False)
    u,s,v=torch.linalg.svd(c,full_matrices=False)
    if kind=='naive':
        u,_,_=torch.linalg.svd(torch.linalg.solve_triangular(l.mT,c,upper=True),full_matrices=False)
        full=torch.linalg.solve_triangular(l.mT,c,upper=True)
        z=u[...,:,:rank]
        delta=z@(z.mT@full)
    elif kind=='orthogonal':
        u,_,v=torch.linalg.svd(xy+reg*eye,full_matrices=False)
        delta=u@v-eye
    elif kind=='rrr':
        low=(u[...,:,:rank]*s[...,:rank].unsqueeze(-2))@v[...,:rank,:]
        delta=torch.linalg.solve_triangular(l.mT,low,upper=True)
    elif kind=='complex':
        # Project onto independent scale-rotation blocks in the split-half RoPE layout.
        d=xx.shape[-1]//2
        a=xy.diagonal(dim1=-2,dim2=-1)
        b=(xy[...,:d,d:]-xy[...,d:,:d]).diagonal(dim1=-2,dim2=-1)
        diag=xx.diagonal(dim1=-2,dim2=-1)
        den=diag[...,:d]+diag[...,d:]+2*reg.squeeze(-1)
        co=(a[...,:d]+a[...,d:]+2*reg.squeeze(-1))/den
        si=b/den
        co,si=co.diag_embed(),si.diag_embed()
        delta=torch.cat([torch.cat([co,si],-1),torch.cat([-si,co],-1)],-2)-eye
    else: raise ValueError(kind)
    if cap is not None and rank:
        op=torch.linalg.matrix_norm(delta,ord=2)
        delta=delta/torch.clamp_min(op[...,None,None]/cap,1.)
    mat=eye+delta
    bias=sy-sx@mat if center else torch.zeros_like(sy)
    return mat.float(),bias.float(),s.float()


@dataclass
class Frame:
    # Axes [layer, 2, head, dim, dim], [layer, 2, head, 1, dim].
    mat: torch.Tensor
    bias: torch.Tensor
    inv: torch.Tensor

    @classmethod
    def make(cls, mat, bias):
        return cls(mat,bias,torch.linalg.inv(mat.double()).to(mat.dtype))

    @classmethod
    def from_moments(cls,mom,rank=8,lam=.05,cap=.65,center=True,kind='rrr'):
        m,b,_=fit(mom,rank,lam,cap,center,kind)
        return cls.make(m,b)

    def to(self,device,dtype=torch.float32):
        return Frame(*(z.to(device=device,dtype=dtype) for z in (self.mat,self.bias,self.inv)))

    def subset(self,part):
        if part=='kv': return self
        m,b=self.mat.clone(), self.bias.clone()
        for j,n in enumerate('kv'):
            if n not in part:
                m[:,j]=torch.eye(m.shape[-1],device=m.device,dtype=m.dtype)
                b[:,j]=0
        return Frame.make(m,b)

    def rebase(self, writer):
        # Row transform from writer-native to this reader's native coordinates.
        m=writer.inv@self.mat
        return Frame.make(m,self.bias-writer.bias@m)

    def materialize(self,cache):
        return (cache.float()@self.mat.unsqueeze(2)+self.bias.unsqueeze(2)).to(cache.dtype)

    def canonicalize(self,cache):
        return ((cache.float()-self.bias.unsqueeze(2))@self.inv.unsqueeze(2)).to(cache.dtype)

    def encode(self,i,q,k,v):
        b,h,t,d=k.shape
        typ=q.dtype
        qr=q.reshape(b,h,-1,d).to(self.mat.dtype)@self.mat[i,0].mT
        kr=(k.to(self.mat.dtype)-self.bias[i,0])@self.inv[i,0]
        vr=(v.to(self.mat.dtype)-self.bias[i,1])@self.inv[i,1]
        return qr.reshape_as(q).to(typ), kr.to(typ), vr.to(typ)

    def decode(self,i,out):
        b,_,_,d=out.shape
        z=out.reshape(b,self.mat.shape[2],-1,d).to(self.mat.dtype)
        return (z@self.mat[i,1]+self.bias[i,1]).reshape_as(out).to(out.dtype)
