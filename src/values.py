"""Value coordinates, fit from token pairs or attention reads; storage uses row vectors."""
from dataclasses import dataclass
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file
from src.frames import fit


@dataclass
class Values:
    mat: torch.Tensor
    bias: torch.Tensor
    inv: torch.Tensor

    @classmethod
    def create(cls, mat, bias):
        return cls(mat,bias,torch.linalg.inv(mat.double()).to(mat.dtype))

    @classmethod
    def identity(cls,n,h,d):
        mat=torch.eye(d).expand(n,h,d,d).contiguous()
        return cls(mat,torch.zeros(n,h,1,d),mat)

    def to(self,device,dtype=torch.float32):
        return Values(*(v.to(device=device,dtype=dtype) for v in (self.mat,self.bias,self.inv)))

    def rebase(self,writer):
        mat=writer.inv@self.mat
        return Values(mat,self.bias-writer.bias@mat,self.inv@writer.mat)

    def encode(self,i,q,k,v):
        return q,k,((v.to(self.mat.dtype)-self.bias[i])@self.inv[i]).to(v.dtype)

    def decode(self,i,out):
        b,_,_,d=out.shape
        z=out.reshape(b,self.mat.shape[1],-1,d).to(self.mat.dtype)
        return (z@self.mat[i]+self.bias[i]).reshape_as(out).to(out.dtype)

    def write(self,v):
        return ((v.to(self.mat.dtype)-self.bias[:,None])@self.inv[:,None]).to(v.dtype)

    def read(self,v):
        return (v.to(self.mat.dtype)@self.mat[:,None]+self.bias[:,None]).to(v.dtype)

    def save(self,path):
        path=Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        save_file({'mat':self.mat.cpu().contiguous(),'bias':self.bias.cpu().contiguous()},str(path))

    @classmethod
    def load(cls,path):
        z=load_file(str(path))
        return cls.create(z['mat'],z['bias'])


def estimate(model,name,loss='both',rank=8,lam=.05,cap=.65,kind='rrr',center=True):
    if loss=='token':
        mom=load_file(f'tmp/mom/{model}/base_{name}.safetensors')
        mom={k:v[:,1] for k,v in mom.items()}
    elif loss.startswith('chat'):
        mom=load_file(f'tmp/chat/{model}/{loss}_{name}.safetensors')
    elif loss=='mixed_token':
        a=load_file(f'tmp/mom/{model}/base_{name}.safetensors')
        b=load_file(f'tmp/chat/{model}/chat_token_{name}.safetensors')
        mom={k:(a[k][:,1]+b[k])*.5 for k in a}
    elif loss=='mix':
        a=load_file(f'tmp/read/{model}/both_{name}.safetensors')
        b=load_file(f'tmp/chat/{model}/chat_{name}.safetensors')
        mom={k:(a[k]+b[k])*.5 for k in a}
    else:
        mom=load_file(f'tmp/read/{model}/{loss}_{name}.safetensors')
    mat,bias,_=fit(mom,rank,lam,cap,center,kind)
    return Values.create(mat,bias)


OPTIONS={
    'frame': {'rank':8,'loss':'mix'},
    'matched': {'rank':8,'loss':'mixed_token'},
    'read': {'rank':4},
    'chat': {'rank':4,'loss':'chat'},
    'chat8': {'rank':8,'loss':'chat'},
    'chat16': {'rank':16,'loss':'chat'},
    'chat0': {'rank':0,'loss':'chat'},
    'chat_token': {'rank':4,'loss':'chat_token'},
    'mix': {'rank':4,'loss':'mix'},
    'mix8': {'rank':8,'loss':'mix'},
    'token': {'rank':4,'loss':'token'},
    'offset': {'rank':0},
    'linear': {'rank':4,'center':False},
    'full': {'rank':256},
    'forward': {'rank':4,'loss':'forward'},
    'reverse': {'rank':4,'loss':'reverse'},
    'svd': {'rank':4,'kind':'naive'},
    'r1': {'rank':1},
    'r8': {'rank':8},
    'r16': {'rank':16},
    'r32': {'rank':32},
}


def bank_for(dec, methods, experts=None):
    experts=experts or [x for x in dec.adapters if x!='base']
    ident=Values.identity(dec.n,dec.h,dec.d).to(dec.device)
    bank={'ident':{k:ident for k in [*experts,'base']}}
    primary='frame' if 'frame' in methods else 'read'
    for tag in dict.fromkeys(primary if m=='self' else m for m in methods):
        if tag not in OPTIONS: continue
        bank[tag]={'base':ident}
        for x in experts:
            f=estimate(dec.name,x,**OPTIONS[tag])
            assert torch.isfinite(f.inv).all()
            bank[tag][x]=f.to(dec.device)
    if 'self' in methods:
        bank['self']=bank[primary]
    return bank
