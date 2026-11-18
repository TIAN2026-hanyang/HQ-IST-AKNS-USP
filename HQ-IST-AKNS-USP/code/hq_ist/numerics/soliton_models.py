"""Exact soliton fields and benchmark definitions used by current experiments."""
from dataclasses import dataclass
import numpy as np
from hq_ist.paths import ROOT

def finite_rank_q(x,t,ks,C,flow):
    """Reflectionless GLM q=2 sum beta, using present manuscript sign and G matrix."""
    x=np.asarray(x,dtype=float)
    scalar=x.ndim==0
    x=x.reshape(-1)
    ks=np.asarray(ks,complex); C=np.asarray(C,complex)
    omega=2*ks**2 if flow=='nls' else -4*ks**3
    Ct=C*np.exp(-2j*omega*t)
    G=1j/(ks[:,None]-ks[None,:].conj())
    d=Ct[None,:]*np.exp(2j*x[:,None]*ks[None,:])
    # alpha = diag(d) G beta; (I+diag(d*) G.T diag(d) G) beta=-d*
    tmp=np.einsum('aij,ajk->aik',np.broadcast_to(G.T,(len(x),len(ks),len(ks))),d[:,:,None]*G[None,:,:])
    mat=np.eye(len(ks))[None,:,:]+d.conj()[:,:,None]*tmp
    beta=np.linalg.solve(mat,(-d.conj())[:,:,None])[:,:,0]
    y=2*np.sum(beta,axis=1)
    return y[0] if scalar else y

@dataclass
class Case:
    name:str
    flow:str
    ks:tuple
    x0:tuple
    phase:tuple
    L:float
    times:tuple
    def C(self):
        ks=np.asarray(self.ks)
        return -2*ks.imag*np.exp(2*ks.imag*np.asarray(self.x0)-1j*np.asarray(self.phase))
    def q(self,x,t=0):return finite_rank_q(x,t,np.asarray(self.ks),self.C(),self.flow)

CASES=[
Case('NLS_single','nls',(0+.7j,),(.3,),(.7,),12.,(0,.4,.8,1.2)),
Case('NLS_double','nls',(.35+.8j,-.30+.6j),(-1.5,1.5),(-np.pi/2,-np.pi/2),14.,(0,.6,1.2,1.8,2.4)),
Case('mKdV_single','mkdv',(0+.7j,),(.3,),(0.,),12.,(0,.4,.8,1.2)),
Case('mKdV_double','mkdv',(0+.9j,0+.5j),(-3.,1.),(0.,0.),16.,(0,.9,1.8,2.7,3.6)),
]

def reference_transmission(ks,eigs):
    a=np.ones_like(np.asarray(ks,complex))
    for k in eigs: a*= (ks-k)/(ks-np.conj(k))
    return a
