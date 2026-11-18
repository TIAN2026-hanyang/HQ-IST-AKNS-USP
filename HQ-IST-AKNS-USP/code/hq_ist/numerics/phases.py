"""QSVT response, deterministic phase fitting, and signal dilation."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import least_squares

def QSP_scalar(phase,x):
    x=np.asarray(x,float)
    s=np.sqrt(np.maximum(0,1-x*x)); n=len(x)
    U=np.zeros((n,2,2),complex)
    U[:,0,0]=np.exp(1j*phase[0]);U[:,1,1]=np.exp(-1j*phase[0])
    W=np.zeros_like(U);W[:,0,0]=x;W[:,1,1]=x;W[:,0,1]=1j*s;W[:,1,0]=1j*s
    for ph in phase[1:]:
        U=U@W
        U[:,:,0]*=np.exp(1j*ph)
        U[:,:,1]*=np.exp(-1j*ph)
    return U[:,0,0]

def phase_synthesis(delta,xmax,degree,gamma,restarts=3):
    if not (0<gamma<delta<xmax<1):raise ValueError((gamma,delta,xmax))
    x=np.linspace(delta,xmax,60)
    target=gamma/x
    def fun(p):
        z=QSP_scalar(p,x)
        return np.r_[z.real-target,z.imag]
    best=None
    for seed in range(restarts):
        rng=np.random.default_rng(741+seed)
        if seed==0: phi=np.zeros(degree+1)
        elif seed==1:
            phi=np.zeros(degree+1)
            phi[1:-1]=np.pi/2
            phi+=rng.normal(scale=.02,size=degree+1)
        else:phi=rng.uniform(-np.pi,np.pi,degree+1)
        fit=least_squares(fun,phi,max_nfev=300,ftol=1e-10,xtol=1e-10,gtol=1e-10)
        eps=float(max(abs(QSP_scalar(fit.x,x)-target)))
        if best is None or eps<best[0]:best=(eps,fit.x)
    return best

def Wrot(B):
    ev,V=eigh(B)
    D=V@np.diag(np.sqrt(np.maximum(0,1-ev*ev)))@V.conj().T
    return np.block([[B,1j*D],[1j*D,B]])
