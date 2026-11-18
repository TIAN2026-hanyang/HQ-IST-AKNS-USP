"""Midpoint Jost propagation used for numerical pole-count validation."""
import numpy as np

def transfer_k(k,q,h,forward=True):
    # exp(i k h) exp( +/- U h) for Jost gauges, U=-ik sigma3+[[0,q],[-q*,0]].
    rho=np.sqrt(k*k+abs(q)**2 +0j)
    sinc=h if abs(rho)<1e-12 else np.sin(rho*h)/rho
    c=np.cos(rho*h)
    if not forward:sinc=-sinc
    f=np.exp(1j*k*h)
    return f*np.array([[c-1j*k*sinc,q*sinc],[-q.conjugate()*sinc,c+1j*k*sinc]],complex)

def jost_match(k,midvals,h):
    N=len(midvals)
    assert N%2==0
    F=np.array([1.+0j,0j]);G=np.array([0j,1.+0j]);mid=N//2
    for q in midvals[:mid]:F=transfer_k(k,q,h,True)@F
    for q in midvals[mid:][::-1]:G=transfer_k(k,q,h,False)@G
    return F[0]*G[1]-F[1]*G[0],F,G
