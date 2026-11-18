#!/usr/bin/env python3
"""Unseeded discrete-spectrum discovery by scanning analytic Jost a(k) in upper half-plane.
Numerical method: complex-k Jost midpoint propagation, coarse 2D local minima,
root refinement, argument-principle winding count; no true pole passed as seed.
Not Chebyshev; intended as independent classical reference and pipeline fallback.
"""
import numpy as np,json,time
from scipy.optimize import root
from scipy.ndimage import minimum_filter
from hq_ist.numerics.soliton_models import CASES
from hq_ist.paths import ROOT
from hq_ist.numerics.jost_midpoint import jost_match

def winding_count(q,h,xmin=-1.2,xmax=1.2,ymin=.12,ymax=1.35,Nedge=50):
  right=np.linspace(xmin,xmax,Nedge,endpoint=False)+1j*ymin
  up=xmax+1j*np.linspace(ymin,ymax,Nedge,endpoint=False)
  left=np.linspace(xmax,xmin,Nedge,endpoint=False)+1j*ymax
  down=xmin+1j*np.linspace(ymax,ymin,Nedge,endpoint=False)
  z=np.r_[right,up,left,down]
  vals=np.array([jost_match(k,q,h)[0] for k in z])
  return int(round(np.sum(np.angle(np.roll(vals,-1)/vals))/(2*np.pi))),float(np.min(abs(vals)))

def scan(case,Ns=2048):
  h=2*case.L/Ns
  xx=-case.L+(np.arange(Ns)+.5)*h;q=case.q(xx)
  real=np.linspace(-1.0,1.0,15)
  imag=np.linspace(.18,1.18,14)
  grid=np.empty((len(imag),len(real)))
  st=time.time()
  for a,y in enumerate(imag):
    for b,x in enumerate(real):
      grid[a,b]=abs(jost_match(x+1j*y,q,h)[0])
  mins=minimum_filter(grid,size=3,mode='constant',cval=np.inf)
  candidates=np.argwhere(grid<=mins+1e-14)
  candidates=sorted(candidates,key=lambda t:grid[tuple(t)])
  poles=[];out=[]
  for iy,ix in candidates[:18]:
    k0=real[ix]+1j*imag[iy]
    def fun(z):
      a,*_=jost_match(z[0]+1j*z[1],q,h)
      return [a.real,a.imag]
    rr=root(fun,[k0.real,k0.imag],tol=1e-10)
    kval=complex(*rr.x)
    a,f,g=jost_match(kval,q,h)
    if not (.12<kval.imag<1.35 and -1.2<kval.real<1.2 and abs(a)<1e-7):continue
    if min([abs(kval-p) for p in poles] or [np.inf])<.03:continue
    poles.append(kval)
    kd=2e-4
    da=(jost_match(kval-2*kd,q,h)[0]-8*jost_match(kval-kd,q,h)[0]+8*jost_match(kval+kd,q,h)[0]-jost_match(kval+2*kd,q,h)[0])/(12*kd)
    b=f[1]/g[1] if abs(g[1])>=abs(g[0]) else f[0]/g[0]
    C=-1j*b/da
    out.append(dict(k=[kval.real,kval.imag],C=[C.real,C.imag],abs_a=float(abs(a)),scan_initial=[k0.real,k0.imag]))
  count,boundarymin=winding_count(q,h)
  out.sort(key=lambda r:(-r['k'][1],r['k'][0]))
  res=dict(case=case.name,method='unseeded Jost grid scan + winding check, NOT Chebyshev',
     Ns=Ns,number_found=len(poles),winding_count=count,boundary_min_a=boundarymin,
     consistent_count=(len(poles)==count),poles=out,runtime_s=time.time()-st)
  # external benchmark comparison, NOT used for seed
  true=np.asarray(case.ks)
  res['max_nearest_pole_error']=float(max([min(abs(complex(*r['k'])-k) for k in true) for r in out] or [np.inf]))
  print(case.name,'found',res['number_found'],'winding',count,'pole_err',res['max_nearest_pole_error'],'duration',round(res['runtime_s'],1),flush=True)
  return res

