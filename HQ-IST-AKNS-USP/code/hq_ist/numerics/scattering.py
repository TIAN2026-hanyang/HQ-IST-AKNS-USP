"""Spatial scattering circuits used by the current seven benchmarks."""
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

def spectral_z(qc,m,kmin,dk,delta):
  tgt=m
  qc.rz(2*kmin*delta,tgt)
  for s in range(m):qc.crz(2**(s+1)*dk*delta,s,tgt)

def spatial_circuit(case,m,Ns,kmin=-2.,kmax=2.,method='strang',free=False):
  if method not in ('lie','strang'): raise ValueError('method must be lie or strang')
  if m<1 or Ns<1 or not kmin<kmax: raise ValueError('invalid spatial/spectral grid')
  Nk=2**m;dk=(kmax-kmin)/(Nk-1)
  xminus=-case.L;xplus=case.L;h=(xplus-xminus)/Ns
  qc=QuantumCircuit(m+1)
  for s in range(m):
    qc.h(s)
    qc.p(-2**s*dk*xminus,s)
  # reinstate the common Jost phase globally (Qiskit Statevector tracks global phase)
  qc.global_phase += -kmin*xminus
  qvalues=np.zeros(Ns,complex) if free else case.q(xminus+(np.arange(Ns)+.5)*h)
  for q in qvalues:
    tx=-2*h*np.imag(q);ty=-2*h*np.real(q)
    if method=='lie':
       qc.ry(float(ty),m);qc.rx(float(tx),m)
       spectral_z(qc,m,kmin,dk,h)
    else:
       qc.ry(float(ty/2),m);qc.rx(float(tx/2),m)
       spectral_z(qc,m,kmin,dk,h)
       qc.rx(float(tx/2),m);qc.ry(float(ty/2),m)
  spectral_z(qc,m,kmin,dk,-xplus)
  return qc,kmin+dk*np.arange(Nk)
