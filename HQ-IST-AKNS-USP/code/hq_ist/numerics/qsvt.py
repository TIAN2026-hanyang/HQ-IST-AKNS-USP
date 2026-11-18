"""Temporal phase and dense-signal QSVT circuits for the current experiments."""
import math
import time
import numpy as np
from numpy.linalg import norm
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Statevector
from hq_ist.numerics.scattering import spatial_circuit
from hq_ist.numerics.phases import Wrot, phase_synthesis, QSP_scalar

def spectral_phase(qc,m,kgrid,t,flow):
    """Apply controlled temporal phases ONLY; DO NOT prepare additional |+> states."""
    kmin=float(kgrid[0]);dk=float(kgrid[1]-kgrid[0]);d=np.asarray([2**s*dk for s in range(m)])
    if flow=='nls':
        off=-4*t*kmin*kmin
        one=-4*t*(2*kmin*d+d*d)
        two={(i,j):-8*t*d[i]*d[j] for i in range(m) for j in range(i+1,m)}
        three={}
    else:
        off=8*t*kmin**3
        one=8*t*(3*kmin*kmin*d+3*kmin*d*d+d**3)
        two={(i,j):8*t*(6*kmin*d[i]*d[j]+3*d[i]*d[j]*(d[i]+d[j]))
              for i in range(m) for j in range(i+1,m)}
        three={(i,j,k):48*t*d[i]*d[j]*d[k]
               for i in range(m) for j in range(i+1,m) for k in range(j+1,m)}
    qc.p(float(off),m)
    for i,a in enumerate(one):qc.cp(float(a),i,m)
    for bits,a in two.items():qc.mcp(float(a),list(bits),m)
    for bits,a in three.items():qc.mcp(float(a),list(bits),m)

def qsp_global_phases(records,degree,restarts):
    # Choose a common normalization and polynomial valid across all instances.
    mins=[];maxs=[]
    for r in records:
        sv=np.linalg.svd(r['Ae'],compute_uv=False)
        mins.append(float(sv[-1]));maxs.append(float(sv[0]))
    sigmin=min(1.0,min(mins));sigmax=max(1.0,max(maxs)) # include identity padding
    alpha=sigmax/.70
    delta=.995*sigmin/alpha
    xmax=1.005*sigmax/alpha
    if delta<=.02:
        raise RuntimeError(f'preconditioned normalized spectrum reaches {delta:.3g}; '
            'this finite-degree unpreconditioned inverse test is not reliable. '
            'Use condition-aware preconditioning, report its classical cost.')
    if xmax>=1:raise RuntimeError('QSP normalization invalid: max normalized singular >=1')
    gamma=.45*delta
    st=time.perf_counter()
    err,ph=phase_synthesis(delta,xmax,degree,gamma,restarts=restarts)
    prep_s=time.perf_counter()-st
    on_eigenvalues=max(np.max(abs(QSP_scalar(ph,np.linalg.svd(r['Ae'],compute_uv=False)/alpha)
                               -gamma/(np.linalg.svd(r['Ae'],compute_uv=False)/alpha))) for r in records)
    return dict(alpha=alpha,delta=delta,xmax=xmax,gamma=gamma,degree=degree,
                max_fit_error=float(err),max_eig_error=float(on_eigenvalues),
                phase_setup_time_s=prep_s,phases=[float(z) for z in ph])

def create_qsp_quantum_circuit(Ae,he,settings):
    dim=Ae.shape[0];pad=1<<(dim-1).bit_length()
    Ap=np.eye(pad,dtype=complex);Ap[:dim,:dim]=Ae
    H=np.block([[np.zeros((pad,pad),complex),Ap],
                [Ap.conj().T,np.zeros((pad,pad),complex)]])
    W=Wrot(H/settings['alpha'])
    defect=float(norm(W.conj().T@W-np.eye(4*pad)))
    if defect>1e-9:raise RuntimeError(f'QSP signal is not unitary: {defect:.2e}')
    nsys=int(math.log2(2*pad));qc=QuantumCircuit(nsys+1)
    hn=norm(he)
    if hn<1e-15:return None,dim,pad,defect
    input_vec=np.r_[he,np.zeros(pad-dim,dtype=complex),np.zeros(pad,dtype=complex)]/hn
    qc.initialize(input_vec,list(range(nsys)))
    Wgate=UnitaryGate(W,label='QSP_signal_dense')
    ph=settings['phases'];d=settings['degree']
    for j in range(d,-1,-1):
        qc.rz(float(-2*ph[j]),nsys)
        if j:qc.append(Wgate,list(range(nsys+1)))
    return qc,dim,pad,defect
