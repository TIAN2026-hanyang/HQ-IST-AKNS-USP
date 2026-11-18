"""Run the current Lie/Strang scattering-resolution experiments in Qiskit."""
import argparse
import time
from pathlib import Path

import numpy as np
from qiskit.quantum_info import Statevector

from hq_ist.paths import BASE
from hq_ist.numerics.soliton_models import CASES, reference_transmission
from hq_ist.numerics.scattering import spatial_circuit
from hq_ist.io import read_json, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=BASE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=['all']+[c.name for c in CASES], default='all')
    args = parser.parse_args(argv)
    cfg = read_json(args.baseline/'config.json')
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in CASES:
        if args.case not in ('all', case.name):
            continue
        for method in ('lie', 'strang'):
            for steps in cfg['scattering_steps']:
                started = time.perf_counter()
                circuit, k = spatial_circuit(case, cfg['m'], steps, kmin=-cfg['kmax'],
                                             kmax=cfg['kmax']-2*cfg['kmax']/(1 << cfg['m']), method=method)
                built = time.perf_counter()-started
                started = time.perf_counter()
                state = np.asarray(Statevector.from_instruction(circuit).data)
                elapsed = time.perf_counter()-started
                nk = len(k)
                a, b = np.sqrt(nk)*state[:nk], np.sqrt(nk)*state[nk:]
                reflection = b/a
                row = dict(stage='scattering', status='EXECUTED', source='Qiskit Statevector',
                           case=case.name, method=method, Ns=steps, m=cfg['m'], Nk=nk,
                           h=2*case.L/steps, E_a=float(np.max(abs(a-reference_transmission(k, case.ks)))),
                           E_R=float(np.max(abs(reflection))), E_SU2=float(np.max(abs(abs(a)**2+abs(b)**2-1))),
                           qubits=circuit.num_qubits, depth=circuit.depth(), opcounts=dict(circuit.count_ops()),
                           circuit_build_s=built, statevector_s=elapsed)
                stem = f'{case.name}_{method}_Ns{steps}'
                np.savez_compressed(args.output/(stem+'.npz'), kgrid=k, a=a, b=b, state=state)
                write_json(args.output/(stem+'.json'), row)
                rows.append(row)
                print(case.name, method, steps, 'E_a', row['E_a'], 'E_R', row['E_R'], flush=True)


if __name__ == '__main__':
    main()
