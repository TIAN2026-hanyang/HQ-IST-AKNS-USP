"""Fourier pseudospectral ETDRK4 for the real mKdV radiation reference fields."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import irfft, rfft


def etdrk4_coefficients(wave_numbers, dt):
    z = 1j*dt*wave_numbers**3
    roots = np.exp(2j*np.pi*(np.arange(64)+.5)/64)
    shifted = z[:, None] + roots
    exponential = np.exp(shifted)
    denom = shifted**3
    q = dt*np.mean(np.expm1(shifted/2)/shifted, axis=1)
    f1 = dt*np.mean((-4-shifted+exponential*(4-3*shifted+shifted**2))/denom, axis=1)
    f2 = dt*np.mean((2+shifted+exponential*(shifted-2))/denom, axis=1)
    f3 = dt*np.mean((-4-3*shifted-shifted**2+exponential*(4-shifted))/denom, axis=1)
    return np.exp(z), np.exp(z/2), q, f1, f2, f3


def solve(amplitude, x, times, halfwidth, count, dt, output):
    """Integrate on a periodic FFT grid, then evaluate on the HQ-IST grid."""
    dx = 2*halfwidth/count
    grid = dx*np.arange(count)-halfwidth
    retained = count//4
    wave_numbers = np.pi*np.arange(retained)/halfwidth
    e, e_half, q, f1, f2, f3 = etdrk4_coefficients(wave_numbers, dt)
    derivative = -2j*wave_numbers
    decay = np.exp(-abs(grid))
    initial = (2*amplitude)*decay/(1+decay**2)
    fft_indices = np.rint((x+halfwidth)/dx).astype(int)
    aligned = np.allclose(grid[fft_indices], x, rtol=0, atol=2e-12)
    evaluation = None if aligned else np.exp(1j*(x[:, None]+halfwidth)*wave_numbers[1:])

    def evaluate(v):
        if evaluation is None:
            return irfft(v, n=count)[fft_indices]
        return (v[0].real + 2*(evaluation @ v[1:]).real)/count

    def nonlinear(v):
        field = irfft(v, n=count)
        cube = field*field*field
        return derivative*rfft(cube, overwrite_x=True)[:retained]

    def mass(v):
        return dx*(abs(v[0])**2 + 2*np.vdot(v[1:], v[1:]).real)/count

    target_steps = np.rint(times/dt).astype(int)
    np.testing.assert_allclose(target_steps*dt, times, rtol=0, atol=1e-13)
    meta = dict(amplitude=amplitude, L=halfwidth, N=count, dt=dt, dx=dx, times=times.tolist())
    progress = output.with_suffix(".checkpoint.npz")
    final_step = int(target_steps[-1])
    save_interval = min(final_step, round(1/dt))
    fields = np.empty((len(times), len(x)))
    masses = np.empty(len(times))
    target_index = 0
    step = 0
    v = rfft(initial)[:retained]
    if progress.exists():
        with np.load(progress) as saved:
            if json.loads(saved["parameters"].item()) != meta or not np.array_equal(saved["x"], x):
                raise ValueError(f"Checkpoint parameters differ in {progress}")
            step, target_index = (int(saved[key]) for key in ("step", "target_index"))
            v = saved["v"]
            fields[:target_index], masses[:target_index] = saved["fields"], saved["masses"]
    while True:
        if target_index < len(times) and step == target_steps[target_index]:
            fields[target_index] = evaluate(v)
            masses[target_index] = mass(v)
            target_index += 1
        if step == final_step:
            break
        stop = min(step+save_interval, int(target_steps[target_index]))
        for _ in range(step, stop):
            nv = nonlinear(v)
            a = e_half*v + q*nv
            na = nonlinear(a)
            b = e_half*v + q*na
            nb = nonlinear(b)
            c = e_half*a + q*(2*nb - nv)
            v = e*v + f1*nv + 2*f2*(na+nb) + f3*nonlinear(c)
        step = stop
        if not np.isfinite(v).all():
            raise FloatingPointError(f"Nonfinite PDE solution at t={step*dt:g}")
        temporary = progress.with_name(progress.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez(stream, parameters=json.dumps(meta), x=x, v=v, step=step,
                     target_index=target_index, fields=fields[:target_index], masses=masses[:target_index])
        temporary.replace(progress)
        print(f"A={amplitude:g} L={halfwidth:g} N={count} dt={dt:g}: t={step*dt:g}/{times[-1]:g}", flush=True)
    np.savez_compressed(output, x=x, t=times, q_pde=fields, mass=masses,
                        settings=json.dumps(meta))
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--amplitude", type=float, required=True)
    parser.add_argument("--grid", type=Path, required=True, help="Unified-Gauss fields.npz")
    parser.add_argument("--halfwidth", type=float, required=True)
    parser.add_argument("--points", type=int, required=True)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.points % 4 or args.points < 8 or args.dt <= 0 or args.halfwidth <= 0:
        parser.error("Require a positive halfwidth and time step, and a grid divisible by four.")
    with np.load(args.grid) as saved:
        x, times = saved["x"], saved["t"]
    if max(abs(x)) >= args.halfwidth or not (len(times) >= 2 and times[0] == 0 and np.all(np.diff(times) > 0)):
        raise ValueError("The output grid must be inside the periodic domain and times must start at zero.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    solve(args.amplitude, x, times, args.halfwidth, args.points, args.dt, args.output)


if __name__ == "__main__":
    main()
