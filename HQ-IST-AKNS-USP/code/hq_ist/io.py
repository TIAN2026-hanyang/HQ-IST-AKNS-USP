"""Checkpoint and configuration helpers for reproducible AKNS experiments."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, complex):
        return [clean(value.real), clean(value.imag)]
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def fingerprint(value):
    return hashlib.sha256(json.dumps(clean(value), sort_keys=True).encode()).hexdigest()[:12]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def load_rows(directory):
    directory = Path(directory)
    return [read_json(p) for p in sorted(directory.glob('*.json'))]


def error_metrics(xs, numerical, exact):
    """No dropping failed samples: a missing/nonfinite point invalidates the full-grid norm."""
    xs = np.asarray(xs, float)
    numerical = np.asarray(numerical, complex)
    exact = np.asarray(exact, complex)
    if len(xs) < 2 or not np.all(np.isfinite(numerical)):
        return dict(relative_L2=None, max_abs_error=None, relative_squared_norm_error=None)
    integral = getattr(np, 'trapezoid', np.trapz)
    denom = integral(abs(exact)**2, xs)
    diff = integral(abs(numerical-exact)**2, xs)
    return dict(relative_L2=float(np.sqrt(diff / max(float(denom), 1e-30))),
                max_abs_error=float(max(abs(numerical-exact))),
                relative_squared_norm_error=float(abs(integral(abs(numerical)**2, xs)-denom)
                                                 / max(float(denom), 1e-30)))


def output_times(final_time, interval=None, count=2):
    """Output schedule, including zero and the exact endpoint; count mode is legacy-compatible."""
    from decimal import Decimal
    from math import isclose, ulp
    final_time=float(final_time)
    if not np.isfinite(final_time) or final_time<=0:
        raise ValueError('Final time must be positive and finite.')
    if interval is None:
        if int(count)!=count or count<2:
            raise ValueError('Count mode needs at least two output times.')
        return np.linspace(0.0,final_time,int(count))
    interval=float(interval)
    if not np.isfinite(interval) or interval<=0:
        raise ValueError('Output interval must be positive and finite, or None.')
    end,step=Decimal(str(final_time)),Decimal(str(interval))
    steps=int(end//step)
    values=[float(step*i) for i in range(steps+1)]
    tolerance=8*max(ulp(final_time),ulp(values[-1]))
    if steps>0 and isclose(values[-1],final_time,rel_tol=0.0,abs_tol=tolerance):
        values[-1]=final_time
    else:
        values.append(final_time)
    result=np.asarray(values,dtype=float)
    if not np.all(np.diff(result)>0):
        raise ValueError('Output interval is too small to resolve distinct floating-point times.')
    return result
