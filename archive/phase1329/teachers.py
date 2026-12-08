"""Construct two equally observed warm-start targets with a common strong event."""
from time import perf_counter

import numpy as np

from classic import fit_dual
from data import KNOWN, MISSING, T, X


def interpolate(residual):
    """Linear interpolation along the receiver axis, separately for each time sample."""
    right = np.searchsorted(KNOWN,MISSING)
    left = right-1
    alpha = ((X[MISSING]-X[KNOWN[left]])/(X[KNOWN[right]]-X[KNOWN[left]]))[:,None]
    model = np.empty((len(residual),len(X),len(T)),dtype=np.float64)
    model[:,KNOWN] = residual
    model[:,MISSING] = (1.-alpha)*residual[:,left]+alpha*residual[:,right]
    return model


def estimate(observed):
    tick = perf_counter()
    components, note = fit_dual(observed)
    strong, weak = components.reshape(len(observed),2,len(X),len(T)).transpose(1,0,2,3)
    conventional = strong + interpolate(observed-strong[:,KNOWN])
    weak_lift = weak - interpolate(weak[:,KNOWN])
    directed = conventional + weak_lift
    np.testing.assert_array_equal(weak_lift[:,KNOWN],np.zeros_like(weak_lift[:,KNOWN]))
    np.testing.assert_allclose(directed[:,KNOWN],observed,atol=2e-15,rtol=0.)
    conventional[:,KNOWN] = observed
    directed[:,KNOWN] = observed
    return dict(teacher_ordinary=conventional,teacher_weak=directed,dual_dip=strong+weak,
                strong=strong,weak=weak), dict(fit=note,seconds=perf_counter()-tick)

