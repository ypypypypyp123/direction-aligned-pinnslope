"""Frequency-space Hankel rank reduction for a single regular receiver aperture.

Follows the iterative data-consistency and rank-reduction scheme of Oropeza
and Sacchi (2011), doi:10.1190/1.3552706. The one-spatial-axis Hankel operator
uses anti-diagonal averaging to return to trace space.
"""
from functools import lru_cache
from time import perf_counter

import numpy as np


@lru_cache(maxsize=None)
def embedding(size):
    left = size // 2 + 1
    right = size - left + 1
    index = np.add.outer(np.arange(left), np.arange(right))
    averaging = (index.ravel()[:, None] == np.arange(size)).astype(float)
    averaging /= averaging.sum(axis=0)
    return index, averaging


def project(spectrum, rank):
    index, averaging = embedding(spectrum.shape[-1])
    traj = spectrum[..., index]
    u, s, vh = np.linalg.svd(traj, full_matrices=False)
    estimate = (u[..., :rank] * s[..., None, :rank]) @ vh[..., :rank, :]
    return estimate.reshape(*spectrum.shape[:-1], -1) @ averaging


def restore(y, known, size, rank, iterations):
    right = np.clip(np.searchsorted(known, np.arange(size)), 1, len(known) - 1)
    left = right - 1
    w = (np.arange(size) - known[left]) / (known[right] - known[left])
    model = y[left] * (1 - w[:, None]) + y[right] * w[:, None]
    observed = np.fft.rfft(y, axis=-1).T
    spectrum = np.fft.rfft(model, axis=-1).T
    for _ in range(iterations):
        spectrum = project(spectrum, rank)
        spectrum[:, known] = observed
    result = np.fft.irfft(spectrum.T, n=y.shape[-1], axis=-1)
    np.testing.assert_allclose(result[known], y, rtol=1e-10, atol=1e-10)
    result[known] = y
    return result


def fit(y, known, size, settings):
    started = perf_counter()
    iterations = settings['iterations']
    positions = np.linspace(1, len(known) - 2, 3, dtype=int)
    losses = {}
    for rank in settings['rank_candidates']:
        numerator, denominator = 0., 0.
        for i in positions:
            retain = np.arange(len(known)) != i
            prediction = restore(y[retain], known[retain], size, rank, iterations)[known[i]]
            numerator += np.sum((prediction - y[i])**2)
            denominator += np.sum(y[i]**2)
        losses[rank] = float(numerator / max(denominator, 1e-30))
    selected = min(losses, key=lambda rank: (losses[rank], rank))
    prediction = restore(y, known, size, selected, iterations)
    return prediction, dict(rank=selected, held_out_observed_indices=known[positions].tolist(),
                            validation_nmse=losses, seconds=perf_counter()-started)


def fixture():
    rng = np.random.default_rng(37)
    spectrum = rng.normal(size=(4, 41)) + 1j*rng.normal(size=(4, 41))
    np.testing.assert_allclose(project(spectrum, 21), spectrum, rtol=1e-11, atol=1e-11)
    x = np.arange(41)
    plane = np.exp(.035j*x)[None, :]
    np.testing.assert_allclose(project(plane, 1), plane, rtol=1e-11, atol=1e-11)
    time = 2*np.pi*np.arange(96)/96
    sample = np.cos(5*time[None, :]+.035*x[:, None])
    known = np.arange(0, 41, 5)
    output = restore(sample[known], known, 41, 1, 64)
    np.testing.assert_array_equal(output[known], sample[known])
    nmse = float(np.sum((output-sample)**2)/np.sum(sample**2))
    assert nmse < 1e-8, nmse
    return dict(full_rank_identity=True, rank_one_plane_identity=True, fixed_observations=True,
                regular_fivefold_single_plane_nmse=nmse)
