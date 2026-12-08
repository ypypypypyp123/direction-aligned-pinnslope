"""Observed-only matched-waveform baseline with joint two-event refinement."""
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from data import KNOWN, T, X
from encoding import direction_dictionary


def columns(params, xx):
    p, center, bend, width = params
    x = xx - .5
    z = (T - (center + p*x + bend*x**2)[:, None]) / width
    env = np.exp(-z*z)
    even = (1-2*z*z)*env
    odd = np.sqrt(2*np.e)*z*env
    return np.stack((even, odd, even*x[:, None], odd*x[:, None]), axis=-1).reshape(-1, 4)


def design(params, xx):
    return np.concatenate([columns(event, xx) for event in params.reshape(-1, 4)], axis=1)


def fit_panel(y, dips, bank):
    xx = X[KNOWN]
    y = y.astype(np.float64).ravel()
    def refine(start):
        ranges = [(.08,.78) if p > 0 else (-.78,-.08) for p in start[::4]]
        lo = np.array([[p[0], .14, -.22, .030] for p in ranges]).ravel()
        hi = np.array([[p[1], .86, .22, .105] for p in ranges]).ravel()

        def residual(params):
            basis = design(params, xx)
            return basis @ np.linalg.lstsq(basis, y, rcond=1e-10)[0] - y

        opt = least_squares(residual, start, bounds=(lo,hi), max_nfev=60,
                            ftol=1e-7, xtol=1e-7, gtol=1e-7)
        rss = float(opt.fun @ opt.fun)
        bic = len(y)*np.log(max(rss/len(y),1e-20)) + 2*len(start)*np.log(len(y))
        return opt, bic

    def initial(index):
        return np.array([dips[index], np.linspace(.20,.80,25)[index % 25], 0., .053])

    first_index = int(np.argmax(np.abs(bank @ y)))
    single, single_bic = refine(initial(first_index))
    score = np.abs(bank @ single.fun)
    acceptable = np.flatnonzero(np.sign(dips) != np.sign(single.x[0]))
    order = acceptable[np.argsort(-score[acceptable], kind="stable")]
    picks = []
    for index in order:
        event = initial(index)
        if all(abs(event[0]-p[0]) >= .064 or abs(event[1]-p[1]) >= .045 for p in picks):
            picks.append(event)
        if len(picks) == 3:
            break
    dual = [refine(np.r_[single.x, p]) for p in picks]
    trials = [(single, single_bic), *dual]
    best, _ = min(trials, key=lambda pair: pair[1])
    basis = design(best.x, xx)
    coef = np.linalg.lstsq(basis, y, rcond=1e-10)[0]
    full = design(best.x, X)
    strong = full[:,:4] @ coef[:4]
    weak = full[:,4:] @ coef[4:] if len(coef)>4 else np.zeros_like(strong)
    return np.stack((strong,weak)), dict(curves=best.x.reshape(-1,4).tolist(), coefficients=coef.reshape(-1,4).tolist(), events=len(best.x)//4, observed_mae=float(np.mean(np.abs(best.fun))),
        attempts=len(trials), nfev=sum(int(opt.nfev) for opt, _ in trials),
        attempts_unconverged=sum(not opt.success for opt, _ in trials),
        selected_converged=bool(best.success))


def fit_dual(observed):
    tick = perf_counter()
    dips, bank = direction_dictionary()
    bank = bank/np.linalg.norm(bank, axis=1, keepdims=True)
    data = [fit_panel(y, dips, bank) for y in observed]
    return np.stack([components for components, _ in data]), dict(seconds=perf_counter()-tick,
                records=[r for _, r in data], max_nfev_per_start=60)


