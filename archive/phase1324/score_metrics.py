"""Score the sealed five-arm predictions using only generated reference panels."""
import csv
import json
from time import perf_counter

import numpy as np

from data import (COUNT, HERE, KNOWN, LABELS, MISSING, SEEDS, fields, observations,
                  save_json, scenario, sha, verify_lock, X)


def signed_projection(pred, templates):
    p = np.swapaxes(templates,0,1)
    gram = p @ np.swapaxes(p,1,2)
    proj = np.einsum("kni,kn->ki",np.swapaxes(p,1,2),pred)
    return np.linalg.solve(gram+np.eye(2)*1e-12,proj[...,None])[...,0].T


def event_timing(predicted, reference, max_lag=4):
    anchor = reference[:,max_lag:-max_lag]
    seek = np.lib.stride_tricks.sliding_window_view(predicted,anchor.shape[1],axis=-1)
    norms = np.linalg.norm(anchor,axis=-1)[:,None]*np.linalg.norm(seek,axis=-1)
    rho = np.einsum("ni,nji->nj",anchor,seek)/np.maximum(norms,1e-12)
    j = np.argmax(rho,axis=-1)
    val = rho[np.arange(len(rho)),j]
    return np.where(val>=.6,np.abs(j-max_lag),max_lag), val < .6


def panel_scores(pred, absent, source):
    components, templates, loc, local_amp = fields(source, X[MISSING])
    strong,weak = components
    norm = np.linalg.norm(templates,axis=-1)
    corr = np.sum(templates[0]*templates[1],axis=-1)/np.prod(norm,axis=0)
    good = (np.abs(loc[0]-loc[1])*95<=16)&(np.abs(corr)<.95)
    if not np.any(good):
        raise ValueError("Frozen scene has no separable scoring windows")
    coef = signed_projection(pred,templates)
    coef_null = signed_projection(absent,templates)
    fitted = coef[...,None]*templates
    strong_lag, strong_miss = event_timing(pred-fitted[1],strong)
    weak_lag, weak_miss = event_timing((pred-fitted[0])[good],weak[good])
    false_abs = np.abs(coef_null[1,good])
    return dict(sse=float(np.sum((pred-strong-weak)**2)),power=float(np.sum((strong+weak)**2)),
                weak_error_sum=float(np.abs(coef[1,good]-local_amp[1,good]).sum()),
                false_sum=float(false_abs.sum()),
                false_half_count=int(np.sum(false_abs>=.5*np.abs(local_amp[1,good]))),
                strong_lag_sum=int(strong_lag.sum()),weak_lag_sum=int(weak_lag.sum()),
                strong_miss=int(strong_miss.sum()),weak_miss=int(weak_miss.sum()),
                strong_traces=len(strong_lag),weak_traces=int(np.sum(good)),
                true_weak_abs_sum=float(np.abs(local_amp[1,good]).sum()))


def metric_stats(records):
    totals = {k:sum(r[k] for r in records) for k in records[0]}
    nw, ns = totals["weak_traces"],totals["strong_traces"]
    return dict(waveform_nmse=totals["sse"]/totals["power"],
        weak_amp_mae=totals["weak_error_sum"]/nw, weak_timing_mae=totals["weak_lag_sum"]/nw,
        strong_timing_mae=totals["strong_lag_sum"]/ns, false_weak_amp=totals["false_sum"]/nw,
        false_half_rate=totals["false_half_count"]/nw, weak_lost_rate=totals["weak_miss"]/nw,
        strong_lost_rate=totals["strong_miss"]/ns, mean_true_abs_weak_amp=totals["true_weak_abs_sum"]/nw)


THRESHOLDS = dict(waveform_nmse=("relative",-0.03),weak_amp_mae=("relative",-0.03),
                  weak_timing_mae=("absolute",0.10),strong_timing_mae=("absolute",0.10),
                  false_weak_amp=("relative",0.01),false_half_rate=("absolute",0.))


def checks(arms):
    z = arms["oriented"]
    contrasts = {}
    for metric,(kind,threshold) in THRESHOLDS.items():
        arm = min((a for a in LABELS if a!="oriented"),key=lambda a: arms[a][metric])
        old,new = arms[arm][metric],z[metric]
        passed = new <= (old*(1.+threshold) if kind=="relative" else old+threshold)
        contrasts[metric] = dict(best_control=arm, control=old,candidate=new,
            absolute_delta=new-old,relative_delta_pct=100*(new-old)/old if old else None,
            passed=bool(passed))
    return dict(passed=all(p["passed"] for p in contrasts.values()),details=contrasts)



