"""Decode held-out field traces only after terminal prediction replay passes."""
import csv
import json
from time import perf_counter

import numpy as np

from field_run import FIELD_METHODS, HARDWARE, HERE, KNOWN, MISSING, SHOTS, decode, observed, read, shot_path, verify, write_array
from acquire import save_json, sha

CENTERS = np.array([24, 48, 72])
LAGS = np.arange(-4, 5)
TIME = np.arange(-12, 12)
NAMES = ("nmse", "timing_mae_ms", "low_energy_amp_error", "low_correlation_fraction")


def compare(a, b):
    """Return signed correlation, first best lag and signed projection."""
    shifted = b[...,CENTERS[:,None,None]+TIME[None,None,:]+LAGS[None,:,None]]
    energy = np.sum(a*a,axis=-1)
    dot = np.sum(a[...,None,:]*shifted,axis=-1)
    norms = np.sqrt(energy[...,None]*np.sum(shifted*shifted,axis=-1))
    corr = np.divide(dot,norms,out=np.zeros_like(dot),where=norms>0)
    best = np.argmax(corr,axis=-1,keepdims=True)
    val = np.take_along_axis(corr,best,axis=-1)[...,0]
    matched_dot = np.take_along_axis(dot,best,axis=-1)[...,0]
    gain = np.divide(matched_dot,energy,out=np.zeros_like(matched_dot),where=energy>0)
    return val, LAGS[best[...,0]], gain


def score_panel(truth, models):
    ref = truth[MISSING][...,CENTERS[:,None]+TIME]
    energies = np.sum(ref*ref,axis=-1)
    before, *_ = compare(ref,truth[MISSING-1])
    after, *_ = compare(ref,truth[MISSING+1])
    coherent = (before >= .75) & (after >= .75) & (energies > 0)
    # Drop the lowest 20% of coherent-reference energies within each shot.
    selected = np.flatnonzero(coherent)
    order = np.argsort(energies.ravel()[selected],kind="stable")
    selected = selected[order][int(np.floor(.2*len(order))):]
    low = selected[:int(np.ceil(.25*len(selected)))]
    timing = np.zeros(coherent.size,dtype=bool)
    timing[selected] = True
    timing = timing.reshape(coherent.shape)
    low_energy = np.zeros(coherent.size,dtype=bool)
    low_energy[low] = True
    low_energy = low_energy.reshape(coherent.shape)
    target = truth[MISSING]
    recon = models[...,MISSING,:]
    corr, lag, gain = compare(ref, recon)
    timing_errors = np.where(corr >= .60,np.abs(lag),4)
    axes = (-1,-2)
    nums = np.stack((np.sum((recon-target)**2,axis=axes),
                     np.sum(timing_errors*timing,axis=axes),
                     np.sum(np.abs(gain-1)*low_energy,axis=axes),
                     np.sum((corr < .60)*timing,axis=axes)),axis=-1)
    dens = np.array([np.sum(target*target),timing.sum(),low_energy.sum(),timing.sum()])
    return nums, dens, timing, low_energy


def ratios(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def clean(v):
    return None if not np.isfinite(v) else float(v)


def summarize(num, den):
    # num [shot, seed, method, metric]. den [shot, metric].
    pooled = ratios(num.mean(axis=1).sum(axis=0),den.sum(axis=0))
    return {arm:{key:clean(value) for key,value in zip(NAMES,values,strict=True)}
            for arm,values in zip(FIELD_METHODS,pooled,strict=True)}


def paired_blocks(num, den, shotlist):
    num = num.mean(axis=1)
    blocks = []
    for i in range(0,len(SHOTS),2):
        ids = np.flatnonzero(np.isin(shotlist,SHOTS[i:i+2]))
        if ids.size:
            blocks.append(ids)
    per_block_n = np.stack([num[i].sum(axis=0) for i in blocks])
    per_block_d = np.stack([den[i].sum(axis=0) for i in blocks])
    n = len(blocks)
    draws = np.random.default_rng(42).multinomial(n,np.full(n,1/n),size=10000)
    boot = ratios(np.einsum("kb,bam->kam",draws,per_block_n), (draws @ per_block_d)[:,None,:])
    truth = ratios(num.sum(axis=0),den.sum(axis=0))
    cand = FIELD_METHODS.index("two_directions")
    report = {}
    for i, arm in enumerate(FIELD_METHODS):
        if i == cand:
            continue
        metrics = {}
        for j,key in enumerate(NAMES):
            diff = boot[:,cand,j]-boot[:,i,j]
            diff = diff[np.isfinite(diff)]
            value = clean(truth[cand,j]-truth[i,j])
            ci = [float(v) for v in np.quantile(diff,(.025,.975))] if diff.size else None
            shot_wins = int(np.sum((den[:,j] > 0)&(num[:,cand,j] < num[:,i,j])))
            metrics[key] = dict(delta=value,ci95=ci,shots_improved=shot_wins,shots_with_metric=int(np.sum(den[:,j]>0)))
        report[arm] = metrics
    return report


def main():
    verify()
    start = perf_counter()
    prediction = read(HERE/"prediction_receipt.json")
    replay = read(HERE/"replay_receipt.json")
    assert replay["passed"] and replay["missing_traces_read"] == prediction["missing_traces_read"] == 0
    assert replay["prediction_sha256"] == prediction["prediction_sha256"] == sha(HERE/"predictions.npz")
    assert tuple(prediction["names"]) == FIELD_METHODS
    with np.load(HERE/"predictions.npz") as a:
        pred = a["panels"]
    inputs = observed()
    shotinfo = read(HERE/"observed_receipt.json")["shots"]
    acquire = read(HERE/"acquisition.json")
    nums, dens, reference, windows, lows = [], [], [], [], []
    rows = []
    for i, info in enumerate(shotinfo):
        source = shot_path(info["shot"])
        assert sha(source) == acquire["shots"][str(info["shot"])]
        t0 = info["first_ms"]
        y = decode(source,HARDWARE)[:,t0:t0+96]
        np.testing.assert_array_equal((y[KNOWN]/info["known_peak"]).astype(np.float32),inputs[i])
        p = pred[:,:,i]*info["known_peak"]
        u,v,w,l = score_panel(y,p)
        # Verify missing-only NMSE by an independent per-trace scalar accumulation.
        for s in range(p.shape[0]):
            for m in range(p.shape[1]):
                direct = sum(float(np.dot(s1,s1)) for s1 in (p[s,m,MISSING]-y[MISSING]))
                np.testing.assert_allclose(u[s,m,0],direct,rtol=2e-13,atol=0)
        reference.append(y)
        nums.append(u)
        dens.append(v)
        windows.append(w)
        lows.append(l)
        s = summarize(u[None],v[None])
        for arm in FIELD_METHODS:
            rows.append(dict(shot=info["ffid"], first_ms=t0, crossing_candidate=info["supports_crossing"] is not None,
                             method=arm, coherent_windows=int(v[1]), low_energy_windows=int(v[2]), **s[arm]))
    num, den = np.stack(nums),np.stack(dens)
    supports = np.array([i["supports_crossing"] is not None for i in shotinfo])
    shotlist = [i["shot"] for i in shotinfo]
    protocol_hash = sha(HERE/"protocol_lock.json")
    results = dict(panel_count=len(shotinfo),target_trace_count=len(shotinfo)*len(MISSING),
                   crossing_candidate_panels=int(supports.sum()),timing_windows=int(den[:,1].sum()),
                   low_energy_windows=int(den[:,2].sum()),seed_count=pred.shape[0],
                   pooled=summarize(num,den),paired_blocks=paired_blocks(num,den,shotlist),
                   crossing_candidate_pooled=summarize(num[supports],den[supports]) if supports.any() else None,
                   observation_file=prediction["observation_sha256"],prediction_file=prediction["prediction_sha256"],
                   protocol_lock_sha256=protocol_hash, seconds=perf_counter()-start)
    save_json(HERE/"results.json",results)
    write_array(HERE/"score_arrays.npz",truth=np.stack(reference),timing=np.stack(windows),
                low_energy=np.stack(lows),numerators=num,denominators=den)
    with (HERE/"per_shot.csv").open("w",newline="",encoding="utf-8") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k:results[k] for k in ("panel_count","crossing_candidate_panels","timing_windows","low_energy_windows","pooled")},indent=2),flush=True)


if __name__=="__main__":
    main()

