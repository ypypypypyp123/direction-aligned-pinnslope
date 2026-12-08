"""Score all five planned PINNslope arms after prediction hashes and replay."""
import csv
from time import perf_counter

from run_ablations import (ARMS, DATASETS, HERE, LEGACY, NEWLINE, OLD, SYNTH,
                           SYNTH_NAMES, archived, inputs, read, require_hash, verify)
from acquire import save_json, sha
from data import COUNT, GROUPS, KNOWN, MISSING, SEEDS, scenario
from field_run import HARDWARE, decode, write_array
import numpy as np
from score import METRICS, scored_pair
from score_field import NAMES as FIELD_METRICS, score_panel

OUTCOMES = ("waveform_nmse","weak_amp_mae","weak_timing_mae","strong_timing_mae",
            "false_weak_amp","false_half_rate","paired_weak_gain")
COMPARISONS = {
    "direction_minus_original": {"direction":1,"original":-1},
    "prelearn_minus_direction": {"direction_prelearn":1,"direction":-1},
    "anchor_minus_direction": {"direction_anchor":1,"direction":-1},
    "version2_minus_direction": {"version2":1,"direction":-1},
    "version2_minus_prelearn": {"version2":1,"direction_prelearn":-1},
    "version2_minus_anchor": {"version2":1,"direction_anchor":-1},
    "version2_minus_original": {"version2":1,"original":-1},
    "prelearn_anchor_interaction": {"version2":1,"direction":1,"direction_anchor":-1,"direction_prelearn":-1},
}


def check_replay(name):
    receipt = read(HERE/name/"replay.json")
    assert receipt["passed"] and receipt["missing_traces_read"]==0
    path=HERE/name/"predictions.npz"
    require_hash(path,receipt["forecast_sha256"])
    with np.load(path) as bundle:
        names=tuple(bundle["names"])
        panel=bundle["panels"]
    assert names[:len(ARMS)]==ARMS and len(panel)==len(SEEDS)
    return names,panel


def ratios(numerator,denominator):
    return np.divide(numerator,denominator,out=np.full_like(numerator,np.nan,dtype=float),where=denominator>0)


def scalar(value):
    return float(value) if np.isfinite(value) else None


def aggregate(names,metrics,num,den,blocks,seed):
    # Array dimensions are unit, seed, method, metric.
    num=num.mean(axis=1)
    den=den.mean(axis=1)
    point=ratios(num.sum(axis=0),den.sum(axis=0))
    numerators=np.stack([num[idx].sum(axis=0) for idx in blocks])
    denominators=np.stack([den[idx].sum(axis=0) for idx in blocks])
    n=len(blocks)
    draws=np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=10000)
    boot=ratios(np.einsum("kb,bam->kam",draws,numerators),
                np.einsum("kb,bam->kam",draws,denominators))
    pooled={method:{label:scalar(v) for label,v in zip(metrics,point[m],strict=True)}
            for m,method in enumerate(names)}
    contrasts={}
    for contrast,terms in COMPARISONS.items():
        terms=[(names.index(m),scale) for m,scale in terms.items()]
        value=sum(scale*point[m] for m,scale in terms)
        delta=sum(scale*boot[:,m,:] for m,scale in terms)
        unit=ratios(num,den)
        differences=sum(scale*unit[:,m,:] for m,scale in terms)
        what={}
        for j,metric in enumerate(metrics):
            sample=delta[:,j]
            sample=sample[np.isfinite(sample)]
            what[metric]=dict(absolute=scalar(value[j]),
                              interval95=np.quantile(sample,[.025,.975]).tolist() if sample.size else None,
                              units_lower=int(np.sum(differences[:,j]<0)),
                              units_higher=int(np.sum(differences[:,j]>0)),
                              units_defined=int(np.isfinite(differences[:,j]).sum()))
        contrasts[contrast]=what
    return pooled,contrasts


def synth(name):
    names,panels=check_replay(name)
    group=int(name[-1])
    scores=[[[
        scored_pair(panels[si,mi,2*k,MISSING],panels[si,mi,2*k+1,MISSING],scenario(group,k))
        for mi in range(len(names))] for si in range(len(SEEDS))] for k in range(COUNT)]
    nums,dens=(np.array([[[[record[METRICS[m][key]] for m in OUTCOMES] for record in per_seed]
                          for per_seed in scene] for scene in scores]) for key in (0,1))
    draws=[np.array([i]) for i in range(COUNT)]
    pooled,comp=aggregate(names,OUTCOMES,nums,dens,draws,133201+group)
    old=read(archived(SYNTH,"results.json"))["groups"][GROUPS[group]]["pooled"]["4000"]
    for arm,old_arm in LEGACY.items():
        for key in OUTCOMES:
            np.testing.assert_allclose(pooled[arm][key],old[old_arm][key],atol=1e-12,rtol=1e-12)
    rows=[]
    for i in range(COUNT):
        point=ratios(nums[i].mean(axis=0),dens[i].mean(axis=0))
        for method,row in zip(names,point,strict=True):
            rows.append(dict(panel=i,method=method,**dict(zip(OUTCOMES,map(scalar,row),strict=True))))
    return dict(group=GROUPS[group],pairs=COUNT,pooled=pooled,contrasts=comp),rows


def field(name):
    names,panels=check_replay(name)
    folder=OLD if name=="line03" else NEWLINE
    metadata=read(folder/"observed_receipt.json")["shots"]
    y,_=inputs(name)
    if name=="line03":
        with np.load(archived(OLD,"score_arrays.npz")) as a:
            references=a["truth"]
    else:
        acquisition=read(folder/"acquisition.json")
        predeclared=tuple(range(4,115,10))
        assert set(acquisition["shots"])=={str(k) for k in predeclared}
        references=[]
        for row in metadata:
            k=row["shot"]
            p=folder/"sealed"/f"{k:03}.shot"
            require_hash(p,acquisition["shots"][str(k)])
            t=row["first_ms"]
            references.append(decode(p,HARDWARE)[:,t:t+96])
        references=np.stack(references)
    ns,nm,n=panels.shape[:3]
    assert len(metadata)==len(references)==n and ns==len(SEEDS) and nm==len(names)
    nums,dens,rows=[],[],[]
    for i,row in enumerate(metadata):
        ref=references[i]
        np.testing.assert_array_equal((ref[KNOWN]/row["known_peak"]).astype(np.float32),y[i])
        prediction=panels[:,:,i]*row["known_peak"]
        u,v,_,_=score_panel(ref,prediction)
        missing_error=prediction[...,MISSING,:]-ref[MISSING]
        independent=np.array([[sum(float(r@r) for r in trace) for trace in seed] for seed in missing_error])
        np.testing.assert_allclose(u[...,0],independent,rtol=2e-13,atol=2e-13)
        nums.append(u)
        dens.append(np.broadcast_to(v,u.shape))
        value=ratios(u.mean(axis=0),v)
        for m,metrics in zip(names,value,strict=True):
            rows.append(dict(panel=row["ffid"],method=m,time_start_ms=row["first_ms"],
                             timing_windows=int(v[1]), amplitude_windows=int(v[2]),
                             **dict(zip(FIELD_METRICS,map(scalar,metrics),strict=True))))
    num,den=np.stack(nums),np.stack(dens)
    slots=tuple(range(4,60,5)) if name=="line03" else tuple(range(4,115,10))
    shots=np.array([row["shot"] for row in metadata])
    blocks=[np.flatnonzero(np.isin(shots,slots[j:j+2])) for j in range(0,len(slots),2)]
    pooled,comp=aggregate(names,FIELD_METRICS,num,den,[ids for ids in blocks if ids.size],42)
    if name=="line03":
        old=read(archived(OLD,"results.json"))["pooled"]
        for arm,old_arm in LEGACY.items():
            for metric in FIELD_METRICS:
                np.testing.assert_allclose(pooled[arm][metric],old[old_arm][metric],rtol=1e-12,atol=1e-12)
    write_array(HERE/name/"scored_arrays.npz",truth=references,numerators=num,denominators=den)
    return dict(shot_count=n,target_trace_windows=n*len(MISSING),pooled=pooled,contrasts=comp,
                timing_windows=sum(r["timing_windows"] for r in rows[::len(names)]),
                amplitude_windows=sum(r["amplitude_windows"] for r in rows[::len(names)]),
                bootstrap_blocks=sum(bool(ids.size) for ids in blocks),
                crossing_candidate_shots=sum(row["supports_crossing"] is not None for row in metadata)),rows


def main():
    tick=perf_counter()
    verify()
    for fn,digest in read(HERE/"score_lock.json").items():
        require_hash(HERE/fn,digest)
    for name in DATASETS:
        rec=read(HERE/name/"replay.json")
        assert rec["missing_traces_read"]==0 and rec["passed"]
        require_hash(HERE/name/"predictions.npz",rec["forecast_sha256"])
    outputs={}
    for name in DATASETS:
        report,rows=(synth if name in SYNTH_NAMES else field)(name)
        keys=list(dict.fromkeys(key for row in rows for key in row))
        with (HERE/name/"per_panel.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.DictWriter(f,fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        report["prediction_sha256"]=sha(HERE/name/"predictions.npz")
        outputs[name]=report
        nmse="waveform_nmse" if name in SYNTH_NAMES else "nmse"
        print(name, {arm:round(v[nmse],6) for arm,v in report["pooled"].items()},flush=True)
    save_json(HERE/"results.json",dict(datasets=outputs,neural_seeds=SEEDS,total_updates=4000,
              declared_external_line="04",seconds=perf_counter()-tick,
              score_lock_sha256=sha(HERE/"score_lock.json")))


if __name__=="__main__":
    main()

