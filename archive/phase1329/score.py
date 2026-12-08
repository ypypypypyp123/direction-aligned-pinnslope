"""Score the fixed directional mechanism controls and historical baselines."""
import csv
from time import perf_counter

import numpy as np

from data import COUNT, GROUPS, HERE, LABELS, MISSING, SEEDS, SNAPSHOTS, X, fields, save_json, scenario, sha, verify_lock
from score_metrics import metric_stats, panel_scores, signed_projection
from trial import read_json

METRICS = {
    "weak_amp_mae": ("weak_error_sum","weak_traces"),
    "waveform_nmse": ("sse","power"),
    "weak_timing_mae": ("weak_lag_sum","weak_traces"),
    "strong_timing_mae": ("strong_lag_sum","strong_traces"),
    "false_weak_amp": ("false_sum","weak_traces"),
    "false_half_rate": ("false_half_count","weak_traces"),
    "paired_weak_gain": ("gain_times_truth","true_weak_power"),
}
def contrast(first,second):
    return tuple(int(a==first)-int(a==second) for a in LABELS)


CONTRASTS = {
    "two_directions_minus_original":contrast("two_directions","original"),
    "two_directions_minus_observed_single":contrast("two_directions","observed_single"),
    "two_directions_minus_reversed":contrast("two_directions","reversed_counterterm"),
    "two_directions_minus_no_pretrain":contrast("two_directions","no_pretrain"),
    "two_directions_minus_prior":contrast("two_directions","direct_prior"),
    "two_directions_minus_dual_dip":contrast("two_directions","dual_dip"),
}


def scored_pair(present,absent,truth):
    base=panel_scores(present,absent,truth)
    _,templates,location,gain=fields(truth,X[MISSING])
    correlation=(templates[0]*templates[1]).sum(1)/np.prod(np.linalg.norm(templates,axis=-1),axis=0)
    mask=(np.abs(location[0]-location[1])*95<=16)&(np.abs(correlation)<.95)
    response=signed_projection(present-absent,templates)[1,mask]
    base["gain_times_truth"]=float(response@gain[1,mask])
    base["true_weak_power"]=float(gain[1,mask]@gain[1,mask])
    return base


def phase_scores(records):
    return dict(**metric_stats(records),paired_weak_gain=sum(x["gain_times_truth"] for x in records)/
                sum(x["true_weak_power"] for x in records))


def contrasts(paired,bootstrap):
    result={name:{} for name in CONTRASTS}
    for metric,(num,denom) in METRICS.items():
        n,d=[np.array([[sum(row[k] for row in seed_records)
                       for seed_records in zip(*paired[arm],strict=True)] for arm in LABELS])
             for k in (num,denom)]
        point=n.sum(axis=1)/d.sum(axis=1)
        draws=(bootstrap@n.T)/(bootstrap@d.T)
        for name,coefficients in CONTRASTS.items():
            result[name][metric]=dict(effect=float(point@coefficients),
                abs_ci95=np.quantile(draws@coefficients,[.025,.975]).tolist())
    return result


def gates(scores,checks,stress):
    cand=scores["two_directions"]
    mechanism={}
    for baseline,key in (("observed_single","two_directions_minus_observed_single"),
                         ("reversed_counterterm","two_directions_minus_reversed")):
        old=scores[baseline]["weak_amp_mae"]
        effect=checks[key]["weak_amp_mae"]
        mechanism[baseline]=bool(cand["weak_amp_mae"]<=.97*old and effect["abs_ci95"][1]<0)
    comparators=["no_pretrain","direct_prior"]+["dual_dip"]*stress
    applied={}
    for b in comparators:
        base=scores[b]
        criteria={"weak_amp_mae":.97*base["weak_amp_mae"],"waveform_nmse":1.02*base["waveform_nmse"],
                  "weak_timing_mae":base["weak_timing_mae"]+.10,"strong_timing_mae":base["strong_timing_mae"]+.10,
                  "false_weak_amp":base["false_weak_amp"],"false_half_rate":base["false_half_rate"]}
        applied[b]={k:bool(cand[k]<=v+1e-12) for k,v in criteria.items()}
    if stress:
        applied["direct_prior"]["weak_amplitude_interval_below_zero"]=bool(checks["two_directions_minus_prior"]["weak_amp_mae"]["abs_ci95"][1]<0.)
    return dict(mechanism=mechanism,additional_controls=applied,
                passed=all(mechanism.values()) and all(a for q in applied.values() for a in q.values()))


def main():
    verify_lock()
    started=perf_counter()
    receipt=read_json(HERE/"prediction_receipt.json")
    audit=read_json(HERE/"replay_audit.json")
    digest=sha(HERE/"predictions.npz")
    assert audit["passed"] and audit["target_samples_read"]==0
    assert audit["prediction_sha256"]==receipt["prediction_sha256"]==digest
    with np.load(HERE/"predictions.npz") as archive:
        panels=np.take(archive["panels"],MISSING,axis=-2)
    rng=np.random.default_rng(132697)
    report,rows={},[]
    for group,name in enumerate(GROUPS):
        draws=rng.multinomial(COUNT,np.full(COUNT,1./COUNT),size=10000)
        group_scores,group_contrasts,history={},{},{}
        truths=[scenario(group,i) for i in range(COUNT)]
        for step_idx,step in enumerate(SNAPSHOTS):
            matched={arm:[] for arm in LABELS}
            for arm_idx,arm in enumerate(LABELS):
                for seed_idx,seed in enumerate(SEEDS):
                    items=[]
                    for scene,truth in enumerate(truths):
                        present,absent=panels[group,seed_idx,arm_idx,step_idx,2*scene:2*scene+2]
                        record=scored_pair(present,absent,truth)
                        items.append(record)
                        rows.append(dict(group=name,seed=seed,method=arm,step=step,scene=scene,
                                         **phase_scores([record])))
                    matched[arm].append(items)
            group_scores[step]={arm:phase_scores([r for seed_group in record for r in seed_group])
                                for arm,record in matched.items()}
            group_contrasts[step]=contrasts(matched,draws)
            history[step]={arm:float(np.mean([receipt["records"][f"{group}_{s}"][arm]["records"][step_idx]["known_mae"]
                                              for s in SEEDS])) for arm in LABELS if arm not in ("direct_prior","dual_dip")}
        first=[group_scores[SNAPSHOTS[0]][a] for a in ("observed_single","two_directions","reversed_counterterm")]
        assert all(v==first[0] for v in first)
        report[name]=dict(pooled=group_scores,matched_contrasts=group_contrasts,known_fit_mae=history,
                          gate=gates(group_scores[SNAPSHOTS[-1]],group_contrasts[SNAPSHOTS[-1]],group==2))
    save_json("results.json",dict(groups=report,prediction_sha256=digest,scenes_per_group=COUNT,
                 snapshots=SNAPSHOTS,passed_for_independent_field=all(v['gate']['passed'] for v in report.values()),
                 independent_reference_opened=False,seconds=perf_counter()-started))
    with (HERE/"per_scene.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Scored {len(rows)} paired-panel summaries",flush=True)


if __name__=="__main__":
    main()


