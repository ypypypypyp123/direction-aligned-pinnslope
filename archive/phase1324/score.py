"""Score only sealed synthetic predictions and retain all budgets and controls."""
import csv
import json
from time import perf_counter

import numpy as np

from data import (COUNT, HERE, KNOWN, LABELS, MISSING, SEEDS, SNAPSHOTS,
                  STEPS, observations, save_json, scenario, sha, verify_lock)
from score_metrics import checks, metric_stats, panel_scores
from train import NEURAL

METRICS = {
    "waveform_nmse": ("sse", "power"),
    "weak_amp_mae": ("weak_error_sum", "weak_traces"),
    "weak_timing_mae": ("weak_lag_sum", "weak_traces"),
    "strong_timing_mae": ("strong_lag_sum", "strong_traces"),
    "false_weak_amp": ("false_sum", "weak_traces"),
    "false_half_rate": ("false_half_count", "weak_traces"),
}


def bootstrap(a, b, draw):
    def resample(rows, key):
        data = np.asarray([[r[key] for r in run] for run in rows])
        return draw @ data.sum(axis=0)

    def measure(rows, numerator, denominator):
        return resample(rows,numerator) / resample(rows,denominator)

    result = {}
    for metric, (n, d) in METRICS.items():
        av, bv = measure(a,n,d), measure(b,n,d)
        item = {"abs_ci95": np.quantile(av-bv,[.025,.975]).tolist()}
        if np.all(bv>0):
            item["relative_pct_ci95"] = np.quantile(100*(av/bv-1),[.025,.975]).tolist()
        result[metric] = item
    return result


def collect(data, meta, group, draw):
    rows, pooled, sets, by_seed = [], {}, {}, {}
    for ts, step in enumerate(SNAPSHOTS):
        metrics = {name: [] for name in LABELS}
        for pos, seed in enumerate(SEEDS):
            for slot, name in enumerate(LABELS):
                samples = []
                for p in range(COUNT):
                    present, absent = data[pos,slot,ts,2*p:2*p+2][:,MISSING]
                    record = panel_scores(present,absent,scenario(group,p))
                    samples.append(record)
                    rows.append(dict(group=group,seed=seed,method=name,step=step,scene=p,
                                     **metric_stats([record])))
                metrics[name].append(samples)
        sets[step] = metrics
        pooled[step] = {name:metric_stats([r for run in records for r in run])
                        for name,records in metrics.items()}
        by_seed[step] = {str(seed):{name:metric_stats(records[pos])
                                  for name,records in metrics.items()}
                         for pos,seed in enumerate(SEEDS)}
    terminal = {a:bootstrap(sets[STEPS]["oriented"], sets[STEPS][a], draw)
                for a in LABELS if a!="oriented"}
    cross_budget = bootstrap(sets[800]["oriented"], sets[STEPS]["original"],draw)
    contrasts = {step:bootstrap(sets[step]["oriented"],sets[step]["original"],draw)["waveform_nmse"]
                 for step in SNAPSHOTS}
    trajectories = {}
    for a in NEURAL:
        trajectories[a] = []
        for ts, step in enumerate(SNAPSHOTS):
            notes = [meta[f"{group}_{seed}"][a]["snapshots"][ts] for seed in SEEDS]
            metrics = pooled[step][a]
            nmse = metrics["waveform_nmse"]
            trajectories[a].append(dict(step=step,waveform_nmse=nmse,snr_db=-10*np.log10(nmse),
                preclamp_known_mae=float(np.mean([r["fitted_observation_mae"] for r in notes])),
                mean_group_seed_training_s=float(np.mean([r["training_seconds"] for r in notes]))))
    first_budget = {
        a: {str(target):next((p["step"] for p in path if p["waveform_nmse"] <= target),None)
            for target in (.10,.05)}
        for a,path in trajectories.items()
    }
    return dict(pooled=pooled,per_seed=by_seed,terminal_confidence=terminal,
                oriented_800_minus_original_3200=cross_budget,matched_snapshot_nmse_contrasts=contrasts,
                train_curves=trajectories,first_snapshot_for_fixed_targets=first_budget,
                terminal_gate=checks(pooled[STEPS])), rows


def main():
    verify_lock()
    tick = perf_counter()
    result = json.loads((HERE/"prediction_receipt.json").read_text(encoding="utf-8"))
    audit = json.loads((HERE/"replay_audit.json").read_text(encoding="utf-8"))
    assert audit["passed"] and audit["target_samples_read"]==0
    assert sha(HERE/"predictions.npz")==result["prediction_sha256"]==audit["prediction_sha256"]
    with np.load(HERE/"predictions.npz") as bundle:
        panels = bundle["panels"]
    rng = np.random.default_rng(132479)
    report, rows = {}, []
    for group, kind in enumerate(("straight","curvature_phase_stress")):
        observed = observations(group)
        np.testing.assert_array_equal(panels[group][...,KNOWN,:],
            np.broadcast_to(observed,panels[group][...,KNOWN,:].shape))
        draw = rng.multinomial(COUNT,np.full(COUNT,1./COUNT),size=10000)
        report[kind], extra = collect(panels[group],result["records"],group,draw)
        rows.extend(extra)
    save_json("results.json",dict(groups=report,scenes_per_group=COUNT,steps=SNAPSHOTS,
              no_weak_panels_paired=True,field_reference_opened=False,
              scored_prediction_sha256=audit["prediction_sha256"],scoring_seconds=perf_counter()-tick))
    with (HERE/"per_scene.csv").open("w",encoding="utf-8-sig",newline="") as dest:
        writer = csv.DictWriter(dest,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({k:dict(terminal=v["pooled"][STEPS],wave_contrasts=v["matched_snapshot_nmse_contrasts"],
                            first_budget=v["first_snapshot_for_fixed_targets"],
                            gate=v["terminal_gate"]["passed"])
                      for k,v in report.items()},indent=2),flush=True)


if __name__=="__main__":
    main()

