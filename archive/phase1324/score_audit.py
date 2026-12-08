"""Independent verification of pooled primary and safety metrics from predictions."""
import json

import numpy as np

from data import COUNT, HERE, LABELS, MISSING, SNAPSHOTS, fields, save_json, scenario, sha, verify_lock, X


def lags(y, ref):
    a = ref[4:-4]
    scores = []
    for q in range(9):
        b = y[q:q+len(a)]
        scores.append(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))
    j = int(np.argmax(scores))
    return abs(j-4) if scores[j]>=.60 else 4


def main():
    verify_lock()
    receipt = json.loads((HERE/"prediction_receipt.json").read_text())
    assert sha(HERE/"predictions.npz")==receipt["prediction_sha256"]
    source = json.loads((HERE/"results.json").read_text())
    with np.load(HERE/"predictions.npz") as f:
        predictions = np.take(f["panels"],MISSING,axis=-2)
    audit = {}
    names = ("waveform_nmse","weak_amp_mae","weak_timing_mae","strong_timing_mae","false_weak_amp","false_half_rate")
    for group,(key,report) in enumerate(source["groups"].items()):
        checked_by_step = {}
        for step in (800, 3200):
            slot = SNAPSHOTS.index(step)
            checked = {}
            for a,label in enumerate(LABELS):
                total = np.zeros(8)
                for i in range(COUNT):
                    waves,templates,trajectory,amps = fields(scenario(group,i),X[MISSING])
                    for seed in range(predictions.shape[1]):
                        y,z = predictions[group,seed,a,slot,2*i:2*i+2]
                        diff = y-waves.sum(0)
                        total[:2] += [np.sum(diff**2),np.sum(waves.sum(0)**2)]
                        for j,t in enumerate(templates.transpose(1,2,0)):
                            f = np.linalg.lstsq(t,y[j],rcond=None)[0]
                            total[7] += lags(y[j]-f[1]*t[:,1],waves[0,j])
                            cosine = abs(t[:,0] @ t[:,1])/np.prod(np.linalg.norm(t,axis=0))
                            if cosine>=.95 or abs(trajectory[0,j]-trajectory[1,j])*95>16:
                                continue
                            f0 = np.linalg.lstsq(t,z[j],rcond=None)[0]
                            total[2] += abs(f[1]-amps[1,j])
                            total[3] += abs(f0[1])
                            total[4] += abs(f0[1])>=.5*abs(amps[1,j])
                            total[5] += lags(y[j]-f[0]*t[:,0],waves[1,j])
                            total[6] += 1
                sse,power,err,false,half,weak_lag,n,strong_lag = total
                manual = np.array([sse/power,err/n,weak_lag/n,strong_lag/(COUNT*predictions.shape[1]*len(MISSING)),
                                   false/n,half/n])
                reported = np.array([report["pooled"][str(step)][label][k] for k in names])
                np.testing.assert_allclose(manual,reported,atol=1e-9,rtol=1e-9)
                checked[label] = float(np.max(np.abs(manual-reported)))
            checked_by_step[str(step)] = checked
        audit[key] = checked_by_step
    save_json("score_audit.json",dict(passed=True,score_sha256=sha(HERE/"results.json"),
        check="Independent NumPy least squares and explicit correlation lag scan",
        maximum_absolute_delta=max(q for d in audit.values() for by_arm in d.values() for q in by_arm.values()),groups=audit))
    print(audit)

if __name__=="__main__":
    main()
