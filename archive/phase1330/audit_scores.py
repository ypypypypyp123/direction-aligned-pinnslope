"""Verify field data and waveform/coherent proxy scores independently."""
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

from acquire import HERE, save_json, sha


def correl(x, y):
    norm = float(np.linalg.norm(x)) * float(np.linalg.norm(y))
    return float(np.dot(x, y)) / norm if norm else 0.


def aligned(template, wave, t):
    pairs = [(lag,wave[t-12+lag:t+12+lag]) for lag in range(-4,5)]
    lag, best = max(pairs, key=lambda item: correl(template,item[1]))
    return correl(template,best), lag, float(np.dot(template,best))/float(np.dot(template,template))


def main():
    receipt = json.loads((HERE/"observed_receipt.json").read_text())
    pred_path = HERE/"predictions.npz"
    results = json.loads((HERE/"results.json").read_text())
    assert results["prediction_file"] == sha(pred_path)
    with np.load(pred_path) as z:
        p = z["panels"]
    with np.load(HERE/"score_arrays.npz") as z:
        y, expected_timing, expected_low, num, den = (z[k] for k in
                                                     ("truth","timing","low_energy","numerators","denominators"))
    diff = []
    for n, metadata in enumerate(receipt["shots"]):
        ref = y[n]
        estimates = p[:,:,n]*metadata["known_peak"]
        field_set = []
        missing = [i for i in range(ref.shape[0]) if i%5]
        error_sq = np.zeros(estimates.shape[:2])
        for i in missing:
            error_sq += np.sum((ref[i]-estimates[:,:,i])**2,axis=-1)
            for j, t in enumerate((24,48,72)):
                template = ref[i,t-12:t+12]
                energy = float(np.dot(template,template))
                if (energy and all(aligned(template,ref[i+d],t)[0]>=.75 for d in (-1,1))):
                    field_set.append((energy, i, j))
        field_set.sort()
        coherent = field_set[len(field_set)//5:]
        low = coherent[:(len(coherent)+3)//4]
        timing_mask = np.zeros_like(expected_timing[n])
        low_mask = np.zeros_like(expected_low[n])
        missing_map = {i:k for k,i in enumerate(missing)}
        for group, target in ((coherent,timing_mask),(low,low_mask)):
            for _, i, j in group:
                target[missing_map[i],j] = True
        np.testing.assert_array_equal(timing_mask,expected_timing[n])
        np.testing.assert_array_equal(low_mask,expected_low[n])
        n2 = np.zeros_like(num[n])
        n2[...,0] = error_sq
        d2 = np.array([sum(float(np.dot(ref[i],ref[i])) for i in missing),
                       len(coherent),len(low),len(coherent)])
        for s in range(p.shape[0]):
            for m in range(p.shape[1]):
                for _, i, j in coherent:
                    t = (24,48,72)[j]
                    corr, lag, coeff = aligned(ref[i,t-12:t+12],estimates[s,m,i],t)
                    n2[s,m,1] += abs(lag) if corr>=.60 else 4
                    n2[s,m,3] += corr<.60
                    if low_mask[missing_map[i],j]:
                        n2[s,m,2] += abs(coeff-1)
        np.testing.assert_allclose(n2,num[n],rtol=2e-13,atol=2e-13)
        np.testing.assert_allclose(d2,den[n],rtol=2e-13,atol=2e-13)
        diff.append(float(max(np.max(np.abs(n2-num[n])),np.max(np.abs(d2-den[n])))))
    save_json(HERE/"score_audit.json",dict(passed=True,maximum_absolute_difference=max(diff),
              observation_sha256=results["observation_file"],
              prediction_sha256=results["prediction_file"],score_sha256=sha(HERE/"results.json"),
              checked_shots=len(y),checked_seeds=p.shape[0],checked_methods=p.shape[1]))
    print(f"Scores rechecked on {len(y)} shots, max absolute accumulator difference {max(diff):.3g}.")


if __name__=="__main__":
    main()

