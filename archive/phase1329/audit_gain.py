"""Independently check through-origin paired weak-reflection gain."""
import numpy as np

from data import COUNT, GROUPS, HERE, LABELS, MISSING, SNAPSHOTS, X, fields, save_json, scenario, sha
from trial import read_json


def main():
    score=read_json(HERE/"results.json")
    assert score["prediction_sha256"]==sha(HERE/"predictions.npz")
    with np.load(HERE/"predictions.npz") as bundle:
        predictions=np.take(bundle["panels"],MISSING,axis=-2)
    errors={}
    for g,group in enumerate(GROUPS):
        numerator=np.zeros((len(LABELS),len(SNAPSHOTS)))
        denominator=0.
        for i in range(COUNT):
            _,templates,time,amp=fields(scenario(g,i),X[MISSING])
            paired=predictions[g,:,:, :,2*i]-predictions[g,:,:, :,2*i+1]
            for j,H in enumerate(templates.transpose(1,2,0)):
                correlation=abs(H[:,0]@H[:,1])/np.prod(np.linalg.norm(H,axis=0))
                if correlation>=.95 or abs(time[0,j]-time[1,j])*95>16:
                    continue
                y=paired[...,j,:].reshape(-1,paired.shape[-1]).T
                response=np.linalg.lstsq(H,y,rcond=None)[0][1].reshape(paired.shape[:3])
                numerator+=response.sum(axis=0)*amp[1,j]
                denominator+=predictions.shape[1]*amp[1,j]**2
        gain=numerator/denominator
        stored=np.array([[score["groups"][group]["pooled"][str(step)][a]["paired_weak_gain"]
                          for step in SNAPSHOTS] for a in LABELS])
        np.testing.assert_allclose(gain,stored,atol=1e-9,rtol=1e-9)
        errors[group]=float(np.abs(gain-stored).max())
    save_json("paired_gain_audit.json",dict(passed=True,maximum_absolute_delta=max(errors.values()),
                  errors=errors,results_sha256=sha(HERE/"results.json")))


if __name__=="__main__":
    main()

