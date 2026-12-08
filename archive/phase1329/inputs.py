"""Generate prediction inputs and rebuild the observation-only two-event fields."""
import numpy as np

from data import COUNT,GROUPS,HERE,KNOWN,MISSING,T,X,fields,save_json,save_npz,scenario,sha,verify_lock
from reference import fields_from_observed
from teachers import interpolate


def capture(group,count=COUNT,smoke=False):
    collected=[]
    for k in range(count):
        strong,weak=fields(scenario(group,k,smoke),X[KNOWN])[0]
        rng=np.random.default_rng(np.random.SeedSequence((132972,group,k,int(smoke))))
        white=rng.normal(0.,(.022,.028,.034)[group],strong.shape)
        if group==2:
            white=(white+.55*np.pad(white[:,:-1],((0,0),(1,0)))+
                   .4*np.pad(white[:-1,:],((1,0),(0,0))))/np.sqrt(1+.55**2+.4**2)
        baseline=strong+white
        collected.extend((baseline+weak,baseline))
    return np.array(collected,dtype=np.float32)


def build_fields(y):
    p,drive,estimates,record=fields_from_observed(y)
    predicted=estimates.sum(axis=1).reshape(len(y),len(X),len(T))
    prior=predicted+interpolate(y-predicted[:,KNOWN])
    np.testing.assert_allclose(prior[:,KNOWN],y,rtol=0.,atol=2e-15)
    prior[:,KNOWN]=y
    return p,drive,prior,predicted,record


def freeze_inputs():
    verify_lock()
    save_npz("observations.npz",from_known=np.stack([capture(g) for g in range(len(GROUPS))]),
             known=KNOWN,missing=MISSING)
    save_json("observation_receipt.json",dict(sha256=sha(HERE/"observations.npz"),groups=GROUPS,
                  scenes_per_group=COUNT,hidden_truth_generated=False))


if __name__=="__main__":
    freeze_inputs()

