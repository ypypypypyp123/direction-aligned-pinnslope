"""Replay the observation-only priors, common prelearning, and all final weights."""
from time import perf_counter
import numpy as np
import torch

from data import COORD,GROUPS,HERE,KNOWN,LABELS,MISS_ID,OBS_ID,SEEDS,SNAPSHOTS,save_json,sha,verify_lock
from encoding import features,infer_directions
from inputs import build_fields,capture
from model import batch_schedule,rate
from trial import (FINETUNE_SALT,NEURAL,NEW,PRE,PRETRAIN_SALT,TOTAL,digest,load_observations,
                   new_models,read_json,source_paths)

def audit_adam(optim,steps,slots):
    state=optim["state"]
    assert len(state)==slots and {int(x["step"]) for x in state.values()}=={steps}
    assert all(torch.isfinite(x[key]).all() for x in state.values() for key in ("exp_avg","exp_avg_sq"))


def verified_files(label,note):
    checkpoint,raw,receipt=source_paths(label)
    assert note==read_json(receipt)
    assert note["state_sha256"]==sha(checkpoint) and note["raw_sha256"]==sha(raw)
    with np.load(raw) as z:
        values=z["raw"]
    return torch.load(checkpoint,map_location="cpu",weights_only=True),values


def main():
    verify_lock()
    start=perf_counter()
    torch.set_num_threads(4)
    device=torch.device("cpu")
    receipt=read_json(HERE/"prediction_receipt.json")
    token=sha(HERE/"predictions.npz")
    assert token==receipt["prediction_sha256"] and receipt["hidden_samples_read"]==0
    assert sha(HERE/"observations.npz")==receipt["observation_sha256"]
    with np.load(HERE/"predictions.npz") as z:
        forecasts,directions,anchors=z["panels"],z["directions"],z["local_fields"]
        np.testing.assert_array_equal(z["known"],KNOWN)
        np.testing.assert_array_equal(z["steps"],SNAPSHOTS)
    locations=np.sort(np.random.default_rng(132989).choice(len(COORD),384,replace=False))
    scored=locations[np.isin(locations,MISS_ID)]
    regular,shared={},{}
    for g,y in enumerate(load_observations()):
        np.testing.assert_array_equal(capture(g),y)
        dir_now=infer_directions(y)
        np.testing.assert_array_equal(dir_now,directions[g])
        p,correct,direct,classic,_=build_fields(y)
        packs=np.stack((p,correct,direct.reshape(len(y),-1),classic.reshape(len(y),-1)))
        np.testing.assert_allclose(packs,anchors[g],atol=1e-10,rtol=1e-10)
        actual=forecasts[g][...,KNOWN,:]
        np.testing.assert_array_equal(actual,np.broadcast_to(y,actual.shape))
        flat=forecasts[g].reshape(len(SEEDS),len(LABELS),len(SNAPSHOTS),len(y),-1)
        for i,method in enumerate((direct,classic),start=len(NEURAL)):
            model_values=method.reshape(len(y),-1)[:,MISS_ID]
            saved=flat[:,i][...,MISS_ID]
            np.testing.assert_allclose(saved,np.broadcast_to(model_values,saved.shape),atol=1e-10,rtol=1e-10)
        bank={kind:torch.tensor(features(COORD[locations],dir_now,kind)[0],dtype=torch.float32)
              for kind in ("original","oriented")}
        scale=np.abs(y).max(axis=(1,2))
        fine=batch_schedule(g,(len(COORD),len(OBS_ID)),TOTAL,FINETUNE_SALT)[1]
        for idx,seed in enumerate(SEEDS):
            prefix=f"{g}_{seed}"
            models=new_models(len(y),seed,device)
            wave,slope=models
            origin=digest(models)
            note=receipt["prelearning"][prefix]
            assert note["initial"]==origin and note["prelearn_steps"]==PRE
            assert note["prelearn_chain"]==batch_schedule(g,(len(MISS_ID),len(OBS_ID)),PRE,PRETRAIN_SALT)[1]
            ready,raw=verified_files("pre_"+prefix,note)
            assert ready["steps"]==PRE
            audit_adam(ready["prelearn_adam"],PRE,10)
            wave.load_state_dict(ready["wave"])
            slope.load_state_dict(ready["slope"])
            assert digest(models)==note["handoff"] and note["handoff"]["slope"]==origin["slope"]
            with torch.no_grad():
                value=wave(bank["oriented"]).squeeze(-1).numpy()*scale[:,None]
            error=float(np.linalg.norm(value-raw[:,locations])/np.linalg.norm(raw[:,locations]))
            assert error<2e-5
            shared[prefix]=error
            del ready
            for slot,arm in enumerate(NEURAL):
                warm=arm in NEW
                entry=receipt["records"][prefix][arm]
                saved,results=verified_files(f"fit_{prefix}_{arm}",entry)
                pre_steps=PRE if warm else 0
                steps=TOTAL-pre_steps
                assert entry["initial"]==origin
                assert entry["handoff"]==(note["handoff"] if warm else origin)
                assert (entry["prelearn_steps"],entry["direct_steps"],entry["batch_chain"])==(pre_steps,steps,fine)
                assert saved["direct_steps"]==steps
                assert entry["forcing_sign"]==NEW.get(arm)
                audit_adam(saved["adam"],steps,16)
                assert saved["torch_rng"].numel()>0 and saved["cuda_rng"].numel()>0
                assert entry["variant"]==("original" if arm=="original" else "oriented")
                for step,record in zip(SNAPSHOTS,entry["records"],strict=True):
                    expected=step-pre_steps
                    assert record["total_steps"]==step and record["direct_steps"]==expected
                    assert record["wave_lr"]==(rate(expected-1,steps) if expected else None)
                if warm:
                    np.testing.assert_array_equal(results[0],raw)
                np.testing.assert_array_equal(flat[idx,slot][...,scored],results[...,scored])
                wave.load_state_dict(saved["wave"])
                slope.load_state_dict(saved["slope"])
                assert all(torch.isfinite(p).all() for p in slope.parameters())
                with torch.no_grad():
                    value=wave(bank[entry["variant"]]).squeeze(-1).numpy()*scale[:,None]
                error=float(np.linalg.norm(value-results[-1][:,locations])/np.linalg.norm(results[-1][:,locations]))
                assert error<2e-5
                regular[prefix+"_"+arm]=error
                del saved
    report=dict(passed=True,target_samples_read=0,prediction_sha256=token,seconds=perf_counter()-start,
                fixed_total_budget=True,common_warm_weights_verified=True,
                prelearn_cpu_replay=shared,terminal_cpu_replay=regular,
                max_relative_l2=max([*shared.values(),*regular.values()]))
    save_json("replay_audit.json",report)
    print(f"Checked {len(shared)} initial and {len(regular)} final checkpoints",flush=True)

if __name__=="__main__":
    main()

