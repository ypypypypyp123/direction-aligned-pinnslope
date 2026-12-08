"""Matched total-budget reconstruction on untouched synthetic draws."""
import argparse
import json
import os
from time import perf_counter

import numpy as np
import torch

from data import COORD,GROUPS,HERE,KNOWN,LABELS,MISSING,MISS_ID,OBS_ID,SEEDS,SNAPSHOTS,STEPS,T,X,save_json,save_npz,sha,verify_lock
from encoding import features,infer_directions
from inputs import build_fields,capture
from model import (PanelNetwork,SLOPE_WIDTHS,WAVE_WIDTHS,atomic_torch,batch_schedule,configure,
                   float_array,parameter_count,rate,sync,tensor_digest,unpack_prediction)

PRE=800
TOTAL=PRE+STEPS
NEW={"observed_single":0.,"two_directions":1.,"reversed_counterterm":-1.}
NEURAL=LABELS[:-2]
FINETUNE_SALT=132943
PRETRAIN_SALT=132955


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_observations():
    source=HERE/"observations.npz"
    receipt=read_json(HERE/"observation_receipt.json")
    assert sha(source)==receipt["sha256"] and not receipt["hidden_truth_generated"]
    with np.load(source) as z:
        np.testing.assert_array_equal(z["known"],KNOWN)
        np.testing.assert_array_equal(z["missing"],MISSING)
        return z["from_known"]


def new_models(panels,seed,device):
    torch.manual_seed(seed)
    return (PanelNetwork(WAVE_WIDTHS,panels,device),PanelNetwork(SLOPE_WIDTHS,panels,device))


def digest(models):
    wave,slope=models
    return dict(wave=tensor_digest(wave),slope=tensor_digest(slope))


def source_paths(label):
    return tuple(HERE/f"{label}.{ext}" for ext in ("pt","npz","json"))


def fit_prelearn(group,seed,y,direction,prior,device,steps):
    f=float_array(features(COORD,direction,"oriented")[0],device)
    scale=np.abs(y).max(axis=(1,2))
    values=float_array(y.reshape(len(y),-1)/scale[:,None],device)
    target=float_array(prior.reshape(len(y),-1)/scale[:,None],device)
    wave,slope=new_models(len(y),seed,device)
    initial=digest((wave,slope))
    paired,chain=batch_schedule(group,(len(MISS_ID),len(OBS_ID)),steps,PRETRAIN_SALT)
    mi,oi=[torch.as_tensor(z,device=device) for z in paired]
    obs=torch.as_tensor(OBS_ID,device=device)
    missing=torch.as_tensor(MISS_ID,device=device)
    adam=torch.optim.Adam(wave.parameters(),lr=.001,fused=True)
    sync(device)
    started=perf_counter()
    for k in range(steps):
        adam.param_groups[0]["lr"]=rate(k,steps)
        adam.zero_grad(set_to_none=True)
        a,b=missing[mi[k]],oi[k]
        sampled=torch.cat((a,obs[b]))
        pred=wave(f[:,sampled]).squeeze(-1)
        desired=torch.cat((target[:,a],values[:,b]),dim=1)
        (pred-desired).square().mean(dim=1).sum().backward()
        adam.step()
    sync(device)
    spent=perf_counter()-started
    assert {int(x["step"]) for x in adam.state.values()}=={steps}
    state=dict(wave={n:v.cpu() for n,v in wave.state_dict().items()},
               slope={n:v.cpu() for n,v in slope.state_dict().items()},
               prelearn_adam=adam.state_dict(),steps=steps,torch_rng=torch.random.get_rng_state(),
               cuda_rng=torch.cuda.get_rng_state(device))
    report=dict(prelearn_steps=steps,seconds=spent,initial=initial,
                handoff=digest((wave,slope)),prelearn_chain=chain)
    assert report["handoff"]["slope"]==initial["slope"]
    return state,report,unpack_prediction(wave,f,scale)


def get_prelearn(group,seed,y,direction,prior,device):
    checkpoint,pred,detail=source_paths(f"pre_{group}_{seed}")
    if detail.is_file():
        note=read_json(detail)
        assert sha(checkpoint)==note["state_sha256"] and sha(pred)==note["raw_sha256"]
        with np.load(pred) as z:
            raw=z["raw"]
        return torch.load(checkpoint,map_location="cpu",weights_only=True),note,raw
    state,note,raw=fit_prelearn(group,seed,y,direction,prior,device,PRE)
    atomic_torch(checkpoint,state)
    save_npz(pred.name,raw=raw)
    note.update(state_sha256=sha(checkpoint),raw_sha256=sha(pred))
    save_json(detail.name,note)
    print(f"Shared prelearning g{group} s{seed}: {note['seconds']:.1f} s",flush=True)
    return state,note,raw


def optimize(group,seed,arm,y,angle,fields,initial,device,smoke=False):
    strong,force=fields
    wave,slope=new_models(len(y),seed,device)
    origin=digest((wave,slope))
    pre=arm in NEW
    budget=TOTAL-PRE*pre if not smoke else 50
    checkpoints=([step-PRE*pre for step in SNAPSHOTS] if not smoke else [0,50])
    if pre:
        state,note,initial_raw=initial
        assert origin==note["initial"]
        wave.load_state_dict(state["wave"])
        slope.load_state_dict(state["slope"])
        torch.random.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"],device)
    handoff=digest((wave,slope))
    assert handoff["slope"]==origin["slope"]
    scale=np.abs(y).max(axis=(1,2))
    observed=float_array(y.reshape(len(y),-1)/scale[:,None],device)
    ids=torch.as_tensor(OBS_ID,device=device)
    kind="original" if arm=="original" else "oriented"
    f,fx,ft=[float_array(v,device) for v in features(COORD,angle,kind)]
    grid=float_array(COORD,device)[None].expand(len(y),-1,-1)
    if pre:
        q=float_array(strong,device)[:,:,None]
        with torch.no_grad():
            adjustment=q-slope(grid)
            torch.testing.assert_close(slope(grid)+adjustment,q,atol=1e-7,rtol=1e-6)
        drive=float_array(force,device)
    adam=torch.optim.Adam([dict(params=wave.parameters(),lr=.001),
                           dict(params=slope.parameters(),lr=.001)],fused=True)
    assert not adam.state and (parameter_count(wave,len(y)),parameter_count(slope,len(y)))==(829953,15)
    draws,chain=batch_schedule(group,(len(COORD),len(OBS_ID)),TOTAL,FINETUNE_SALT)
    gi,oi=[torch.as_tensor(v,device=device) for v in draws]
    values,points=[],[]
    seconds=0.

    def capture_state(step,lr):
        raw=unpack_prediction(wave,f,scale)
        values.append(raw)
        points.append(dict(total_steps=step+(PRE if pre and not smoke else 0),direct_steps=step,
                wave_lr=lr,training_seconds=seconds,
                known_mae=float(np.abs(raw[:,OBS_ID]-y.reshape(len(y),-1)).mean())))

    if checkpoints[0]==0:
        capture_state(0,None)
        if pre:
            np.testing.assert_array_equal(values[0],initial_raw)
    sync(device)
    tick=perf_counter()
    for k in range(budget):
        lr=rate(k,budget)
        adam.param_groups[0]["lr"]=lr
        adam.zero_grad(set_to_none=True)
        gx,obs=gi[k],oi[k]
        nodes=torch.cat((gx,ids[obs]))
        p=slope(grid[:,gx])
        if pre:
            p=p+adjustment[:,gx]
        tangent=fx[:,gx]+p*ft[:,gx]
        residual,predict=wave.residual_and_values(f[:,nodes],tangent,gx.numel())
        if pre:
            residual=residual+NEW[arm]*drive[:,gx]
        (100.*(predict-observed[:,obs]).abs().mean(dim=1)+residual.square().mean(dim=1)).sum().backward()
        adam.step()
        if k+1 in checkpoints:
            sync(device)
            seconds+=perf_counter()-tick
            capture_state(k+1,lr)
            tick=perf_counter()
    assert {int(p["step"]) for p in adam.state.values()}=={budget}
    state=dict(wave=wave.state_dict(),slope=slope.state_dict(),adam=adam.state_dict(),
               torch_rng=torch.random.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),direct_steps=budget)
    entry=dict(arm=arm,prelearn_steps=PRE*pre if not smoke else (initial[1]["prelearn_steps"] if pre else 0),
                direct_steps=budget,initial=origin,handoff=handoff,batch_chain=chain,records=points,
                variant=kind,forcing_sign=NEW.get(arm))
    return np.stack(values),entry,state


def save_arm(group,seed,arm,y,direction,priors,state,device):
    checkpoint,raw,record=source_paths(f"fit_{group}_{seed}_{arm}")
    if record.is_file():
        note=read_json(record)
        assert sha(checkpoint)==note["state_sha256"] and sha(raw)==note["raw_sha256"]
        with np.load(raw) as z:
            return z["raw"],note
    values,note,trained=optimize(group,seed,arm,y,direction,priors,state,device)
    atomic_torch(checkpoint,trained)
    save_npz(raw.name,raw=values)
    note.update(state_sha256=sha(checkpoint),raw_sha256=sha(raw))
    save_json(record.name,note)
    print(f"g{group} s{seed} {arm}: {note['direct_steps']} direct steps in "
          f"{note['records'][-1]['training_seconds']:.2f} training s",flush=True)
    return values,note


def predict(device):
    verify_lock()
    begin=perf_counter()
    result,dirs,components,notes,prestage,history=[],[],[],{},{},{}
    for group,y in enumerate(load_observations()):
        angle=infer_directions(y)
        strong,force,direct,classic,observed_fit=build_fields(y)
        dirs.append(angle)
        components.append(np.stack((strong,force,direct.reshape(len(y),-1),classic.reshape(len(y),-1))))
        history[GROUPS[group]]=observed_fit
        base=np.stack([np.broadcast_to(v.reshape(len(y),-1),(len(SNAPSHOTS),len(y),len(COORD)))
                       for v in (direct,classic)])
        seeds=[]
        for seed in SEEDS:
            start=get_prelearn(group,seed,y,angle,direct,device)
            prestage[f"{group}_{seed}"]=start[1]
            forecasts,stats=[],{}
            for arm in NEURAL:
                p,rec=save_arm(group,seed,arm,y,angle,(strong,force),start,device)
                forecasts.append(p)
                stats[arm]=rec
            assert len({v["initial"]["wave"] for v in stats.values()})==1
            assert len({v["batch_chain"] for v in stats.values()})==1
            notes[f"{group}_{seed}"]=stats
            seeds.append(np.concatenate((np.stack(forecasts),base),axis=0))
        panel=np.stack(seeds)
        panel[...,OBS_ID]=y.reshape(len(y),-1)
        result.append(panel.reshape(len(SEEDS),len(LABELS),len(SNAPSHOTS),len(y),len(X),len(T)))
    save_npz("predictions.npz",panels=np.stack(result),directions=np.stack(dirs),
             local_fields=np.stack(components),known=KNOWN,steps=SNAPSHOTS)
    save_json("prediction_receipt.json",dict(prediction_sha256=sha(HERE/"predictions.npz"),
        observation_sha256=sha(HERE/"observations.npz"),records=notes,prelearning=prestage,
        fit_diagnostics=history,groups=GROUPS,hidden_samples_read=0,seconds=perf_counter()-begin))


def preflight(device):
    y=capture(2,smoke=True)
    angle=infer_directions(y)
    s,drive,p,_,_=build_fields(y)
    stage=fit_prelearn(2,42,y,angle,p,device,80)
    timings={"prelearn_s_per_update":stage[1]["seconds"]/80.}
    for arm in ("original","two_directions"):
        values,receipt,_=optimize(2,42,arm,y,angle,(s,drive),stage,device,smoke=True)
        assert values.shape==(2,len(y),len(COORD)) and np.isfinite(values).all()
        timings[arm+"_s_per_update"]=receipt["records"][-1]["training_seconds"]/50.
    save_json("preflight.json",dict(smoke_rng_only=True,panels=len(y),timing=timings))
    print(timings,flush=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("predict","preflight"))
    mode=cli.parse_args().mode
    verify_lock()
    device=configure()
    if device.type!="cuda":
        raise RuntimeError("This trial predeclares a single CUDA device")
    lock=HERE/"active.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        if mode=="preflight":
            preflight(device)
        else:
            save_json("execution_status.json",dict(status="running",pid=os.getpid()))
            predict(device)
            save_json("execution_status.json",dict(status="predicted",pid=os.getpid()))
    except BaseException as error:
        if mode=="predict":
            save_json("execution_status.json",dict(status="interrupted",pid=os.getpid(),error=repr(error)))
        raise
    finally:
        lock.unlink()


if __name__=="__main__":
    main()

