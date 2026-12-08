# Generated from the frozen phase1329 optimize function with separate switches.
from time import perf_counter

import numpy as np
import torch

from data import COORD, OBS_ID, SNAPSHOTS
from encoding import features
from model import batch_schedule, float_array, parameter_count, rate, sync, unpack_prediction
from trial import FINETUNE_SALT, PRE, TOTAL, digest, new_models

def optimize_ablated(group,seed,arm,y,angle,fields,initial,device,smoke=False):
    strong,_=fields
    wave,slope=new_models(len(y),seed,device)
    origin=digest((wave,slope))
    assert arm in ("direction_prelearn", "direction_anchor")
    pre=arm == "direction_prelearn"
    anchored=arm == "direction_anchor"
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
    if anchored:
        q=float_array(strong,device)[:,:,None]
        with torch.no_grad():
            adjustment=q-slope(grid)
            torch.testing.assert_close(slope(grid)+adjustment,q,atol=1e-7,rtol=1e-6)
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
        if anchored:
            p=p+adjustment[:,gx]
        tangent=fx[:,gx]+p*ft[:,gx]
        residual,predict=wave.residual_and_values(f[:,nodes],tangent,gx.numel())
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
                variant=kind,forcing_sign=None,anchored=anchored)
    return np.stack(values),entry,state

