"""Run and independently replay the fixed PINNslope ablations."""
import argparse
import gc
import os
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
SYNTH = HERE.parent/"phase1329"
OLD = HERE.parent/"phase1330"
NEWLINE = HERE/"line04"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
sys.path.insert(0,str(OLD))
from acquire import save_json, sha
from field_run import FIELD_METHODS, fixed_fields, read, write_array
import numpy as np
import torch
from audit import audit_adam
from data import COORD, GROUPS, KNOWN, LABELS, MISS_ID, OBS_ID, SEEDS, T, X
from encoding import features
from model import atomic_torch, batch_schedule, configure, unpack_prediction
from trial import FINETUNE_SALT, PRE, TOTAL, digest, fit_prelearn, new_models, optimize
from optimizer import optimize_ablated

ARMS = ("original","direction","direction_prelearn","direction_anchor","version2")
ABLATED = ARMS[2:4]
WARM = ("direction_prelearn","version2")
CLASSIC = tuple(FIELD_METHODS[5:])
ALL = (*ARMS,*CLASSIC)
LEGACY = {"original":"original","direction":"no_pretrain","version2":"observed_single"}
SYNTH_NAMES = tuple(f"s{i}" for i in range(len(GROUPS)))
DATASETS = (*SYNTH_NAMES,"line03","line04")
HISTORICAL = (SYNTH,OLD)


def require_hash(path, expected):
    if expected != sha(path):
        raise ValueError(f"Digest mismatch: {path}")


def archived(folder, name):
    path=folder/name
    require_hash(path,read(folder/"completion.json")["hashes"][name])
    return path


def verify():
    for name,digest_value in read(HERE/"lock.json").items():
        require_hash(HERE/name,digest_value)
    for name in ("trial.py","model.py","encoding.py","data.py","inputs.py","classic.py",
                 "reference.py","teachers.py","audit.py","score.py","score_metrics.py"):
        archived(SYNTH,name)
    for name in ("field_run.py","acquire.py","score_field.py"):
        archived(OLD,name)


def inputs(name):
    if name in SYNTH_NAMES:
        group=int(name[-1])
        path=archived(SYNTH,"observations.npz")
        with np.load(path) as archive:
            return archive["from_known"][group],group
    folder=OLD if name=="line03" else NEWLINE
    receipt=read(folder/"observed_receipt.json")
    path=folder/"observations.npz"
    require_hash(path,receipt["observation_sha256"])
    assert receipt["missing_traces_decoded"]==0
    with np.load(path) as archive:
        return archive["y"],0


def local_fields(name,y):
    if name in SYNTH_NAMES:
        path=archived(SYNTH,"predictions.npz")
        group=int(name[-1])
        with np.load(path) as archive:
            dirs=archive["directions"][group]
            slope,drive,*_ = archive["local_fields"][group]
        return dirs,slope,drive,None,None
    return fixed_fields(y)


def prelearn(name,group,seed,y,dirs,direct,device):
    if name in SYNTH_NAMES:
        rec=read(SYNTH/"prediction_receipt.json")["prelearning"][f"{group}_{seed}"]
        path=archived(SYNTH,f"pre_{group}_{seed}.pt")
        arr=archived(SYNTH,f"pre_{group}_{seed}.npz")
        require_hash(path,rec["state_sha256"])
        require_hash(arr,rec["raw_sha256"])
        with np.load(arr) as archive:
            raw=archive["raw"]
    elif name=="line03":
        rec=read(OLD/"prediction_receipt.json")["records"][str(seed)]["pre"]
        path=OLD/"checkpoints"/f"{seed}_pre.pt"
        require_hash(path,rec["checkpoint_sha256"])
        raw=None
    else:
        directory=HERE/name
        path=directory/f"{seed}_pre.pt"
        note_path=directory/f"{seed}_pre.json"
        arr=directory/f"{seed}_pre.npz"
        if not note_path.is_file():
            state,note,raw=fit_prelearn(group,seed,y,dirs,direct,device,PRE)
            atomic_torch(path,state)
            write_array(arr,raw=raw)
            save_json(note_path,dict(**note,state_sha256=sha(path),raw_sha256=sha(arr)))
        rec=read(note_path)
        require_hash(path,rec["state_sha256"])
        require_hash(arr,rec["raw_sha256"])
        with np.load(arr) as archive:
            raw=archive["raw"]
    state=torch.load(path,map_location="cpu",weights_only=True)
    assert state["steps"]==PRE and rec["prelearn_steps"]==PRE
    if raw is None:
        wave,slope=new_models(len(y),seed,device)
        wave.load_state_dict(state["wave"])
        slope.load_state_dict(state["slope"])
        assert digest((wave,slope))==rec["handoff"]
        feat=torch.as_tensor(features(COORD,dirs,"oriented")[0],device=device,dtype=torch.float32)
        raw=unpack_prediction(wave,feat,np.abs(y).max(axis=(1,2)))
    return state,rec,raw


def checkpoint_paths(name,seed,arm):
    prefix=HERE/name/f"{seed}_{arm}"
    return [prefix.with_suffix(ext) for ext in (".pt",".npz",".json")]


def predict_dataset(name,device):
    y,group=inputs(name)
    (HERE/name).mkdir(exist_ok=True)
    start=perf_counter()
    fields=local_fields(name,y)
    dirs,slope,drive,classic,_=fields[:5]
    if name=="line04":
        write_array(HERE/name/"classical.npz",panels=classic)
    done=[]
    for seed in SEEDS:
        init=prelearn(name,group,seed,y,dirs,None if classic is None else classic[0],device)
        for arm in (ARMS if name=="line04" else ABLATED):
            chk,raw,note=checkpoint_paths(name,seed,arm)
            if note.is_file():
                saved=read(note)
                require_hash(chk,saved["state_sha256"])
                require_hash(raw,saved["raw_sha256"])
                done.append(saved)
                print(f"verified reusable {name} seed {seed} {arm}",flush=True)
                continue
            if arm in ABLATED:
                values,record,state=optimize_ablated(group,seed,arm,y,dirs,(slope,drive),init,device)
            else:
                values,record,state=optimize(group,seed,LEGACY[arm],y,dirs,(slope,drive),init,device)
            atomic_torch(chk,state)
            write_array(raw,raw=values)
            saved=dict(**record,state_sha256=sha(chk),raw_sha256=sha(raw),key=arm,seed=seed)
            save_json(note,saved)
            done.append(saved)
            del state
            print(f"{name} seed {seed} {arm}: {saved['direct_steps']} formal updates in "
                  f"{saved['records'][-1]['training_seconds']:.2f} s",flush=True)
        del init
        gc.collect()
    save_json(HERE/name/"predict_receipt.json",dict(name=name,seconds=perf_counter()-start, gpu=str(device),
              gpu_name=torch.cuda.get_device_name(device),torch=torch.__version__,
              observations_shape=list(y.shape),completed=len(done),missing_traces_read=0))


def archived_panel(name):
    if name in SYNTH_NAMES:
        group=int(name[-1])
        with np.load(archived(SYNTH,"predictions.npz")) as val:
            raw=val["panels"][group,:,:, -1]
        indices=[LABELS.index(LEGACY[k]) for k in ARMS if k in LEGACY]
        classic_indices=[LABELS.index(k) for k in CLASSIC if k in LABELS]
        return raw[:,indices],raw[:,classic_indices],tuple(k for k in CLASSIC if k in LABELS)
    with np.load(archived(OLD,"predictions.npz")) as val:
        raw=val["panels"]
    indices=[FIELD_METHODS.index(LEGACY[k]) for k in ARMS if k in LEGACY]
    classic_indices=[FIELD_METHODS.index(k) for k in CLASSIC]
    return raw[:,indices],raw[:,classic_indices],CLASSIC


def replay_dataset(name):
    y,group=inputs(name)
    chosen=(ARMS if name=="line04" else ABLATED)
    receipt=read(HERE/name/"predict_receipt.json")
    assert receipt["missing_traces_read"]==0 and receipt["completed"]==len(SEEDS)*len(chosen)
    fields=local_fields(name,y)
    dirs=fields[0]
    bank={kind:torch.as_tensor(features(COORD,dirs,kind)[0],dtype=torch.float32)
          for kind in ("original","oriented")}
    chain=batch_schedule(group,(len(COORD),len(OBS_ID)),TOTAL,FINETUNE_SALT)[1]
    scale=np.abs(y).max(axis=(1,2))
    cpu=torch.device("cpu")
    forecast,errors=[],{}
    if name!="line04":
        prev,controls,control_names=archived_panel(name)
        reused=[k for k in ARMS if k in LEGACY]
    else:
        with np.load(HERE/name/"classical.npz") as bundle:
            fixed=bundle["panels"]
        np.testing.assert_allclose(fixed,fields[3],rtol=1e-12,atol=1e-12)
        controls=np.broadcast_to(fixed,(len(SEEDS),*fixed.shape))
        control_names=CLASSIC
    for si,seed in enumerate(SEEDS):
        wave,slope=new_models(len(y),seed,cpu)
        initial=digest((wave,slope))
        if name in SYNTH_NAMES:
            pre=read(SYNTH/"prediction_receipt.json")["prelearning"][f"{group}_{seed}"]
        elif name=="line03":
            pre=read(OLD/"prediction_receipt.json")["records"][str(seed)]["pre"]
        else:
            pre=read(HERE/name/f"{seed}_pre.json")
            path=HERE/name/f"{seed}_pre.pt"
            require_hash(path,pre["state_sha256"])
            state=torch.load(path,map_location="cpu",weights_only=True)
            assert state["steps"]==PRE
            audit_adam(state["prelearn_adam"],PRE,10)
            del state
        slots={} if name=="line04" else dict(zip(reused,prev[si],strict=True))
        for arm in chosen:
            chk,raw,note=checkpoint_paths(name,seed,arm)
            saved=read(note)
            require_hash(chk,saved["state_sha256"])
            require_hash(raw,saved["raw_sha256"])
            steps=TOTAL-PRE*(arm in WARM)
            assert saved["direct_steps"]==steps and saved["prelearn_steps"]+steps==TOTAL
            assert saved["batch_chain"]==chain and saved["initial"]==initial
            assert saved["handoff"]==(pre["handoff"] if arm in WARM else initial)
            assert saved["records"][-1]["total_steps"]==TOTAL
            if arm in ABLATED:
                assert saved["anchored"]==(arm=="direction_anchor")
                assert saved["forcing_sign"] is None
            state=torch.load(chk,map_location=cpu,weights_only=True)
            assert state["direct_steps"]==steps and state["torch_rng"].numel() and state["cuda_rng"].numel()
            audit_adam(state["adam"],steps,16)
            wave.load_state_dict(state["wave"])
            slope.load_state_dict(state["slope"])
            actual=unpack_prediction(wave,bank[saved["variant"]],scale)
            with np.load(raw) as archive:
                expected=archive["raw"][-1].copy()
            rel=float(np.linalg.norm(actual[:,MISS_ID]-expected[:,MISS_ID])/
                      np.linalg.norm(expected[:,MISS_ID]))
            assert rel<2e-5
            errors[f"{seed}/{arm}"]=rel
            expected[:,OBS_ID]=y.reshape(len(y),-1)
            slots[arm]=expected.reshape(len(y),len(X),len(T))
            del state
        forecast.append(np.stack([slots[k] for k in ARMS]))
    panel=np.concatenate((np.stack(forecast),controls),axis=1)
    np.testing.assert_array_equal(panel[...,KNOWN,:],np.broadcast_to(y,panel[...,KNOWN,:].shape))
    path=HERE/name/"predictions.npz"
    write_array(path,panels=panel,names=(*ARMS,*control_names))
    save_json(HERE/name/"replay.json",dict(passed=True,name=name,missing_traces_read=0,
              checkpoint_errors=errors,max_relative_l2=max(errors.values()),forecast_sha256=sha(path)))
    print(f"CPU replay {name}: {len(errors)} checkpoints, relative max {max(errors.values()):.3g}",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("predict","audit"))
    parser.add_argument("datasets",nargs="*",choices=DATASETS)
    args=parser.parse_args()
    verify()
    if args.action=="audit":
        torch.set_num_threads(4)
        for name in args.datasets:
            replay_dataset(name)
        return
    lock=HERE/"gpu.lock"
    with lock.open("x") as f:
        f.write(str(os.getpid())+"\n")
    try:
        device=configure()
        if device.type!="cuda":
            raise RuntimeError("Requires one CUDA GPU")
        for name in args.datasets:
            predict_dataset(name,device)
    finally:
        lock.unlink()


if __name__=="__main__":
    main()

