"""Matched, full-architecture PINNslope fits on one device."""
import argparse
import hashlib
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn

from data import (BATCH, COORD, COUNT, HERE, KNOWN, LABELS, OBS_ID, ROTATE, SEEDS,
                  CHECKPOINTS, SNAPSHOTS, STEPS, T, X, observations, save_json, save_npz, sha, verify_lock)
from encoding import features, infer_directions, sparse_wave

WAVE_WIDTHS = (80, 512, 512, 512, 512, 1)
SLOPE_WIDTHS = (2, 2, 2, 1)
NEURAL = LABELS[:4]


class PanelNetwork(nn.Module):
    """A batch of independent MLPs with one shared initialization."""
    def __init__(self, widths, panels, device):
        super().__init__()
        self.weights, self.biases = nn.ParameterList(),nn.ParameterList()
        for start,end in zip(widths[:-1],widths[1:]):
            ref = nn.Linear(start,end)
            weight = ref.weight.detach().T[None].repeat(panels,1,1).to(device)
            bias = ref.bias.detach()[None,None,:].repeat(panels,1,1).to(device)
            self.weights.append(nn.Parameter(weight.contiguous()))
            self.biases.append(nn.Parameter(bias.contiguous()))

    def layers(self):
        return zip(self.weights,self.biases)

    def forward(self,x):
        for w,b in list(self.layers())[:-1]:
            x = torch.tanh(torch.bmm(x,w)+b)
        return torch.bmm(x,self.weights[-1])+self.biases[-1]

    def residual_and_values(self, x, derivative, n_physics):
        """Forward-mode derivative along the local PDE direction."""
        for w,b in list(self.layers())[:-1]:
            x = torch.tanh(torch.bmm(x,w)+b)
            derivative = torch.bmm(derivative,w)*(1.-x[:,:n_physics].square())
        pde = torch.bmm(derivative,self.weights[-1]).squeeze(-1)
        observed = (torch.bmm(x[:,n_physics:],self.weights[-1])+self.biases[-1]).squeeze(-1)
        return pde, observed


def sync(device):
    if device.type=="cuda":
        torch.cuda.synchronize(device)


def configure():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def float_array(x,device):
    return torch.as_tensor(x,dtype=torch.float32,device=device)


def tensor_digest(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def parameter_count(model, panels):
    return sum(p.numel() for p in model.parameters())//panels


def schedule(group, steps):
    rng = np.random.default_rng(132433+group)
    return (rng.integers(0,len(COORD),size=(steps,BATCH)),
            rng.integers(0,len(OBS_ID),size=(steps,BATCH)))


def atomic_torch(path,payload):
    temp = path.with_suffix(".tmp")
    torch.save(payload,temp)
    temp.replace(path)



def unpack_prediction(wave, f, scale):
    with torch.no_grad():
        decoded = torch.cat([wave(part).squeeze(-1) for part in f.split(384,dim=1)],dim=1)
    out = decoded.cpu().numpy()*scale[:,None]
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite model output")
    return out


def paths_for(label, step):
    return (HERE/f"{label}_{step}.pt", HERE/f"{label}_{step}.json")


def fit(y, directions, variant, group, seed, steps, device, label=None):
    total_wall = time.perf_counter()
    f, fx, ft = [float_array(h,device) for h in features(COORD,directions,variant)]
    panels = len(y)
    grid = float_array(COORD,device)[None].expand(panels,-1,-1)
    scale = np.max(np.abs(y),axis=(1,2))
    observed = float_array(y.reshape(panels,-1)/scale[:,None],device)
    obs_positions = torch.as_tensor(OBS_ID,device=device)
    i,j = schedule(group,steps)
    chain = hashlib.sha256(i.tobytes()+j.tobytes()).hexdigest()
    gi, oj = torch.as_tensor(i,device=device), torch.as_tensor(j,device=device)
    torch.manual_seed(seed)
    wave = PanelNetwork(WAVE_WIDTHS,panels,device)
    slope = PanelNetwork(SLOPE_WIDTHS,panels,device)
    initial = dict(wave=tensor_digest(wave),slope=tensor_digest(slope))
    adam = torch.optim.Adam([{"params":wave.parameters(),"lr":.001},
                             {"params":slope.parameters(),"lr":.001}],
                            fused=(device.type=="cuda"))
    snapshot_steps = SNAPSHOTS if label else (steps,)
    snapshots, records, training_seconds = [], [], 0.
    checkpoints, first_step = {}, 0
    if label:
        path = HERE/f"{label}.partial.npz"
        for step in CHECKPOINTS[:-1]:
            checkpoint, receipt = paths_for(label, step)
            if not receipt.is_file():
                continue
            state_record = json.loads(receipt.read_text(encoding="utf-8"))
            if (sha(checkpoint) != state_record["sha256"] or
                sha(path) != state_record["partial_sha256"] or
                state_record["indices_sha256"] != chain or state_record["initial"] != initial):
                raise ValueError("Resume evidence differs from the frozen run")
            saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
            assert saved["steps"] == step
            wave.load_state_dict(saved["wave"])
            slope.load_state_dict(saved["slope"])
            adam.load_state_dict(saved["adam"])
            assert {int(r["step"]) for r in adam.state.values()} == {step}
            torch.random.set_rng_state(saved["torch_rng"])
            if device.type == "cuda":
                torch.cuda.set_rng_state(saved["cuda_rng"], device)
            with np.load(path) as z:
                snapshots = list(z["predictions"])
            records = state_record["snapshots"]
            training_seconds = records[-1]["training_seconds"]
            checkpoints[str(step)] = state_record
            first_step = step
            print(f"Resumed {label} at {step} with Adam and RNG state",flush=True)
    if device.type=="cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    tick = time.perf_counter()
    for k in range(first_step, steps):
        adam.param_groups[0]["lr"] = 1e-6+(.001-1e-6)*.5*(1.+np.cos(np.pi*k/steps))
        adam.zero_grad(set_to_none=True)
        gx, obs = gi[k], oj[k]
        indices = torch.cat((gx,obs_positions[obs]))
        p = slope(grid[:,gx])
        incoming = fx[:,gx]+p*ft[:,gx]
        residual, predicted = wave.residual_and_values(f[:,indices],incoming,BATCH)
        data_error = (predicted-observed[:,obs]).abs().mean(dim=1)
        physics = residual.square().mean(dim=1)
        (100.*data_error+physics).sum().backward()
        adam.step()
        step = k+1
        if step not in snapshot_steps:
            continue
        sync(device)
        training_seconds += time.perf_counter()-tick
        assert {int(r["step"]) for r in adam.state.values()} == {step}
        out = unpack_prediction(wave,f,scale)
        snapshots.append(out)
        known_mae = np.mean(np.abs(out[:,OBS_ID]-y.reshape(panels,-1)),axis=1)
        records.append(dict(step=step,training_seconds=training_seconds,
                            fitted_observation_mae=known_mae.tolist(),
                            wave_lr=adam.param_groups[0]["lr"],slope_lr=adam.param_groups[1]["lr"]))
        if label and step in CHECKPOINTS:
            ckpt, receipt_path = paths_for(label,step)
            atomic_torch(ckpt,dict(wave=wave.state_dict(),slope=slope.state_dict(),
                        adam=adam.state_dict(),steps=step,torch_rng=torch.random.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None))
            state = dict(sha256=sha(ckpt),snapshots=list(records),initial=initial,indices_sha256=chain)
            if step != steps:
                save_npz(f"{label}.partial.npz",predictions=np.stack(snapshots))
                state["partial_sha256"] = sha(HERE/f"{label}.partial.npz")
            save_json(receipt_path.name,state)
            checkpoints[str(step)] = state
        if label:
            print(f"{label} {step}/{steps}, {training_seconds:.2f} training s, "
                  f"observed MAE {np.mean(known_mae):.6f}",flush=True)
        tick = time.perf_counter()
    receipt = dict(steps=steps,panels=panels,initial=initial,indices_sha256=chain,
        waveform_parameters=parameter_count(wave,panels),slope_parameters=parameter_count(slope,panels),
        snapshots=records,checkpoints=checkpoints,total_fit_wall_seconds=time.perf_counter()-total_wall,
        resume_from=first_step,cuda_peak_bytes=(torch.cuda.max_memory_allocated(device) if
                                                  device.type=="cuda" else None))
    return np.stack(snapshots), receipt


def saved_fit(y, direction, variant, group, seed, device):
    label = f"fit_{group}_{seed}_{variant}"
    pred, receipt_path = HERE/f"{label}.npz", HERE/f"{label}.json"
    if receipt_path.exists():
        note = json.loads(receipt_path.read_text(encoding="utf-8"))
        assert note["prediction_sha256"] == sha(pred)
        for step, item in note["checkpoints"].items():
            assert sha(paths_for(label,int(step))[0])==item["sha256"]
        with np.load(pred) as archive:
            return archive["predictions"], note
    values, note = fit(y,direction,variant,group,seed,STEPS,device,label)
    save_npz(pred.name,predictions=values)
    note["prediction_sha256"] = sha(pred)
    save_json(receipt_path.name,note)
    return values, note


def predict(device):
    from classic import fit_dual

    verify_lock()
    path = HERE/"observations.npz"
    input_hash = json.loads((HERE/"observation_receipt.json").read_text())["sha256"]
    if sha(path)!=input_hash:
        raise ValueError("Frozen observation file changed")
    with np.load(path) as z:
        yy = z["from_known"]
        np.testing.assert_array_equal(z["known"],KNOWN)
    start = time.perf_counter()
    decoded, info, directions, wrongs, sparse_seconds, dual_records = [], {}, [], [], [], []
    direction_seconds = []
    for group, y in enumerate(yy):
        timer = time.perf_counter()
        dp = infer_directions(y)
        direction_seconds.append(time.perf_counter()-timer)
        shuffled = np.roll(dp.reshape(COUNT,2,2,2),ROTATE,axis=0).reshape(dp.shape)
        wrongs.append(shuffled)
        directions.append(dp)
        group_arms = []
        for seed in SEEDS:
            entries, methods = {}, []
            for method in NEURAL:
                p,record = saved_fit(y,shuffled if method=="shuffled" else dp,method,group,seed,device)
                methods.append(p)
                entries[method] = record
            assert len({r["indices_sha256"] for r in entries.values()})==1
            assert all(r["initial"]==entries["original"]["initial"] for r in entries.values())
            assert all((r["waveform_parameters"],r["slope_parameters"])==(829953,15)
                       for r in entries.values())
            info[f"{group}_{seed}"] = entries
            group_arms.append(methods)
        tick = time.perf_counter()
        classic, kkt = sparse_wave(features(COORD,dp,"oriented")[0],OBS_ID,y,STEPS)
        sparse_seconds.append(dict(seconds=time.perf_counter()-tick,kkt_relative_max=kkt,steps=STEPS))
        dual, dual_note = fit_dual(y)
        dual_records.append(dual_note)
        print(f"group {group} classical fits complete, {dual_note['seconds']:.2f} CPU s dual-dip",
              flush=True)
        baseline = [np.broadcast_to(p,(len(SNAPSHOTS),*p.shape)) for p in (classic,dual)]
        arrays = np.stack([np.stack(z+baseline) for z in group_arms])
        arrays[...,OBS_ID] = y.reshape(len(y),-1)
        decoded.append(arrays.reshape(len(SEEDS),len(LABELS),len(SNAPSHOTS),len(y),len(X),len(T)))
    save_npz("predictions.npz",panels=np.stack(decoded),directions=np.stack(directions),
             wrong_directions=np.stack(wrongs),known=KNOWN,steps=SNAPSHOTS)
    save_json("prediction_receipt.json",dict(prediction_sha256=sha(HERE/"predictions.npz"),
              observation_sha256=input_hash, records=info, sparse=sparse_seconds, dual_dip=dual_records,
              direction_seconds=direction_seconds,device=str(device),hidden_samples_read=0,
              total_elapsed_seconds=time.perf_counter()-start))


def preflight(device):
    from classic import fit_dual

    verify_lock()
    q = np.array([[.137,.451],[.777,.673],[.432,.512]])
    direction = np.array([[[.42,-.37],[.31,-.49]]])
    for mode in NEURAL:
        f,dx,dt = features(q,direction,mode)
        for axis,expected in enumerate((dx,dt)):
            delta = np.eye(2)[axis]*1e-6
            derivative = (features(q+delta,direction,mode)[0]-features(q-delta,direction,mode)[0])/2e-6
            np.testing.assert_allclose(derivative,expected,rtol=3e-7,atol=2e-7)
    torch.manual_seed(1)
    shell = PanelNetwork((80,32,32,1),1,torch.device("cpu")).double()
    inp = torch.from_numpy(f).requires_grad_()
    m = dx+.2*dt
    dy, val = shell.residual_and_values(inp,torch.from_numpy(m[:,:2]),2)
    d_input = torch.autograd.grad(shell(inp).sum(),inp,create_graph=True)[0]
    torch.testing.assert_close(dy,(d_input*torch.from_numpy(m)).sum(-1)[:,:2])
    torch.testing.assert_close(val,shell(inp).squeeze(-1)[:,2:])
    test = observations(0,smoke=True)
    dual, classical = fit_dual(test[:4])
    assert dual.shape == (4,len(COORD)) and np.isfinite(dual).all()
    telemetry = fit(test,infer_directions(test),"oriented",0,42,100,device)[1]
    save_json("preflight.json",dict(excluded_synthetic_seed=True,feature_derivatives=True,
              tangent_matches_autograd=True,telemetry=telemetry,dual_dip=classical))
    print(json.dumps(telemetry),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("operation",choices=("preflight","predict"))
    mode = parser.parse_args().operation
    device = configure()
    if device.type != "cuda":
        raise RuntimeError("Frozen run requires CUDA")
    guard = HERE/"active.lock"
    with guard.open("x") as fp:
        fp.write(str(os.getpid()))
    try:
        if mode=="preflight":
            preflight(device)
        else:
            save_json("execution_status.json",dict(status="running",pid=os.getpid(),device=str(device)))
            predict(device)
            save_json("execution_status.json",dict(status="predicted",pid=os.getpid(),device=str(device)))
    except BaseException as error:
        if mode=="predict":
            save_json("execution_status.json",dict(status="interrupted",pid=os.getpid(),error=repr(error)))
        raise
    finally:
        guard.unlink()


if __name__=="__main__":
    main()

