"""Audit frozen observations, checkpoints, and output receipts before scoring."""
import hashlib
import json
from time import perf_counter

import numpy as np
import torch

from classic import fit_dual
from data import (CHECKPOINTS, COORD, COUNT, HERE, KNOWN, LABELS, OBS_ID, ROTATE,
                  SEEDS, SNAPSHOTS, STEPS, save_json, sha, verify_lock)
from encoding import features, infer_directions, sparse_wave
from train import NEURAL, PanelNetwork, SLOPE_WIDTHS, WAVE_WIDTHS, paths_for, schedule, tensor_digest


def replay():
    verify_lock()
    tick = perf_counter()
    torch.set_num_threads(4)
    cpu = torch.device("cpu")
    receipt = json.loads((HERE/"prediction_receipt.json").read_text(encoding="utf-8"))
    assert receipt["hidden_samples_read"] == 0
    obs_path, pred_path = HERE/"observations.npz", HERE/"predictions.npz"
    assert sha(obs_path)==receipt["observation_sha256"] and sha(pred_path)==receipt["prediction_sha256"]
    with np.load(obs_path) as z:
        obs = z["from_known"]
    with np.load(pred_path) as z:
        reduced, directed, shuffled = z["panels"],z["directions"],z["wrong_directions"]
        np.testing.assert_array_equal(z["steps"], SNAPSHOTS)
        np.testing.assert_array_equal(z["known"], KNOWN)
    rng = np.random.default_rng(132488)
    nodes = np.sort(rng.choice(len(COORD),384,replace=False))
    hidden_positions = ~np.isin(nodes, OBS_ID)
    replay_rows, classic_rows = {}, []
    for group, y in enumerate(obs):
        p_dir = infer_directions(y)
        permutation = np.roll(p_dir.reshape(COUNT,2,2,2),ROTATE,axis=0).reshape(p_dir.shape)
        np.testing.assert_array_equal(p_dir, directed[group])
        np.testing.assert_array_equal(permutation, shuffled[group])
        np.testing.assert_array_equal(np.sort(p_dir,axis=0),np.sort(permutation,axis=0))
        known = reduced[group][...,KNOWN,:]
        np.testing.assert_array_equal(known,np.broadcast_to(y,known.shape))
        i,j = schedule(group, STEPS)
        chain = hashlib.sha256(i.tobytes()+j.tobytes()).hexdigest()
        scale = np.abs(y).max(axis=(1,2))
        flat = reduced[group].reshape(len(SEEDS),len(LABELS),len(SNAPSHOTS),len(y),-1)
        for seed_slot, seed in enumerate(SEEDS):
            torch.manual_seed(seed)
            wave = PanelNetwork(WAVE_WIDTHS,len(y),cpu)
            slope = PanelNetwork(SLOPE_WIDTHS,len(y),cpu)
            init = dict(wave=tensor_digest(wave),slope=tensor_digest(slope))
            for arm_slot, arm in enumerate(NEURAL):
                label = f"fit_{group}_{seed}_{arm}"
                note = receipt["records"][f"{group}_{seed}"][arm]
                pred = HERE/f"{label}.npz"
                assert sha(pred) == note["prediction_sha256"]
                assert note["initial"]==init and note["indices_sha256"]==chain and note["steps"]==STEPS
                assert (note["waveform_parameters"], note["slope_parameters"]) == (829953,15)
                assert tuple(r["step"] for r in note["snapshots"]) == SNAPSHOTS
                wave_lr = 1e-6+(.001-1e-6)*.5*(1.+np.cos(np.pi*(np.array(SNAPSHOTS)-1)/STEPS))
                np.testing.assert_allclose([r["wave_lr"] for r in note["snapshots"]],wave_lr,rtol=1e-13)
                assert all(r["slope_lr"] == .001 for r in note["snapshots"])
                f = features(COORD[nodes],permutation if arm=="shuffled" else p_dir,arm)[0]
                with np.load(pred) as z:
                    expected = z["predictions"]
                np.testing.assert_array_equal(flat[seed_slot,arm_slot][...,nodes[hidden_positions]],
                                              expected[...,nodes[hidden_positions]])
                for step in CHECKPOINTS:
                    path, record = paths_for(label,step)
                    state_record = json.loads(record.read_text(encoding="utf-8"))
                    assert state_record == note["checkpoints"][str(step)]
                    assert sha(path) == state_record["sha256"]
                    saved = torch.load(path,map_location=cpu,weights_only=True)
                    assert saved["steps"] == step
                    opt = saved["adam"]
                    assert len(opt["state"])==16 and {int(s["step"]) for s in opt["state"].values()}=={step}
                    assert all(torch.isfinite(s[k]).all() for s in opt["state"].values()
                               for k in ("exp_avg","exp_avg_sq"))
                    assert saved["torch_rng"].numel()>0 and saved["cuda_rng"].numel()>0
                    wave.load_state_dict(saved["wave"])
                    slope.load_state_dict(saved["slope"])
                    assert all(torch.isfinite(v).all() for v in slope.parameters())
                    with torch.no_grad():
                        vals = wave(torch.tensor(f,dtype=torch.float32)).squeeze(-1).numpy()*scale[:,None]
                    want = expected[SNAPSHOTS.index(step)][:,nodes]
                    diff = float(np.max(np.abs(vals-want)))
                    relative = float(np.linalg.norm(vals-want)/np.linalg.norm(want))
                    assert diff<=3e-5 and relative<=2e-5,(label,step,diff,relative)
                    replay_rows[f"{label}_{step}"] = dict(max_abs=diff,relative_l2=relative,points=vals.size)
                    del saved, opt
        sparse,kkt = sparse_wave(features(COORD,p_dir,"oriented")[0],OBS_ID,y,STEPS)
        assert kkt<3e-4
        dual, note = fit_dual(y)
        for arm, classic in enumerate((sparse,dual),start=len(NEURAL)):
            classic[:,OBS_ID] = y.reshape(len(y),-1)
            np.testing.assert_allclose(flat[:,arm],np.broadcast_to(classic,flat[:,arm].shape),
                                       atol=1e-10,rtol=1e-10)
        classic_rows.append(dict(kkt_relative_max=kkt,dual_replayed_records=note["records"]))
    report = dict(passed=True,prediction_sha256=sha(pred_path),target_samples_read=0,
                optimizer_and_rng_states_present=True,model_replay=replay_rows,
                classical_replay=classic_rows,seconds=perf_counter()-tick)
    save_json("replay_audit.json",report)
    print("Replay passed.",report["seconds"],flush=True)


if __name__ == "__main__":
    replay()

