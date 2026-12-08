"""Prepare observation-only field inputs, predict, and replay on CPU."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from acquire import CHANNELS, HERE, NS, RECORD, SHOTS, save_json, sha

import numpy as np
from scipy.signal import resample_poly

SOURCE = HERE.parent.parent / "phase1329"
sys.path.insert(0, str(SOURCE))
from classic import fit_panel
from data import COORD, KNOWN, LABELS, MISS_ID, MISSING, OBS_ID, SEEDS, T, X
from encoding import direction_dictionary, features, infer_directions, sparse_wave
from inputs import build_fields
from model import atomic_torch, batch_schedule, unpack_prediction

FIELD_METHODS = (*LABELS, "directional_sparse", "linear")
FIRST = 15
HARDWARE = FIRST + np.arange(len(X))
STARTS = np.arange(500, 4500 - len(T) + 1, 48)
HEAD = np.dtype(dict(names=["ffid","channel","code","offset","delay","ns","dt"],
                     formats=[">i4",">i4",">i2",">i4",">i2",">u2",">u2"],
                     offsets=[8,12,28,36,108,114,116],itemsize=RECORD))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_array(path, **arrays):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def verify():
    for name, digest in read(HERE / "protocol_lock.json").items():
        assert sha(HERE / name) == digest, f"Frozen source changed: {name}"
    locked = read(SOURCE / "completion.json")["hashes"]
    for name in ("data.py","encoding.py","classic.py","inputs.py","reference.py",
                 "teachers.py","model.py","trial.py","audit.py"):
        assert sha(SOURCE / name) == locked[name], name


def shot_path(shot):
    return HERE / "sealed" / f"{shot:03}.shot"


def decode(path, channels):
    raw = np.empty((len(channels), NS), dtype=np.float64)
    with path.open("rb") as stream:
        for i, channel in enumerate(channels):
            stream.seek(int(channel) * RECORD + 240)
            raw[i] = np.frombuffer(stream.read(NS * 4), dtype=">f4")
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite released samples")
    raw -= np.median(raw[:, :80], axis=-1, keepdims=True)
    return resample_poly(raw, 1, 2, axis=-1, window=("kaiser", 5.))


def supported_crossing(fit, components):
    if fit["events"] != 2:
        return None
    q = np.asarray(fit["curves"])
    x = X - .5
    tracks = q[:,1,None] + q[:,0,None]*x + q[:,2,None]*x*x
    d = tracks[0] - tracks[1]
    jumps = np.flatnonzero(d[:-1]*d[1:] <= 0)
    p = jumps + .5
    close = (.15 <= p/40.) & (p/40. <= .85) & (.23 <= tracks[0,jumps]) & (tracks[0,jumps] <= .77)
    fields = components.reshape(2, len(X), len(T))[:, KNOWN]
    ratio = np.linalg.norm(fields[1]) / max(np.linalg.norm(fields[0]), 1e-30)
    if not np.any(close) or not (.02 <= ratio <= .55):
        return None
    return dict(weak_to_strong_ratio=float(ratio), receiver_fraction=float(p[close][0]/40.))


def prepare():
    archive = read(HERE / "acquisition.json")
    dips, bank = direction_dictionary()
    bank /= np.linalg.norm(bank, axis=1, keepdims=True)
    patches, metadata, excluded = [], [], {}
    for shot in SHOTS:
        path = shot_path(shot)
        assert sha(path) == archive["shots"][str(shot)]
        header = np.memmap(path, mode="r", dtype=HEAD, shape=(CHANNELS,))
        if not (np.array_equal(header["channel"], np.arange(1, CHANNELS+1))
                and np.all(header["ffid"] == header["ffid"][0])
                and np.all(header["delay"] == 0) and np.all(header["dt"] == 500)
                and np.all(header["ns"] == NS) and np.all(header["code"][HARDWARE] == 1)):
            excluded[str(shot)] = "Incomplete or unexpected trace headers, including non-live records"
            continue
        y = decode(path, HARDWARE[KNOWN])
        slices = np.take(y, STARTS[:,None] + np.arange(len(T)), axis=1).transpose(1,0,2)
        energy = np.median(np.mean(slices*slices, axis=-1), axis=-1)
        order = np.argsort(-energy, kind="stable")[:8]
        selection = int(order[0])
        crossing = None
        for k in order:
            patch = slices[k]
            scale = np.max(np.abs(patch))
            if scale == 0:
                continue
            components, fit = fit_panel(patch/scale, dips, bank)
            support = supported_crossing(fit, components)
            if support is not None:
                selection = int(k)
                crossing = support
                break
        patch = slices[selection]
        scale = float(np.max(np.abs(patch)))
        if scale <= 0:
            excluded[str(shot)] = "Zero observed waveform in the fixed window-selection rule"
            continue
        start = int(STARTS[selection])
        metadata.append(dict(shot=shot, ffid=int(header["ffid"][0]), first_ms=start, known_peak=scale,
                             supports_crossing=crossing, offset_m=header["offset"][HARDWARE].astype(int).tolist()))
        patches.append(patch/scale)
    if len(patches) < 10:
        save_json(HERE / "admission_failure.json", dict(eligible=metadata, excluded=excluded))
        raise ValueError("Fewer than ten predetermined shots available")
    write_array(HERE / "observations.npz", y=np.asarray(patches,dtype=np.float32))
    save_json(HERE / "observed_receipt.json", dict(observation_sha256=sha(HERE/"observations.npz"),
              shots=metadata, excluded=excluded, missing_traces_decoded=0))
    print(f"Prepared {len(patches)} observation-only windows, crossing candidates: "
          f"{sum(m['supports_crossing'] is not None for m in metadata)}", flush=True)


def observed():
    receipt = read(HERE / "observed_receipt.json")
    assert receipt["missing_traces_decoded"] == 0
    assert sha(HERE / "observations.npz") == receipt["observation_sha256"]
    with np.load(HERE / "observations.npz") as bundle:
        return bundle["y"]


def fixed_fields(y):
    from teachers import interpolate
    dirs = infer_directions(y)
    slope, force, direct, classic, fit = build_fields(y)
    sparse, kkt = sparse_wave(features(COORD, dirs, "oriented")[0], OBS_ID, y, 800)
    fixed = np.stack((direct, classic, sparse.reshape(len(y),len(X),len(T)), interpolate(y)))
    fixed[..., KNOWN, :] = y
    return dirs, slope, force, fixed, fit, kkt


def predict():
    import torch
    from model import configure
    from trial import NEURAL, PRE, fit_prelearn, optimize
    y = observed()
    start = perf_counter()
    dirs, slope, force, fixed, fit, kkt = fixed_fields(y)
    classical_seconds = perf_counter() - start
    device = configure()
    if device.type != "cuda":
        raise RuntimeError("Requires one CUDA GPU")
    weights = HERE / "checkpoints"
    weights.mkdir(exist_ok=True)
    forecasts, notes = [], {}
    for seed in SEEDS:
        pre = fit_prelearn(0, seed, y, dirs, fixed[0], device, PRE)
        ckpt = weights / f"{seed}_pre.pt"
        atomic_torch(ckpt, pre[0])
        note = dict(**pre[1], checkpoint_sha256=sha(ckpt))
        local = {}
        panels = []
        for arm in NEURAL:
            raw, meta, state = optimize(0, seed, arm, y, dirs, (slope, force), pre, device)
            path = weights / f"{seed}_{arm}.pt"
            atomic_torch(path, state)
            local[arm] = dict(**meta, checkpoint_sha256=sha(path))
            values = raw[-1].reshape(len(y),len(X),len(T)).copy()
            values[:,KNOWN,:] = y
            panels.append(values)
            del state
            print(f"seed {seed} {arm}: {meta['records'][-1]['training_seconds']:.2f} s",flush=True)
        notes[str(seed)] = dict(pre=note, arms=local)
        forecasts.append(np.concatenate((np.stack(panels), fixed)))
        del pre
        gc.collect()
    write_array(HERE / "predictions.npz", panels=np.stack(forecasts), directions=dirs, anchors=slope, force=force)
    save_json(HERE / "prediction_receipt.json", dict(prediction_sha256=sha(HERE/"predictions.npz"),
              observation_sha256=sha(HERE/"observations.npz"), names=FIELD_METHODS, seeds=SEEDS,
              records=notes, fixed_seconds=classical_seconds, sparse_kkt=kkt, estimate=fit,
              gpu=torch.cuda.get_device_name(device), torch=torch.__version__,
              missing_traces_read=0, seconds=perf_counter()-start))


def audit():
    import torch
    from audit import audit_adam
    from trial import NEURAL, NEW, PRE, TOTAL, FINETUNE_SALT, digest, new_models
    torch.set_num_threads(4)
    y = observed()
    prediction = read(HERE / "prediction_receipt.json")
    packed = HERE / "predictions.npz"
    assert prediction["prediction_sha256"] == sha(packed) and prediction["missing_traces_read"] == 0
    assert prediction["observation_sha256"] == sha(HERE/"observations.npz")
    dirs, slope, force, fixed, _, _ = fixed_fields(y)
    with np.load(packed) as z:
        panels = z["panels"]
        np.testing.assert_allclose(z["directions"],dirs,rtol=0,atol=0)
        np.testing.assert_allclose(z["anchors"],slope,rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(z["force"],force,rtol=1e-10,atol=1e-10)
    np.testing.assert_array_equal(panels[...,KNOWN,:],np.broadcast_to(y,panels[...,KNOWN,:].shape))
    np.testing.assert_allclose(panels[:,len(NEURAL):],np.broadcast_to(fixed,panels[:,len(NEURAL):].shape),
                               rtol=1e-10,atol=1e-10)
    cpu = torch.device("cpu")
    features_full = {kind:torch.as_tensor(features(COORD,dirs,kind)[0],dtype=torch.float32)
                     for kind in ("original","oriented")}
    scale = np.max(np.abs(y),axis=(1,2))
    chain = batch_schedule(0,(len(COORD),len(OBS_ID)),TOTAL,FINETUNE_SALT)[1]
    errors = {}
    for idx, seed in enumerate(SEEDS):
        key = prediction["records"][str(seed)]
        wave,slope = new_models(len(y),seed,cpu)
        init = digest((wave,slope))
        path = HERE / "checkpoints" / f"{seed}_pre.pt"
        assert sha(path) == key["pre"]["checkpoint_sha256"]
        pre = torch.load(path,map_location=cpu,weights_only=True)
        assert pre["steps"] == PRE
        audit_adam(pre["prelearn_adam"],PRE,10)
        wave.load_state_dict(pre["wave"])
        slope.load_state_dict(pre["slope"])
        assert digest((wave,slope)) == key["pre"]["handoff"]
        del pre
        for mode, arm in enumerate(NEURAL):
            warm = arm in NEW
            path = HERE / "checkpoints" / f"{seed}_{arm}.pt"
            meta = key["arms"][arm]
            assert sha(path) == meta["checkpoint_sha256"]
            state = torch.load(path,map_location=cpu,weights_only=True)
            formal = TOTAL - (PRE if warm else 0)
            assert state["direct_steps"] == formal == meta["direct_steps"]
            assert meta["batch_chain"] == chain and meta["initial"] == init
            assert meta["prelearn_steps"] + formal == TOTAL
            assert meta["handoff"] == (key["pre"]["handoff"] if warm else init)
            assert meta["forcing_sign"] == NEW.get(arm)
            assert state["torch_rng"].numel() and state["cuda_rng"].numel()
            audit_adam(state["adam"],formal,16)
            wave.load_state_dict(state["wave"])
            slope.load_state_dict(state["slope"])
            raw = unpack_prediction(wave,features_full[meta["variant"]],scale).reshape(len(y),len(X),len(T))
            difference = raw[:,MISSING] - panels[idx,mode,:,MISSING].transpose(1,0,2)
            denom = np.linalg.norm(raw[:,MISSING])
            error = float(np.linalg.norm(difference)/denom)
            assert error < 2e-5, error
            errors[f"{seed}/{arm}"] = error
            del state
    save_json(HERE / "replay_receipt.json", dict(passed=True, prediction_sha256=sha(packed),
              missing_traces_read=0, errors=errors, maximum_relative_l2=max(errors.values())))
    print(f"Replayed {len(errors)} terminal checkpoints. Max relative error {max(errors.values()):.3g}.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=("prepare","predict","audit"))
    args = parser.parse_args()
    verify()
    {"prepare":prepare,"predict":predict,"audit":audit}[args.action]()


