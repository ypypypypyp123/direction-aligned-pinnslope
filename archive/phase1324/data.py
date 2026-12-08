"""Deterministic paired synthetic reflectors; separate observation and scoring calls."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
X = np.linspace(0., 1., 41)
T = np.linspace(0., 1., 96)
KNOWN = np.arange(0, len(X), 5)
MISSING = np.setdiff1d(np.arange(len(X)), KNOWN)
SEEDS = (42, 456)
COUNT = 10
STEPS = 3200
SNAPSHOTS = (200, 400, 800, 1600, 2400, STEPS)
CHECKPOINTS = (800, STEPS)
BATCH = 96
ROTATE = 3
LABELS = ("original", "isotropic", "oriented", "shuffled", "sparse", "dual_dip")
COORD = np.stack(np.meshgrid(X, T, indexing="ij"), axis=-1).reshape(-1, 2)
OBS_ID = (KNOWN[:, None]*len(T)+np.arange(len(T))).ravel()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(name, value):
    path = HERE/name
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temp.replace(path)


def save_npz(name, **arrays):
    path = HERE/name
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def verify_lock():
    frozen = json.loads((HERE/"protocol_lock.json").read_text(encoding="utf-8"))
    for name, digest in frozen.items():
        if sha(HERE/name) != digest:
            raise ValueError(f"Frozen source changed: {name}")


def scenario(group, index, smoke=False):
    rng = np.random.default_rng((132401, 132402, 132400)[group if not smoke else 2]+index*137)
    p = rng.uniform(.28, .58, size=2)
    p[1] *= -1
    if index % 2:
        p *= -1
    t_cross = rng.uniform(.41,.60)
    x_cross = rng.uniform(.29,.71)
    amp = np.array([rng.uniform(.85,1.2),rng.uniform(.085,.24)])*rng.choice((-1,1),2)
    variation = rng.uniform(-.18,.18,size=2)
    bend = rng.uniform(-.13,.13,size=2) if group else np.zeros(2)
    width = rng.uniform(.041,.080,size=2) if group else rng.uniform(.048,.058,size=2)
    phi = rng.uniform(-.80,.80,size=2) if group else rng.uniform(-.12,.12,size=2)
    return dict(p=p, t_cross=t_cross, x_cross=x_cross, amp=amp, variation=variation,
                bend=bend, width=width, phi=phi)


def fields(spec, xx):
    shift = xx-spec["x_cross"]
    trajectory = spec["t_cross"]+spec["p"][:,None]*shift+spec["bend"][:,None]*shift**2
    z = (T-trajectory[...,None])/spec["width"][:,None,None]
    envelope = np.exp(-z**2)
    ricker = (1-2*z**2)*envelope
    odd = np.sqrt(2*np.e)*z*envelope
    local_gain = spec["amp"][:,None]*(1+spec["variation"][:,None]*(xx-.5))
    templates = np.cos(spec["phi"])[:,None,None]*ricker+np.sin(spec["phi"])[:,None,None]*odd
    return local_gain[...,None]*templates, templates, trajectory, local_gain


def observations(group, count=COUNT, smoke=False):
    result = []
    for index in range(count):
        source = scenario(group,index,smoke)
        (strong,weak),_,_,_ = fields(source,X[KNOWN])
        rng = np.random.default_rng(132430+10*group+index+1000*int(smoke))
        normal = rng.normal(0,.022 if not group else .028,strong.shape)
        observed_background = strong+normal
        result.extend((observed_background+weak, observed_background))
    return np.asarray(result).astype(np.float32)


def main():
    verify_lock()
    save_npz("observations.npz", from_known=np.stack([observations(0),observations(1)]),
             known=KNOWN, missing=MISSING)
    save_json("observation_receipt.json", dict(sha256=sha(HERE/"observations.npz"),
              hidden_generated_for_prediction=False, scenes_per_group=COUNT,
              mask=KNOWN.tolist()))


if __name__=="__main__":
    main()

